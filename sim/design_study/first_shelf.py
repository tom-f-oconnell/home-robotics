"""Dishes from the counter onto the first wall shelf: taller lift + stock arms vs new arms.

Same pick as shelf_trials.py. Two things differ, for both robots alike:

* Base placement: the base (x, y, heading) is solved together with the arm, instead of
  tried on rings around the target, so "no base pose" means the robot really can't get there.
* Plates are not slid in with the fingers underneath, because the lower finger and the hand
  don't fit between plate and shelf. The plate is set down with its front rim hanging over
  the shelf's front edge, let go, and pushed in with closed fingertips.

    MUJOCO_GL=egl python sim/design_study/first_shelf.py --robot tall
    MUJOCO_GL=egl python sim/design_study/first_shelf.py --robot pitch --types dinner_plate --gif outputs/first_shelf
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import shelf_trials as st
import together  # shelf_trials puts robot/aharobot on the path
from planning import ArmPlanner, Bumps

al, g, scene = st.al, st.g, st.scene
from dish_unloading.items import MESHES  # noqa: E402
S, Y, Z = st.SIDE, st.Y, st.Z
ROBOTS = {"stock": ("stock", 0.0), "tall": ("stock", 0.35),
          "tall_riser": ("tall_riser", 0.35), "tall_onepost": ("tall_onepost", 0.35),
          "pitch_onepost": ("pitch_onepost", 0.0), "pitch": ("pitch", 0.0), "pitch_riser": ("pitch_riser", 0.0),
          "pitch_noyaw": ("pitch_noyaw", 0.0)}
STRAIGHT = np.radians(20)  # the base can only drive a hand straight in when it faces the cupboard
BACK_Y = -0.9  # the base stays at least this near the counter while planning
RIM_IN = 0.01  # how far behind the shelf's front edge a pushed plate's front rim should end


SHELVED = "shelved_"  # name prefix of the dishes that are already on the shelf
NEAR = 0.004  # m to keep from them


def stack_step(t):
    """Height one more plate adds to a stack."""
    return scene.ITEM_TYPES[t].dims[1] + 0.0005


def shelved(t, zone, rng):
    """Dishes already on the shelf, with room for one more of the same type: a stack of 1 to 4
    plates (the new one goes on top), 1 to 3 nested bowls to one side, or cups three across and
    two deep with a gap at the front of one column (and at its back, half the time)."""
    spec = scene.ITEM_TYPES[t]
    lo, hi = zone.lo, zone.hi
    up = np.array([1.0, 0, 0, 0])
    spots = []
    if spec.kind == "plate":
        y = lo[1] + spec.dims[0] + RIM_IN
        spots = [((lo[0] + hi[0]) / 2 + rng.uniform(-0.004, 0.004), y + rng.uniform(0, 0.008),
                  lo[2] + 0.001 + spec.dims[1] / 2 + k * stack_step(t), 0.0) for k in range(rng.integers(1, 5))]
    elif t == "bowl":
        r = spec.dims[1] + 0.008
        x = lo[0] + r if rng.random() < 0.5 else hi[0] - r
        y = rng.uniform(lo[1] + r + 0.01, hi[1] - r)
        spots = [(x, y, lo[2] + 0.001 + (0.04 if t in MESHES else 0.024) * k, 0.0) for k in range(rng.integers(1, 4))]
    else:
        r = spec.dims[1] + (0.018 if spec.handle else 0.012)
        gap, back = rng.integers(3), rng.random() < 0.5
        for col, x in enumerate(np.linspace(lo[0] + r, hi[0] - r, 3)):
            for row, y in enumerate((hi[1] - r - 0.005, lo[1] + r + 0.02)):
                if (col == gap and (row == 1 or back)) or (col != gap and rng.random() < 0.15):
                    continue
                # mug handles point to the front, give or take
                a = -np.pi / 2 + rng.uniform(-0.4, 0.4)
                spots.append((x + rng.uniform(-0.005, 0.005), y + rng.uniform(-0.005, 0.005), lo[2] + 0.001, a))
    out = []
    for i, (x, y, z, a) in enumerate(spots):
        quat = up if a == 0 else np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        out.append(scene.PlacedItem(f"{SHELVED}{i}", t, np.array([x, y, z]), quat, zone.name))
    return out


def shelved_bodies(m):
    return [b for b in range(m.nbody) if m.body(b).name.startswith(SHELVED)]


def free_spots(m, d, zone, t, n=12):
    """(x, y) where a dish of type t still fits between the ones on the shelf, deepest first."""
    r = scene.ITEM_TYPES[t].dims[1]
    taken = []  # x, y and the distance to keep; another kind of cup is told by its body's name
    for b in shelved_bodies(m):
        o = scene.ITEM_TYPES.get(m.body(b).name.rsplit("_", 1)[0], scene.ITEM_TYPES[t])
        taken.append((*d.xpos[b][:2], r + o.dims[1] + (0.02 if o.handle or scene.ITEM_TYPES[t].handle else 0.01)))
    out = [(float(x), float(y)) for y in [*np.arange(zone.hi[1] - r - 0.015, zone.lo[1] + r + 0.03, -0.03), zone.lo[1] + r + 0.015]
           for x in np.arange(zone.lo[0] + r + 0.012, zone.hi[0] - r - 0.01, 0.015)
           if all(np.hypot(x - p[0], y - p[1]) > p[2] for p in taken)]
    # the middle of each gap: fingers need room on both sides
    room = {s: min([abs(s[0] - p[0]) for p in taken if abs(s[1] - p[1]) < 2 * r] + [s[0] - zone.lo[0] + r, zone.hi[0] - s[0] + r])
            for s in out}
    rows = sorted({s[1] for s in out}, reverse=True)
    per = max(1, n // max(len(rows), 1))
    return [s for y in rows for s in sorted((s for s in out if s[1] == y), key=lambda s: -room[s])[:5 if y == rows[-1] else per]]


class Shelf:
    """Checks a planned arm pose, with the dish in the hand, against the dishes on the shelf."""

    def __init__(self, ctrl, item, rel):
        m = ctrl.m
        self.planned = False
        self.ctrl, self.rel, self.others = ctrl, rel, set(shelved_bodies(m))
        self.item = m.body(item).id
        self.adr = m.jnt_qposadr[m.body_jntadr[self.item]]
        self.base = [m.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]
        self.robot = g.robot_bodies(m)
        self.pm = copy.copy(m)
        together.g.see_from(self.pm, np.where(np.isin(m.geom_bodyid, list(self.others)), NEAR, 0.0))

    def carry(self, d2):
        """Put the item where the hand holds it."""
        mujoco.mj_kinematics(self.pm, d2)
        p, R = g.tcp_pose(self.pm, d2, S)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R @ self.rel[1]).ravel())
        d2.qpos[self.adr:self.adr + 7] = [*(p + R @ self.rel[0]), *quat]

    def hit(self, d2, held=True):
        """Name of the robot's part or held item that comes too near a dish on the shelf (or, for
        the item, hits anything else), or None."""
        if not self.others:
            return None
        held = held and self.rel is not None
        if held:
            self.carry(d2)
        moving = self.robot | ({self.item} if held else set())
        pm = self.pm
        mujoco.mj_kinematics(pm, d2)
        mujoco.mj_comPos(pm, d2)
        mujoco.mj_collision(pm, d2)
        for a, b in pm.geom_bodyid[d2.contact.geom[: d2.ncon]].tolist():
            if (a in self.others and b in moving) or (b in self.others and a in moving):
                return pm.body(a if b in self.others else b).name
            if held and self.item in (a, b) and not (a in self.robot or b in self.robot):
                return pm.body(self.item).name  # into the cupboard itself, for example by its handle
        return None

    def drive_hits(self, d2, q, held, back=0.45, step=0.02):
        """The same for the base driving straight in to where it stands in d2, arm at q."""
        if not self.others:
            return None
        y = d2.qpos[self.base[1]]
        d2.qpos[self.ctrl.qadr[S]] = q
        try:
            for k in range(1, int(back / step) + 1):
                d2.qpos[self.base[1]] = y - k * step
                if h := self.hit(d2, held):
                    return h
        finally:
            d2.qpos[self.base[1]] = y
        return None


def front_y(yaw):
    """Largest base y at this heading that keeps the chassis 2 cm clear of the counter."""
    c, s = np.cos(yaw), np.sin(yaw)
    return -0.02 - max(s * a + c * b for a in al.CHASSIS[0] for b in al.CHASSIS[1])


def base_arm_ik(ctrl, d2, pos, R, rng, iters=150, anywhere=False):
    """One damped-least-squares solve over base x, y, yaw and the arm, from a random start:
    facing the counter, or with `anywhere` around the target at any heading (dishwasher racks)."""
    m = ctrl.m
    bj = [m.joint(j).id for j in ("base_x", "base_y", "base_yaw")]
    adr = np.r_[[m.jnt_qposadr[j] for j in bj], ctrl.qadr[S]].astype(int)
    dof = np.r_[[m.jnt_dofadr[j] for j in bj], ctrl.dadr[S]].astype(int)
    lo, hi = m.jnt_range[ctrl.jids[S], 0], m.jnt_range[ctrl.jids[S], 1]
    yaw = rng.uniform(-np.pi, np.pi) if anywhere else np.pi / 2 + rng.uniform(-1.3, 1.3)
    back = -1.5 if anywhere else BACK_Y
    q = np.r_[pos[0] + rng.uniform(-0.4, 0.4), front_y(yaw), yaw, rng.uniform(lo, hi)]
    q[3] = hi[0] * rng.uniform(0.6, 1.0)
    if anywhere:
        for _ in range(100):  # a clear spot next to the open door
            a, dist = rng.uniform(-np.pi, np.pi), rng.uniform(0.25, 0.80)
            q[:3] = pos[0] + dist * np.cos(a), pos[1] + dist * np.sin(a), yaw
            if not al.chassis_blocked(*q[:3]):
                break
            yaw = rng.uniform(-np.pi, np.pi)
        q[3] = np.clip(pos[2] - rng.uniform(0.0, 0.5), 0, hi[0])
    if ctrl.pitch_arm:  # start with the elbow bent the usual way and the hand roughly level
        sh, el = rng.uniform(-1.4, 0.4), rng.uniform(0.3, 2.3)
        tilt = (1.2, 1.9) if R[2, 2] < -0.8 else (-0.3, 1.2)  # hand pointing down
        q[4:] = rng.uniform(-1.0, 1.0), sh, el, -(sh + el) + rng.uniform(*tilt), rng.choice([-1.57, 0.0, 1.57])
        q[4:] = np.clip(q[4:], lo[1:], hi[1:])
        if R[2, 2] < -0.8 and not anywhere:
            q[3] = rng.uniform(lo[0], hi[0])
        # base where that arm pose puts the hand on the target
        d2.qpos[adr] = q
        mujoco.mj_kinematics(m, d2)
        off = pos[:2] - d2.site_xpos[m.site(f"{S}_tcp").id][:2]
        q[0] += off[0]
        q[1] = np.clip(q[1] + off[1], back, front_y(yaw))
    site = m.site(f"{S}_tcp").id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        d2.qpos[adr] = q
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_comPos(m, d2)
        Rc = d2.site_xmat[site].reshape(3, 3)
        w = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
        e = np.r_[pos - d2.site_xpos[site], 0.3 * w]
        if np.linalg.norm(e) < 1e-4:
            break
        mujoco.mj_jacSite(m, d2, jp, jr, site)
        J = np.vstack([jp[:, dof], 0.3 * jr[:, dof]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        q = q + np.clip(dq, -0.2, 0.2)
        q[3:] = np.clip(q[3:], lo, hi)
        q[1] = np.clip(q[1], back, front_y(q[2]))
    d2.qpos[adr] = q
    mujoco.mj_kinematics(m, d2)
    Rc = d2.site_xmat[site].reshape(3, 3)
    good_R = np.trace(Rc.T @ R) > 2.995  # about 4 degrees
    return q, float(np.linalg.norm(pos - d2.site_xpos[site])), good_R


def follow(c2, d2, q0, pose, step=0.03):
    """Arm targets taking the hand in a straight line from arm pose q0 to `pose` (which has
    the same heading), without jumping to another arm configuration. None if it can't."""
    m = c2.m
    d2.qpos[c2.qadr[S]] = q0
    mujoco.mj_kinematics(m, d2)
    p0 = g.tcp_pose(m, d2, S)[0].copy()
    p1, R = pose
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
    path = []
    for k in range(1, n + 1):
        q, err = c2._ik_once(S, p0 + (p1 - p0) * k / n, False, 80, None, R)
        if err > 0.006 or np.abs(q[1:] - q0[1:]).max() > 0.7:
            return None
        d2.qpos[c2.qadr[S]] = q0 = q
        path.append(q)
    return path


def way_there(ctrl, base, q, item):
    """Whether the planner finds a clear way from the arm's pose now to q, with the base backed
    off to where raise_to is called (y = -1.1) and a held item moved along with it."""
    m = ctrl.m
    d2 = mujoco.MjData(m)
    d2.qpos[:] = ctrl.d.qpos
    adr = [m.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]
    old, new = d2.qpos[adr].copy(), np.array([base[0], -1.1, base[2]])
    d2.qpos[adr] = new
    if item is not None:
        a = m.jnt_qposadr[m.body_jntadr[item]]
        turn = g.rot_about(Z, new[2] - old[2])
        d2.qpos[a:a + 3] = turn @ (d2.qpos[a:a + 3] - [*old[:2], 0]) + [*new[:2], 0]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (turn @ ctrl.d.xmat[item].reshape(3, 3)).ravel())
        d2.qpos[a + 3:a + 7] = quat
    mujoco.mj_forward(m, d2)
    return ArmPlanner(al.Controller(m, d2), timeout=0.3).plan(S, q, held=item) is not None


def g_pose(c2, d2, q):
    """TCP pose with the arm at q."""
    d2.qpos[c2.qadr[S]] = q
    mujoco.mj_kinematics(c2.m, d2)
    return tuple(x.copy() for x in g.tcp_pose(c2.m, d2, S))


def way_in(c2, d2, q_in, outside, q_out, shelf, ignore):
    """An arm pose in front of the cupboard from which the planner finds a way to q_in with the
    dish, and back there from q_out without it. None if there is none among the few tried."""
    m = c2.m
    P, R = outside
    for off in ([0, 0, 0], [0, -0.08, 0], [0.08, 0, 0], [-0.08, 0, 0], [0, 0, 0.06]):
        d2.qpos[c2.qadr[S]] = q_in
        q0, err = c2._ik_once(S, P + off, False, 100, ("full", q_in), R)
        if err > 0.006:
            continue
        d2.qpos[c2.qadr[S]] = q0
        if shelf.hit(d2, True):
            continue
        mujoco.mj_forward(m, d2)
        if g.robot_collisions(m, d2, ignore, self_collide=True):
            continue
        ways = ArmPlanner(c2, timeout=0.3)
        if ways.plan(S, q_in, q_start=q0, held=shelf.item) is None:
            continue
        d2.qpos[c2.qadr[S]] = q_in  # the dish stays about there
        shelf.hit(d2, True)
        d2.qpos[c2.qadr[S]] = q_out
        mujoco.mj_forward(m, d2)
        if ways.plan(S, q0, q_start=q_out, held=None) is not None:
            return q0
    return None


def plan(ctrl, options, first, ignore, stats, tries=600, keep=5, seed=0, held=False, cost=None, far=None,
         base_does=(), shelf=None, push=0.0, accept=None, anywhere=False, may_turn=False):
    """Base pose and arm targets for all poses of one of the `options` (lists of TCP poses,
    tried in turn). Solves base + arm at poses[first], then
    follows the other poses with the arm alone from there. Returns (base, qs, option index) or None;
    `cost` adds to an option's arm travel (rad) when picking the best one found. Poses listed in
    `base_does` may stay None when the base faces the cupboard: backing away does the same.
    `shelf` (a Shelf) also keeps every move clear of the dishes on it; shelf.planned then says whether
    the arm needs planned moves into and out of the cupboard, because the straight ones hit.
    `push` > 0: prefer arm poses in which this force (N) into the cupboard loads the joints least.
    accept(base, qs, option index) can veto a plan by returning False."""
    m, d = ctrl.m, ctrl.d
    d2 = mujoco.MjData(m)
    c2 = al.Controller(m, d2)
    rng = np.random.default_rng(seed)
    o = "l" if S == "r" else "r"
    found = []

    def bump(k):
        stats[k] = stats.get(k, 0) + 1

    if not held:  # same grip with the hand rolled half a turn
        options = [o for ps in options for o in (ps, [(p, R @ np.diag([-1.0, -1.0, 1.0])) for p, R in ps])]
    for k in range(tries):
        opt = k % len(options)
        poses = options[opt]
        d2.qpos[:] = d.qpos
        d2.qpos[c2.qadr[o][0]] = 1.0
        q, err, good_R = base_arm_ik(c2, d2, *poses[first], rng, anywhere=anywhere)
        if err > 0.004 or not good_R:
            bump("no reach")
            continue
        base = q[:3].copy()
        if al.chassis_blocked(*base):
            bump("base blocked")
            continue
        if ctrl.pitch_arm and q[6] < 0:
            bump("elbow the other way")  # unfolding to that side sweeps the arm through the item
            continue
        qs = [None] * len(poses)
        order = list(range(first, len(poses))) + list(range(first - 1, -1, -1))
        ok, prev, planned = True, q[3:], False

        def near_shelf(qi, held_now):
            if shelf is None:
                return None
            d2.qpos[c2.qadr[S]] = qi
            return shelf.hit(d2, held_now)

        if far is not None and abs(base[2] - np.pi / 2) > STRAIGHT:
            poses = [far[opt], *poses[1:]]  # not facing the cupboard: the arm alone has to reach in
        for i in order:
            if i == first - 1:
                prev = qs[first]
            if i == first:
                path = [q[3:]]
            else:
                path = follow(c2, d2, prev, poses[i])
                if path is None and i in base_does and abs(base[2] - np.pi / 2) <= STRAIGHT:
                    continue
                if i == 0 and ctrl.planner and shelf and shelf.others and (
                        path is None or any(near_shelf(q, True) for q in path)):
                    qs[0] = way_in(c2, d2, prev, poses[0], qs[-1], shelf, ignore)
                    if qs[0] is None:
                        ok = False
                        bump("no way in, even planned")
                        break
                    planned = True
                    continue
                if path is None:
                    ok = False
                    bump(f"no way to pose {i}")
                    break
            hits = []
            for qi in path:
                d2.qpos[c2.qadr[S]] = qi
                mujoco.mj_forward(m, d2)
                hits += g.robot_collisions(m, d2, ignore, touch_ok=g.FINGERS[S], touch_tol=0.006, self_collide=True)
            if hits:
                ok = False
                bump(f"hit at pose {i}: {hits[0][0]} on {hits[0][1]}")
                break
            if any(near_itself(ctrl, d2, qi) for qi in path):
                ok = False
                bump(f"arm folds into itself at pose {i}")
                break
            touched = [h for h in (near_shelf(qi, i <= first) for qi in path) if h]
            if touched:
                ok = False
                bump(f"dish on the shelf in the way at pose {i}: {touched[0]}")
                break
            qs[i] = prev = path[-1].copy()
        if ok and shelf is not None and shelf.others:
            out = next(q for q in reversed(qs) if q is not None)
            if qs[0] is not None and abs(base[2] - np.pi / 2) > STRAIGHT and not planned and shelf.rel is not None:
                back = follow(c2, d2, out, g_pose(c2, d2, qs[0]))
                if back is None or any(near_shelf(q, False) for q in back):
                    ok = False
                    bump("no way back out")
                out = qs[0]
            elif planned:
                out = qs[0]
            if ok and (shelf.drive_hits(d2, qs[0] if qs[0] is not None else qs[1], True) or shelf.drive_hits(d2, out, False)):
                ok = False
                bump("dish on the shelf in the way of driving in or out")
        if ok:
            if qs[0] is None:
                qs[0] = qs[1]  # the base brings the hand all the way in
            seq = [q for q in qs if q is not None]
            travel = sum(np.abs(b - a).sum() for a, b in zip(seq[:-1], seq[1:]))
            if held:  # don't swing or roll a dish around more than needed on the way there
                dq = np.abs(qs[0][1:] - d.qpos[ctrl.qadr[S]][1:])
                if dq[-1] > 2.0 and not may_turn:
                    bump("dish turned over on the way")
                    continue
                travel += 2 * dq.sum()
            if any(near_itself(ctrl, d2, a + t * (b - a)) for a, b in zip(seq[:-1], seq[1:]) for t in (0.2, 0.4, 0.6, 0.8)):
                bump("arm folds into itself between poses")  # go() turns the joints evenly, which isn't quite the straight line that was checked
                continue
            if ctrl.planner and not way_there(ctrl, base, qs[0], m.body(ignore[0]).id if held else None):
                bump("no clear way there")
                continue
            if accept is not None and not accept(base, qs, opt):
                bump("vetoed")
                continue
            if push:
                worst = 0.0
                for q in qs:
                    d2.qpos[c2.qadr[S]] = q
                    mujoco.mj_kinematics(m, d2)
                    mujoco.mj_comPos(m, d2)
                    jp = np.zeros((3, m.nv))
                    mujoco.mj_jacSite(m, d2, jp, None, m.site(f"{S}_tcp").id)
                    worst = max(worst, push * np.abs(jp[1, c2.dadr[S][1:]]).max())
                travel += 3 * worst  # N*m; the stock arms' shoulder gives up at about 7
            found.append((travel + (cost[opt] if cost else 0.0), base, qs, opt, planned))
            if len(found) >= keep:
                break
    if not found:
        return None
    best = min(found, key=lambda f: f[0])
    if shelf is not None:
        shelf.planned = best[4]
    return best[1:4]


def go(ctrl, q, seconds):
    """Move to arm targets q with the hand on a straight line."""
    m, d = ctrl.m, ctrl.d
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    d2.qpos[ctrl.qadr[S]] = q
    mujoco.mj_kinematics(m, d2)
    pose = [x.copy() for x in g.tcp_pose(m, d2, S)]
    path = follow(al.Controller(m, d2), d2, d.qpos[ctrl.qadr[S]].copy(), pose, 0.02) or [q]
    if np.abs(path[-1] - q).max() < 0.1:
        path[-1] = q
    for qk in path:
        ctrl.move_joints(S, qk, max(seconds / len(path), 0.05), transit=False)


def drive_raising(ctrl, base, q, seconds, item=None, opening=None, speed=0.4) -> bool:
    """Drive to `base`, out on the open floor, and unfold the arm to q as raise_to does as soon as there is room for it
    on the way. False, without moving, if that isn't possible."""
    if not together.ON or ctrl.planner is not None or speed < 0.15:
        return False
    now = np.array([ctrl.d.ctrl[a] for a in ctrl.aids[S]])
    up = np.r_[q[0], now[1:]]
    steps = [(up, max(1.0, (q[0] - now[0]) / 0.2))] if q[0] > now[0] + 0.05 else []
    return together.go(ctrl, base, al.chassis_blocked, S, then=[*steps, (np.asarray(q, float), max(seconds, (now[0] - q[0]) / 0.2))], held=item,
                       grip=None if opening is None else {S: opening}, pace=speed / 0.4, settle=0.1)


def drive_on(ctrl, base, item=None, speed=0.4, **old) -> None:
    """Drive to `base`, the arm as it is, in one go with curves if together.ON; else as g.drive_base with `old`."""
    if together.ON and ctrl.planner is None:
        at = ctrl.d.qpos[g.hands.of(ctrl.m).base]
        was = g.hands_up(ctrl, float(np.hypot(*(at[:2] - base[:2]))) + 0.5 * abs((at[2] - base[2] + np.pi) % (2 * np.pi) - np.pi), base)
        went = together.go(ctrl, base, al.chassis_blocked, S, held=item, pace=speed / 0.4)
        g.hands_down(ctrl, was)
        if went:
            return g.look_on_arrival(ctrl, *base)
    g.drive_base(ctrl, *base, speed=speed, **old)


def near_itself(ctrl, d2, q, spare=0.006) -> bool:
    """Whether two parts of the robot are within `spare` m of each other with the arm at q and everything else as in d2 (scratch data)."""
    d2.qpos[ctrl.qadr[S]] = q
    return ctrl.self_check is not None and ctrl.self_check.gap(d2)[0] < spare


def folds_into_itself(ctrl, q, spare=0.006) -> bool:
    """Whether the arm's straight joint move to q (the lift first, if it goes up) brings two parts of the robot within `spare` m of each other."""
    d2 = mujoco.MjData(ctrl.m)
    d2.qpos[:] = ctrl.d.qpos
    adr = ctrl.qadr[S]
    a = d2.qpos[adr].copy()
    b = np.r_[max(q[0], a[0]) if q[0] > a[0] + 0.05 else a[0], a[1:]]
    for q0, q1 in ((a, b), (b, np.asarray(q))):
        for t in np.linspace(0, 1, 2 + int(np.abs(q1 - q0).max() / 0.06))[1:]:
            d2.qpos[adr] = q0 + t * (q1 - q0)
            if ctrl.self_check.gap(d2)[0] < spare:
                return True
    return False


def raise_to(ctrl, q, seconds):
    """Big move through free space, planned if there is a planner; then wait for the lift: it
    climbs only about 0.2 m/s, and driving in early puts the dish under the shelf."""
    lift = ctrl.qadr[S][0]

    def wait():
        for _ in range(40):
            if abs(ctrl.d.qpos[lift] - q[0]) < 0.006:
                return
            ctrl.run(0.25)

    if np.abs(np.array([ctrl.d.ctrl[a] for a in ctrl.aids[S]]) - q).max() < 0.02:  # done on the way (drive_raising)
        return wait()
    if ctrl.planner and ctrl.planner.move(S, q):
        return wait()
    if ctrl.planner is None and folds_into_itself(ctrl, q) and ArmPlanner(ctrl).move(S, q):
        return wait()
    if q[0] > ctrl.d.qpos[lift] + 0.05:  # lift first, arm still: a folding arm can catch under the head's mount
        q1 = ctrl.d.qpos[ctrl.qadr[S]].copy()
        q1[0] = q[0]
        ctrl.move_joints(S, q1, max(1.0, (q[0] - ctrl.d.qpos[lift]) / 0.2), transit=False)
        wait()
    ctrl.move_joints(S, q, seconds, transit=False)
    wait()


def pick(ctrl, env, it, t, tr):
    """shelf_trials.pick's grasp, with the base solved together with the arm."""
    m, d = env.model, env.data
    b = m.body(it.name).id
    z0, pose = d.xpos[b][2], None
    if t in ("mug", "glass") and d.xmat[b][8] < 0:  # upside down: grasp it like an upright one standing there
        R = d.xmat[b].reshape(3, 3)
        pose = d.xpos[b] + R[:, 2] * scene.ITEM_TYPES[t].dims[2], R @ np.diag([1.0, -1.0, -1.0])
    if t == "glass":  # round: no side to prefer, so start from the front
        pose = (d.xpos[b].copy() if pose is None else pose[0]), np.eye(3)
    pre, grasp, opening = al.grasp_poses(m, d, it.name, t, pose)
    if t == "side_plate":  # 2.5 cm shallower, so the fingers stay outside the shelf later
        pre, grasp = (pre[0] - 0.025 * Y, pre[1]), (grasp[0] - 0.025 * Y, grasp[1])
    if t == "bowl":  # hand leaning along the bowl's sloping front wall instead of straight down
        rb, rt, h, _ = scene.ITEM_TYPES[t].dims
        a = np.array([0.0, rt - rb, -h]) / np.hypot(rt - rb, h)
        R = g.tcp_frame(a, np.cross(a, [1.0, 0, 0]))
        P = d.xpos[m.body(it.name).id] + np.array([0, -rt, h]) + 0.030 * a
        pre, grasp, opening = (P - 0.10 * a, R), (P, R), 0.03
    if t == "bowl" and d.xmat[b][8] < 0:  # upside down: pinch round the foot, hand sloping so it can stay out of the shelf
        tilted = []
        for tilt in (0.6, 0.9, 1.2):  # rad from straight down
            a = np.sin(tilt) * Y - np.cos(tilt) * Z
            R = g.tcp_frame(a, [1.0, 0, 0])
            P = d.xpos[b] + 0.004 * d.xmat[b].reshape(3, 3)[:, 2] + 0.012 * -a
            tilted.append(((P - 0.10 * a, R), (P, R)))
        opening = 0.05
    if t in st.PINCH_FRAC:
        dz = (st.PINCH_FRAC[t] - 0.55) * scene.ITEM_TYPES[t].dims[2] * Z
        pre, grasp = (pre[0] + dz, pre[1]), (grasp[0] + dz, grasp[1])
    stats = {}
    tr.stage = "plan pick"
    pl = None
    c = d.xpos[m.body(it.name).id]
    turned = {"bowl": (0.4, -0.4, 0.8, -0.8), "glass": (0.4, -0.4, 0.8, -0.8)}
    if t == "mug":  # its handle may point anywhere but at the palm
        handle = d.xmat[b].reshape(3, 3)[:, 0]
        turned["mug"] = [a for a in (0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.57, -1.57)
                         if (g.rot_about(Z, a) @ grasp[1][:, 2]) @ handle > -0.5]
    ways_round = ((0.0,), turned[t]) if t in turned else ((0.0,),)
    searches = [(k, a, False) for k in range(2) for a in ways_round]  # second time: a longer search
    if t == "bowl" and d.xmat[b][8] < 0:  # last resort: held at the steepest tilt, the bowl doesn't go onto the first shelf
        searches.append((1, ways_round[0] + ways_round[1], True))
    for seed, turns, steep in searches:
        if pl is None:  # a round dish can be held from other sides, if the front is out of reach
            ways = (tilted[:1] if steep else tilted[1:]) if t == "bowl" and d.xmat[b][8] < 0 else [(pre, grasp)]
            grips = [[(c + g.rot_about(Z, a) @ (p - c), g.rot_about(Z, a) @ R) for p, R in way] for way in ways for a in turns]
            pl = plan(ctrl, [[(p[0] + 0.12 * Z, p[1]), p, q, (q[0] + 0.15 * Z, q[1])] for p, q in grips], 2,
                      [it.name], stats, tries=1200 * (1 + 2 * seed), seed=seed)
    if pl is None:
        tr.notes.append(f"no base pose reaches the grasp {stats}")
        return False
    base, qs, _ = pl
    tr.stage = "grasp"
    if drive_raising(ctrl, (base[0], -1.1, base[2]), qs[0], 3.0, opening=opening):
        raise_to(ctrl, qs[0], 3.0)
    else:
        g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=-1.1, keep_out=al.chassis_blocked)
        raise_to(ctrl, qs[0], 3.0)  # unfold away from the counter, then drive in over the item
        g.set_gripper(ctrl, S, opening)
    drive_on(ctrl, base, clear_y=None)
    go(ctrl, qs[1], 1.0)
    go(ctrl, qs[2], 1.2)  # the planned arm poses; solving again here could flip the hand over next to the dish
    g.close_gripper(ctrl, S)
    go(ctrl, qs[3], 1.2)
    ctrl.run(0.3)
    tilt = np.degrees(np.arccos(np.clip(abs(d.xmat[b][8]), 0, 1)))
    tr.notes.append(f"tilts {tilt:.0f} deg in the fingers after lifting")
    if not (g.holding(m, d, S, it.name) and d.xpos[b][2] > z0 + 0.05):
        tr.notes.append("lost or never held the item when lifting")
        return False
    return True


def run_awake(ctrl, seconds):
    """Let things settle with nothing asleep: MuJoCo's sleep also freezes a dish that has only just begun to tip."""
    p = str(Path(__file__).resolve().parents[1] / "dishwasher_cycle")
    if p not in sys.path:
        sys.path.append(p)
    import cycle

    cycle.run_awake(ctrl, seconds)


def put_on_shelf(ctrl, env, it, t, tr, shelf, clear=0.008, aside=False, seed=0, release=0.05, pushes=None, leave=None,
                 ask=None, tries=2500):
    # ask: a grasp transform; only say whether the dish, standing somewhere now, could be put there when held so
    # pushes: m higher, for each time it is pushed in, until it is seen to be in
    # None: low on a bowl that stands on its foot, because slippery fingers slide over its rim
    # leave: how the open hand gets off the dish, before it backs out
    # aside: a bowl goes to one side of the bay, so that a second one fits
    m, d = env.model, env.data
    b = m.body(it.name).id
    zone = scene.make_zones()[shelf]
    others = shelved_bodies(m)
    floor = zone.lo[2]
    spec = scene.ITEM_TYPES[t]
    rel = ask or g.grasp_transform(m, d, S, it.name)
    iR = d.xmat[b].reshape(3, 3).copy()
    push = plate = spec.kind == "plate"
    up = 1.0 if iR[2, 2] > 0 else -1.0  # stays the way up it was picked
    if t == "bowl" and up < 0:  # held by its foot, out near the shelf's edge
        push = True
        iR = st.upright(iR @ np.diag([1.0, -1.0, -1.0])) @ np.diag([1.0, -1.0, -1.0])
    elif t == "bowl":
        push = True  # set down as it hangs from the rim pinch, hand outside the bay; it rocks flat
    else:
        iR = st.upright(iR @ np.diag([1.0, up, up])) @ np.diag([1.0, up, up])
    if pushes is None:
        pushes = (-0.018, -0.018, -0.022, -0.006, 0.0) if t == "bowl" and up > 0 else (0.0, 0.006, -0.006, 0.0)
    low = st.item_low(m, d, b, iR)
    if others and plate:  # on top of the stack
        floor = max(d.xpos[o][2] for o in others) + spec.dims[1] / 2
    z = floor - low + clear
    edge = zone.lo[1]
    cx = (zone.lo[0] + zone.hi[0]) / 2
    if others and t == "bowl":  # beside the bowls that are there
        r = spec.dims[1] + 0.012
        cx = zone.hi[0] - r if d.xpos[others[0]][0] < cx else zone.lo[0] + r
    elif aside and t == "bowl":
        cx = zone.lo[0] + spec.dims[1] + 0.012
    tcp_off = g.tcp_for_item(rel, np.zeros(3), iR)[0]  # TCP relative to the item's origin
    if plate:
        # front rim over the edge far enough for the fingers (tips ~2.5 cm past the TCP) to
        # stay outside, but the plate's centre at least 2 cm in, so it doesn't tip off
        spots = [(cx, y) for y in (edge + 0.02, edge + 0.035, edge + 0.05)]
        if others:  # further in: the stack below only holds it up from its own rim on
            ys = edge + np.array([0.035, 0.05, 0.065])
            if t in MESHES:  # real plates tip forward if they rest on the front of the stack's rim only
                ys = d.xpos[others[0]][1] - spec.dims[0] * np.array([0.6, 0.5, 0.4])
            spots = [(cx, y) for y in ys]
    elif t == "bowl":
        spots = [(cx, y) for y in (edge + 0.05, edge + 0.035, edge + 0.02)]
    else:
        spots = free_spots(m, d, zone, t) if others else scene.shelf_spots(zone, t)
        if not spots:
            tr.notes.append("no free spot")
            return False
    spins = (0.0, 0.35, -0.35) if push else (0.0, 0.25, -0.25, 0.5, -0.5)
    in_front = set()  # cups: also at the front of each gap, where the hand stays outside, to push in after
    if others and not push:
        in_front = {(x, edge + 0.035) for x, y in spots if y == min(y for _, y in spots)}
        spots = spots[:8] + sorted(in_front)
    tr.stage = "plan place"
    aim = d.site_xmat[m.site(f"{S}_tcp").id].reshape(3, 3)[:, 2]
    turn = 0.0 if plate else np.arctan2(aim[0], aim[1])  # hand pointing straight into the cupboard
    options, cost, where, far, stats = [], [], [], [], {}
    rad = spec.dims[0] if plate else spec.dims[1]
    for xy in spots:
        ip = np.array([xy[0], xy[1], z])
        # the bowl comes in and down together: the hand above it only just clears the next shelf
        over = ip + ([0, -0.03, 0.012] if t == "bowl" else [0, 0, 0.03])
        # start 10 cm further out; the base drives the hand straight in from there, so the
        # arm doesn't have to fold all the way back out of the cupboard
        out = over - 0.10 * Y
        for a in turn + np.array(spins):  # dishes are round: any heading of the hand will do
            poses = [g.tcp_for_item(rel, p, g.rot_about(Z, a) @ iR) for p in (out, over, ip)]
            P, R = poses[-1]
            if t == "bowl" or others and not push:
                poses.append((P - 0.07 * R[:, 2], R))  # off the rim first, the way the hand points
            else:
                poses.append((P - 0.08 * Y, R))  # fingers off the dish; then the base backs away
            far.append(g.tcp_for_item(rel, np.array([xy[0], min(over[1], edge - rad - 0.03), over[2]]),
                                      g.rot_about(Z, a) @ iR))
            options.append(poses)
            where.append(100 * (xy[1] - edge))
            cost.append((spots[0][1] - xy[1]) * 100 if leave else 0.0 if push else 6.0 if xy in in_front else 0.15 * (spots[0][1] - xy[1]) * 100)  # cups: deeper is better
    bay = Shelf(ctrl, it.name, rel)
    pl = plan(ctrl, options, 2, [it.name], stats, held=True, cost=cost, far=far, tries=tries * (1 + 2 * seed),
              base_does=(0,) if t == "bowl" else (0, 3), shelf=bay, seed=seed)
    if ask:
        return pl is not None
    if pl is None:
        top = sorted(stats.items(), key=lambda kv: -kv[1])[:5]
        tr.notes.append(f"no base pose: {dict(top)}; TCP {tcp_off.round(3).tolist()} from item centre")
        return False
    base, qs, opt = pl
    planned = bay.planned
    nudge = opt // len(spins) >= len(spots) - len(in_front)
    tr.notes.append(f"set down with its centre {where[opt]:.0f} cm behind the shelf edge, "
                    f"base heading {np.degrees(base[2]) - 90:+.0f} deg off straight")
    tr.stage = "carry"
    if not drive_raising(ctrl, (base[0], -1.1, base[2]), qs[0], 3.0, it.name):
        g.drive_base(ctrl, d.qpos[m.joint("base_x").qposadr[0]], -1.1, d.qpos[m.joint("base_yaw").qposadr[0]], clear_y=None)
        g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None)
    # raise in front of the cupboard, away from the counter; no folding with a dish in hand
    raise_to(ctrl, qs[0], 3.0)
    drive_on(ctrl, base, it.name, clear_y=None)
    go(ctrl, qs[0], 0.5)
    if not g.holding(m, d, S, it.name):
        tr.notes.append("dropped while carrying")
        return False
    tr.stage = "place"
    if not (planned and ctrl.planner.move(S, qs[1])):
        go(ctrl, qs[1], 2.0)
    go(ctrl, qs[2], 1.0)
    (g.open_slowly if leave else g.set_gripper)(ctrl, S, release, seconds=0.8)  # m each finger opens to let go
    if leave:
        ctrl.run(0.3)
        leave()
    for q in qs[3:]:
        if q is not None:
            go(ctrl, q, 1.2)
    if planned and ctrl.planner.move(S, qs[0]):
        pass
    elif planned or (not push and abs(base[2] - np.pi / 2) > STRAIGHT):
        go(ctrl, qs[0], 1.5)  # arm out of the cupboard before the base moves
    drive_on(ctrl, (d.qpos[m.joint("base_x").qposadr[0]], -1.1, d.qpos[m.joint("base_yaw").qposadr[0]]), clear_y=None)
    if push or nudge:
        tr.notes.append(f"after letting go: centre y {d.xpos[b][1] - edge:+.3f} from edge, z.up {d.xmat[b][8]:.2f}")
        r = spec.dims[0] if plate else spec.dims[1]
        inv = t == "bowl" and up < 0  # rim down: push there
        # low on cups, or they tip over instead of sliding
        h = 0.020 if plate or inv else (0.6 if t == "bowl" else 0.3) * spec.dims[2]
        under = 0.0 if plate or inv else (1 - h / spec.dims[2]) * (spec.dims[1] - spec.dims[0])  # wall inside the rim there
        tip = 0.006  # fingertips past the TCP
        Rp = g.tcp_frame(Y, [1.0, 0, 0])  # fingers side by side
        g.close_gripper(ctrl, S, seconds=0.6)
        done = 0
        for dz in pushes:  # again if the fingers slip over or under the rim
            if plate:
                floor = d.xpos[b][2] - spec.dims[1] / 2  # real plates sink into the one below
            if plate and t in MESHES:  # and have a thin rim at the top, front up while they lean on the stack
                n = d.xmat[b].reshape(3, 3)[:, 2]
                h = spec.dims[1] - 0.003 + r * n[1] / n[2]
            ends = [np.array([d.xpos[b][0], y - tip, floor + h + dz])
                    for y in (d.xpos[b][1] - r - 0.05, edge + RIM_IN + under)]
            # a push may start from another base pose than the one the dish was set down from
            tr.stage = "plan push"
            pl = plan(ctrl, [[(e, Rp) for e in ends]], 1, [it.name], stats := {},
                      shelf=Shelf(ctrl, it.name, None),
                      **(dict(push=20.0, keep=15) if others else {}))  # a plate drags its stack along
            if pl is None:
                tr.notes.append(f"no base pose for the push: {stats}")
                continue
            done += 1
            base, qs, _ = pl
            tr.stage = "push in"
            if not drive_raising(ctrl, (base[0], -1.1, base[2]), qs[0], 2.5):
                g.drive_base(ctrl, base[0], -1.1, base[2], clear_y=None)
            raise_to(ctrl, qs[0], 2.5)
            drive_on(ctrl, base, clear_y=None)
            go(ctrl, qs[1], 2.0)
            go(ctrl, qs[0], 1.0)
            ctrl.run(0.5)
            tr.notes.append(f"pushed {1000 * dz:+.0f} mm: front {1000 * (d.xpos[b][1] - r - edge):+.0f} mm behind the edge")
            if d.xpos[b][1] - r > edge - 0.005 or d.xpos[b][2] < zone.lo[2] - 0.02:
                break
        if not done:
            return False
    run_awake(ctrl, 1.0)
    c, Rf = d.xpos[b], d.xmat[b].reshape(3, 3)
    r = spec.dims[0] if plate else spec.dims[1]
    tr.success = bool(zone.lo[0] < c[0] < zone.hi[0] and c[1] - r > edge - 0.005 and c[1] < zone.hi[1]
                      and zone.lo[2] - 0.01 < c[2] < zone.hi[2] and up * Rf[2, 2] > 0.95)
    if others and plate:
        tr.success &= bool(c[2] > max(d.xpos[o][2] for o in others) + 0.004)
    tr.notes.append(f"rests with its front {100 * (c[1] - r - edge):+.1f} cm behind the edge, z.up {Rf[2, 2]:.2f}"
                    + ("" if tr.success else f", at {(c - zone.lo).round(3).tolist()} from the bay's corner, bay {(zone.hi - zone.lo).round(3).tolist()}"))
    tr.stage = "done"
    return tr.success


def run(seed, t, robot, shelf="shelf_0_0", cab_z0=None, counter_z=None, on_step=None, jitter=0.0,
        lift_extra=None, spacing=None, riser=None,
        riser_arms=None, planner=False, full=False):
    al.VARIANT, al.LIFT_EXTRA = ROBOTS[robot]
    if lift_extra is not None:
        al.LIFT_EXTRA = lift_extra
    al.RISER, al.RISER_ARMS = riser, riser_arms
    if counter_z is not None:
        scene.set_counter_height(counter_z)
    if cab_z0 is not None:
        scene.set_cupboard_height(cab_z0, spacing)
    others = shelved(t, scene.make_zones()[shelf], np.random.default_rng(500 + seed)) if full else ()
    env, it = al.build(0, t, others=others)  # layout 0 has every dish type; seeds move the start (--jitter)
    if jitter:  # move the dish along the counter (cups and bowls also back)
        rng = np.random.default_rng(100 + seed)
        a = env.model.jnt_qposadr[env.model.body_jntadr[env.model.body(it.name).id]]
        env.data.qpos[a] += rng.uniform(-jitter, jitter)
        if scene.ITEM_TYPES[t].kind != "plate":
            env.data.qpos[a + 1] += rng.uniform(0, jitter / 2)
        mujoco.mj_forward(env.model, env.data)
    bumps = Bumps(env.model, S, ignore=[it.name], fingers=False)

    def step(m, d):
        bumps(m, d)
        if on_step:
            on_step(m, d)

    ctrl = al.Controller(env.model, env.data, on_step=step)
    if planner:
        ctrl.planner = ArmPlanner(ctrl)
    tr = al.Trial(it.name, t)
    ctrl.run(1.0)
    before = {b: env.data.xpos[b].copy() for b in shelved_bodies(env.model)}
    tr.grasped = pick(ctrl, env, it, t, tr)
    if tr.grasped:
        put_on_shelf(ctrl, env, it, t, tr, shelf)
    if before:  # dishes that were there: none may tip over or leave the shelf
        d, z = env.data, scene.make_zones()[shelf]
        tr.moved = max(float(np.linalg.norm(d.xpos[b] - p)) for b, p in before.items())
        fine = all(d.xmat[b][8] > 0.95 and np.all(d.xpos[b] > z.lo - 0.02) and np.all(d.xpos[b] < z.hi) for b in before)
        tr.success = bool(tr.success and fine)
        tr.notes.append(f"{len(before)} dishes were there, moved by up to {100 * tr.moved:.1f} cm" + ("" if fine else ", KNOCKED OVER OR OFF"))
    tr.bumps, tr.sim_s = bumps.pairs, float(env.data.time)
    tr.plans = [(p["how"], p["why"], p["seconds"]) for p in ctrl.planner.log] if planner else []
    return tr


def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall", choices=sorted(ROBOTS))
    ap.add_argument("--types", nargs="+", default=st.TYPES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--shelf", default="shelf_0_0")
    ap.add_argument("--cab-z0", type=float, default=None, help="first shelf's floor (m), default 1.40")
    ap.add_argument("--spacing", type=float, default=None, help="shelf spacing (m), default 0.22; needs --cab-z0")
    ap.add_argument("--lift-extra", type=float, default=None, help="lift travel beyond the stock 1.2 m, for any robot")
    ap.add_argument("--riser", type=float, default=None, help="post between lift carriage and arm (m)")
    ap.add_argument("--riser-arms", default=None, choices=["r", "l", "rl"], help="which arms have that post")
    ap.add_argument("--arm", default=None, choices=["r", "l"],
                    help="arm that does the work (default: right, or the one on the post)")
    ap.add_argument("--counter-z", type=float, default=None, help="counter top height (m), default 0.90")
    ap.add_argument("--jitter", type=float, default=0.0,
                    help="move the dish's start by up to this many metres along the counter (differs per seed)")
    ap.add_argument("--planner", action="store_true", help="plan the big arm moves (robot/aharobot/planning.py)")
    ap.add_argument("--full", action="store_true", help="shelf that already holds dishes of the same type (differs per seed)")
    ap.add_argument("--scanned", nargs="*", default=[], help="realistic dishes to use, e.g. mug_white (dish_unloading/scanned.py)")
    ap.add_argument("--gif", default=None, help="folder for GIFs")
    args = ap.parse_args()
    S = st.SIDE = args.arm or ("l" if args.robot.endswith("onepost") else "r")
    if args.scanned:
        from dish_unloading import scanned

        scanned.use(*args.scanned)
    n = k = 0
    for seed in args.seeds:
        for t in args.types:
            frames, rend = [], [None]

            def on_step(m, d, c=[0]):
                c[0] += 1
                if c[0] % 100 == 0:
                    if rend[0] is None:
                        rend[0] = mujoco.Renderer(m, 360, 480)
                    rend[0].update_scene(d, "cupboard_cam")
                    frames.append(rend[0].render())

            t0 = time.time()
            tr = run(seed, t, args.robot, args.shelf, args.cab_z0, args.counter_z, on_step if args.gif else None,
                     args.jitter, args.lift_extra, args.spacing, args.riser,
                     args.riser_arms, args.planner, args.full)
            n, k = n + 1, k + bool(tr.success)
            print(json.dumps(dict(robot=args.robot, seed=seed, type=t, success=bool(tr.success), stage=tr.stage,
                                  notes=tr.notes, arm_bumps=tr.bumps, moved_cm=round(100 * getattr(tr, "moved", 0), 1), sim_s=round(tr.sim_s, 1), plans=tr.plans,
                                  wall_s=round(time.time() - t0, 1))), flush=True)
            if frames:
                import imageio

                os.makedirs(args.gif, exist_ok=True)
                imageio.mimsave(os.path.join(args.gif, f"{args.robot}_{t}_{seed}.gif"), frames, duration=0.05, loop=0)
    print(f"{args.robot}: {k} of {n} on the shelf")


if __name__ == "__main__":
    main()
