"""Shared AhaRobot manipulation layer for MuJoCo scenes: base placement, driving,
gripper closing with real contact, grasp checks and carrying a held object to a pose.

Conventions
-----------
* A TCP frame is a 3x3 matrix whose columns are the TCP x, y, z axes in world:
  z = approach direction (out of the gripper), y = finger opening direction.
  `tcp_frame(approach, opening)` builds one.
* Grasps are physical: the fingers are position-controlled and squeeze with up to the
  actuator's force limit (40 N per finger). Nothing is welded.
* The base is the model's planar x/y/yaw base, driven with its velocity actuators.
  `drive_base` goes through a waypoint `clear_y` in front of the kitchen so the
  chassis doesn't cross an open dishwasher door; pass clear_y=None to go straight.

Typical use (see sim/dishwasher_loading/dishwasher_loading/aharobot_loading.py):

    ctrl = Controller(m, d)
    plan = plan_base(m, d, "r", [pre_pose, grasp_pose], near=item_xy, ignore=[item])
    drive_base(ctrl, *plan.base)
    move_tcp_pose(ctrl, "r", *pre_pose); move_tcp_pose(ctrl, "r", *grasp_pose)
    close_gripper(ctrl, "r"); assert holding(m, d, "r", item)
    rel = grasp_transform(m, d, "r", item)
    carry_to(ctrl, "r", rel, item_pos_target, item_R_target)
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from aharobot_utils import GRIPPER, GRIPPER_OPEN, Controller  # noqa: F401

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import hands  # noqa: E402
import self_check  # noqa: E402
from compute import job  # noqa: E402  (the heavy searches may run on another computer: robot/compute)

FINGERS = {s: (f"link_{s}7l", f"link_{s}7r") for s in "rl"}


# ---------------------------------------------------------------------------- frames
def tcp_frame(approach, opening) -> np.ndarray:
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(opening, float)
    y = y - z * (y @ z)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def rot_about(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def quat_to_R(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


# ------------------------------------------------------------------------ collisions
LIFTS_OFF = ("used_rags",)  # bodies that ride on the robot and go where it goes, but that a hand can take: to the planner they are things, not robot


def robot_bodies(m) -> set[int]:
    root = m.body("base_link").id
    out = set()
    for b in range(m.nbody):
        p = b
        while p not in (0, root):
            p = m.body_parentid[p]
        if p == root and m.body(b).name not in LIFTS_OFF:
            out.add(b)
    return out


def subtree(m, body: str) -> set[int]:
    root = m.body(body).id
    out = {root}
    for b in range(m.nbody):
        p = b
        while p not in (0, root):
            p = m.body_parentid[p]
        if p == root:
            out.add(b)
    return out


def robot_collisions(m, d, ignore=(), tol=0.003, touch_ok=(), touch_tol=0.012, self_collide=False):
    """(robot body, other body) pairs that interpenetrate more than `tol` (after mj_forward).

    Robot bodies named in `touch_ok` (e.g. fingers pinching something flat off a counter)
    may press up to `touch_tol` into things. With self_collide, robot links touching each
    other count too (e.g. a rolled wrist hitting the forearm), except finger on finger."""
    ok = {m.body(n).id for n in touch_ok}
    rb = robot_bodies(m)
    ign = set()
    for name in ignore:
        ign |= subtree(m, name)
    fingers = {m.body(f).id for fs in FINGERS.values() for f in fs}
    hits = []
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        r1, r2 = b1 in rb, b2 in rb
        if c.dist > -tol or not (r1 or r2):
            continue
        if r1 and r2:
            if self_collide and not (b1 in fingers and b2 in fingers):
                hits.append((m.body(b1).name, m.body(b2).name))
            continue
        other = b2 if r1 else b1
        mine = b1 if r1 else b2
        if other in ign or (mine in ok and c.dist > -touch_tol):
            continue
        hits.append((m.body(b1 if r1 else b2).name, m.body(other).name))
    if self_collide:
        hits += [(f"link_{s}4", f"link_{s}6") for s in "rl" if wrist_gap(m, d, s) < 0]
    return hits


def open_fingers(m, d, side, opening):
    """Put both fingers this far (m each) from the middle, in scratch data. The left one's joint counts downwards."""
    d.qpos[m.joint(f"joint_{side}7l").qposadr[0]] = -opening
    d.qpos[m.joint(f"joint_{side}7r").qposadr[0]] = opening


def can_open(m, d2, side, opening) -> bool:
    """Whether the fingers can open this far (m each) without hitting the robot itself: an arm folded
    tightly can trap one against the upper arm, and then neither lets go. d2 is scratch data."""
    adr = [m.joint(f"joint_{side}7{f}").qposadr[0] for f in "lr"]
    before = d2.qpos[adr].copy()
    d2.qpos[adr] = np.sign(before + 1e-9 * np.array([-1, 1])) * opening
    mujoco.mj_forward(m, d2)
    rb, fingers = robot_bodies(m), {m.body(f).id for f in FINGERS[side]}
    free = not any(c.dist < -0.001 and {b1, b2} <= rb and len({b1, b2} & fingers) == 1
                   for c in d2.contact[:d2.ncon] for b1, b2 in [m.geom_bodyid[[c.geom1, c.geom2]].tolist()])
    d2.qpos[adr] = before
    return free


SELF_ROOM = 0.010  # m between an arm and the rest of the robot where there's a choice: a hand is some mm off before calibration
WRIST_ARM = 0.05  # m from the wrist's joints to where the gripper's base meets the housing, roughly
BETWEEN = 4  # places checked per step (4 cm at most) of a straight way: a wire of the rack is thinner than the step
MORE = 12  # directions or solutions looked through for that, once there is a plan with less
_SELF: dict = {}
_HIDES: dict = {}


def wrist_gap(m, d, side) -> float:
    """About how far (m) the base of the gripper is from the wrist's housing: collision shapes leave this pair out, and
    self_check.py goes by the two wrist angles instead. 9.0 where they can't meet, and for the pitch arm."""
    if np.allclose(m.jnt_axis[m.joint(f"joint_{side}3").id], [0, 1, 0]):  # as Controller.pitch_arm
        return 9.0
    if _HIDES.get("m") is not m:
        _HIDES.update(m=m, hides=self_check.hides_wrist(m))
    if not _HIDES["hides"]:
        return 9.0
    bend, turn = (d.qpos[m.joint(f"joint_{side}{k}").qposadr[0]] for k in (5, 6))
    angle = self_check.wrist_angle(self_check.WRISTS[side] * bend, turn)
    return WRIST_ARM * float(self_check.WRIST_TOUCH - angle) if angle else 9.0


def see_from(m, margin):
    """Contacts in the model m are noticed from `margin` (m) away: one number, or one for each geom. Use this and not geom_margin alone: MuJoCo skips two bodies
    whose boxes don't overlap before it looks at their geoms, and goes by body_margin there, which only the compiler sets."""
    m.geom_margin[:] = margin
    m.body_margin[:] = 0.0
    np.maximum.at(m.body_margin, m.geom_bodyid, m.geom_margin)


def self_gap(m, d, side) -> float:
    """Least room (m, at most SELF_ROOM) between the arm of `side` and the robot's other parts with the joints at d.qpos. Parts
    that sit together by design, such as the two fingers, don't count."""
    if _SELF.get("m") is not m:
        mine = np.isin(m.geom_bodyid, list(robot_bodies(m))) & ((m.geom_contype | m.geom_conaffinity) > 0)
        pm = copy.copy(m)
        pm.geom_contype[:] = pm.geom_conaffinity[:] = mine
        see_from(pm, np.where(mine, SELF_ROOM, 0.0))
        pm.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        _SELF.update(m=m, pm=pm, pd=mujoco.MjData(pm), arm={s: subtree(m, f"link_{s}1") for s in "rl"},
                     hand={m.body(f).id: s for s, fs in FINGERS.items() for f in fs})
    pm, pd, arm, hand = _SELF["pm"], _SELF["pd"], _SELF["arm"][side], _SELF["hand"]
    pd.qpos[:] = d.qpos
    mujoco.mj_kinematics(pm, pd)
    mujoco.mj_comPos(pm, pd)
    mujoco.mj_collision(pm, pd)
    n = pd.ncon
    return min([SELF_ROOM, wrist_gap(m, d, side)] + [dist for (a, b), dist in zip(m.geom_bodyid[pd.contact.geom[:n]].tolist(), pd.contact.dist[:n].tolist())
                              if (a in arm or b in arm) and not (a in hand and hand[a] == hand.get(b))])


SELF_STOP = 0.005  # m: a move that isn't planned stops before the arm gets this close to the rest of the robot


def own_way(m, d, side, path) -> int:
    """How many of the joint positions in `path` the arm of `side` can go to, one after another from d.qpos, before it comes
    within SELF_STOP of the rest of the robot. An arm that is that close already may still move away."""
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    adr = [m.joint(f"joint_{side}{k}").qposadr[0] for k in range(1, 7)]
    last, now = self_gap(m, d2, side), np.array(d.qpos[adr])
    for i, q in enumerate(path):
        n = max(1, int(np.ceil(np.abs(np.asarray(q)[1:] - now[1:]).max() / 0.05)), int(np.ceil(abs(q[0] - now[0]) / 0.02)))
        for a in np.linspace(0, 1, n + 1)[1:]:
            d2.qpos[adr] = now + a * (np.asarray(q) - now)
            gap = self_gap(m, d2, side)
            if gap < SELF_STOP and gap < last - 1e-4:
                return i
            last = gap
        now = np.array(q)
    return len(path)


def way_down_clear(ctrl, d2, side, poses, qs, ignore) -> bool:
    """Whether the arm of `side`, with the base as in d2, gets from each pose to the next in a straight line without anything but
    `ignore` being touched, fingers included, and without being there either. Leaves the arm at the last pose."""
    m, adr = ctrl.m, ctrl.qadr[side]
    for (p0, R0), (p1, _), q0, q1 in zip(poses, poses[1:], qs, qs[1:]):
        q, n = np.asarray(q0), max(1, int(np.ceil(np.linalg.norm(np.asarray(p1) - p0) / 0.01)))
        for k in range(1, n + 1):
            d2.qpos[adr] = q
            if k < n:
                new, err = ctrl._ik_once(side, np.asarray(p0) + (np.asarray(p1) - p0) * k / n, False, 40, None, R0)
                if err > 0.006 or np.abs(new - q)[1:].max() > 0.5:
                    return False
                q = new
            else:
                q = np.asarray(q1)
            d2.qpos[adr] = q
            mujoco.mj_forward(m, d2)
            if robot_collisions(m, d2, ignore, self_collide=True):
                return False
    return True


# ------------------------------------------------------------------- base placement
@dataclass
class BasePlan:
    base: tuple[float, float, float]  # x, y, yaw
    qs: list[np.ndarray]  # arm joint targets (lift + 5) for each requested TCP pose
    err: float


def _set_base(m, d, x, y, yaw):
    for j, v in (("base_x", x), ("base_y", y), ("base_yaw", yaw)):
        d.qpos[m.joint(j).qposadr[0]] = v


@job(back=("stats",), hurry=6.0)
def plan_base(m, d, side, tcp_poses, near, ignore=(), radii=(0.30, 0.38, 0.46, 0.54),
              n_dirs=24, yaw_offsets=(0.0, 0.35, -0.35, 0.7, -0.7), keep_out=None, tol=0.006,
              touch_ok=None, stats: dict | None = None, self_collide=False, aligned_first=False,
              first_ignore=None, open_to=None, placing=False):
    """Find a base pose from which `side` can reach every (pos, R) in `tcp_poses` without
    the robot overlapping anything (bodies named in `ignore`, e.g. the item, excepted).
    Pass a dict as `stats` to count why candidates were rejected (IK error or collision).
    self_collide=True also rejects arm poses where the robot's own links overlap.
    `first_ignore` replaces `ignore` at the first pose, e.g. () where the hand is still
    clear of the item, so that no other part of the arm may overlap the item either.
    `open_to`: the fingers must have room to open this far at the last pose (`can_open`).

    `placing`: for putting something down, rather the plans whose way down between the poses is clear too (`way_down_clear`): a
    finger on the rim of a rack gets pushed back into the arm.

    Candidates sit on rings around `near` (x, y), facing it with a few yaw offsets.
    `keep_out(x, y, yaw) -> bool` can veto base poses (e.g. over an open door).
    Returns the plan with the smallest summed IK error, or None. The fingers of `side`
    may lightly touch things at the last pose (`touch_ok`, default: those fingers).
    """
    if touch_ok is None:
        touch_ok = FINGERS[side]
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    ctrl = Controller(m, d2)
    if ctrl.pitch_arm:
        # The pitch arm is ~0.8 m long and folds badly up close: stand further back.
        radii = tuple(dict.fromkeys(round(r + dr, 3) for dr in (0.15, 0.25, 0.0) for r in radii))
    other = "l" if side == "r" else "r"
    other_lift = float(d.qpos[ctrl.qadr[other][0]])
    other_lift = other_lift if other_lift > 1.05 else 1.0  # parked higher up (planning.py), or as usual
    best = thin = None  # thin: the best with less than SELF_ROOM between the robot's own parts
    left = MORE
    near = np.asarray(near, float)[:2]
    # rings of groups of candidate ((x, y), yaw): one group per direction around `near`, its
    # yaw offsets inside; the search stops after a group once a good enough plan is found
    rings = [[[(near + r * np.array([np.cos(a), np.sin(a)]), np.arctan2(-np.sin(a), -np.cos(a)) + off)
               for off in yaw_offsets] for a in 2 * np.pi * np.arange(n_dirs) / n_dirs] for r in radii]
    if ctrl.pitch_arm:
        aligned = _pitch_aligned_bases(m, d2, ctrl, side, tcp_poses[-1])
        # Tried after the rings, not before: with aligned poses first the plate pinches
        # slipped (0 of 6 plates loaded against 6 of 6), though cutlery did better.
        # aligned_first=True: much quicker where the hand's direction has to be exact.
        rings = aligned + rings if aligned_first else rings + aligned
    for ring in rings:
        for group in ring:
            for (bx, by), yaw in group:
                if keep_out is not None and keep_out(bx, by, yaw):
                    if stats is not None:
                        stats["keep_out"] = stats.get("keep_out", 0) + 1
                    continue
                d2.qpos[:] = d.qpos
                _set_base(m, d2, bx, by, yaw)
                # both lifts up (arms clear of counters) before checking the base
                d2.qpos[ctrl.qadr[other][0]] = other_lift
                d2.qpos[ctrl.qadr[side][0]] = 1.0
                mujoco.mj_forward(m, d2)
                hits = robot_collisions(m, d2, ignore)
                if hits:
                    if stats is not None:
                        stats["base_collide"] = stats.get("base_collide", 0) + 1
                        for h in hits:
                            stats.setdefault("hits", {}).setdefault(str(h), 0)
                            stats["hits"][str(h)] += 1
                    continue
                qs, tot, ok, room = [], 0.0, True, SELF_ROOM
                for i, (pos, R) in enumerate(tcp_poses):
                    q, err = ctrl.ik_pose(side, pos, R, iters=150)
                    if err > tol:
                        ok = False
                        if stats is not None:
                            stats[f"ik_fail_pose{i}"] = stats.get(f"ik_fail_pose{i}", 0) + 1
                            stats["best_err"] = min(stats.get("best_err", 9.0), float(err))
                        break
                    d2.qpos[ctrl.qadr[side]] = q
                    mujoco.mj_forward(m, d2)
                    last = i == len(tcp_poses) - 1
                    skip = ignore if i or first_ignore is None else first_ignore
                    hits = robot_collisions(m, d2, skip, touch_ok=touch_ok if last else (),
                                            self_collide=self_collide)
                    if hits:
                        ok = False
                        if stats is not None:
                            stats[f"collide_pose{i}"] = stats.get(f"collide_pose{i}", 0) + 1
                            for h in hits if isinstance(hits, (list, tuple, set)) else []:
                                stats.setdefault("hits", {}).setdefault(str(h), 0)
                                stats["hits"][str(h)] += 1
                        break
                    if last and open_to is not None and not can_open(m, d2, side, open_to):
                        ok = False
                        if stats is not None:
                            stats["fingers can't open"] = stats.get("fingers can't open", 0) + 1
                        break
                    qs.append(q)
                    tot += err
                    if self_collide:
                        room = min(room, self_gap(m, d2, side))
                if ok and self_collide and room < SELF_STOP:
                    ok = False
                    if stats is not None:
                        stats["too near itself"] = stats.get("too near itself", 0) + 1
                if ok and placing and not way_down_clear(ctrl, d2, side, tcp_poses, qs, ignore):
                    room -= 2 * SELF_ROOM
                if ok and room < SELF_ROOM:
                    if thin is None or (room, -tot) > thin[0]:
                        thin = (room, -tot), BasePlan((bx, by, yaw), qs, tot)
                elif ok and (best is None or tot < best.err):
                    best = BasePlan((bx, by, yaw), qs, tot)
            if best is not None and best.err < 2 * tol:
                return best
            if thin is not None:
                left -= 1
                if left < 0:
                    return best or thin[1]
        if best is not None:
            return best
    return best or (thin and thin[1])


def _solve_base_arm(ctrl, d2, side, pos, R, base, rng, keep_out=None, iters=80):
    """Move base and arm together from `base` and a random arm pose until the TCP is at (pos, R).
    The base stops at the edge of keep_out, and the arm does the rest.
    Returns (base + arm joints, position error, orientation error in rad)."""
    m = ctrl.m
    jb = [m.joint(j).id for j in ("base_x", "base_y", "base_yaw")]
    adr = np.r_[m.jnt_qposadr[jb], ctrl.qadr[side]].astype(int)
    dof = np.r_[m.jnt_dofadr[jb], ctrl.dadr[side]].astype(int)
    lo, hi = m.jnt_range[ctrl.jids[side], 0], m.jnt_range[ctrl.jids[side], 1]
    arm = rng.uniform(lo, hi)
    if ctrl.pitch_arm:  # elbow bent the usual way, hand pitched like the target
        sh, el = rng.uniform(-1.4, 0.8), rng.uniform(0.3, 2.3)
        arm[1:5] = rng.uniform(-1.0, 1.0), sh, el, np.arcsin(np.clip(-R[2, 2], -1, 1)) - sh - el
        arm = np.clip(arm, lo, hi)
    q = np.r_[base, arm]
    w = np.r_[0.5, 0.5, 0.5, np.ones(len(arm))]  # the arm does more of the moving than the base
    site = m.site(f"{side}_tcp").id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for k in range(iters + 1):
        d2.qpos[adr] = q
        mujoco.mj_kinematics(m, d2)
        Rc = d2.site_xmat[site].reshape(3, 3)
        ep = np.asarray(pos) - d2.site_xpos[site]
        er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
        ang = np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1))
        if k == iters or (np.linalg.norm(ep) < 5e-4 and ang < 0.005):
            return q, float(np.linalg.norm(ep)), float(ang)
        mujoco.mj_comPos(m, d2)
        mujoco.mj_jacSite(m, d2, jp, jr, site)
        J = np.vstack([jp[:, dof], 0.3 * jr[:, dof]]) * w
        dq = w * (J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.r_[ep, 0.3 * er]))
        dq = np.clip(dq, -0.2, 0.2)
        if keep_out is not None and keep_out(*(q[:3] + dq[:3])):
            # slide along the obstacle's edge if one direction alone is free, else stand still
            for keep in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)):
                if not any(keep) or not keep_out(*(q[:3] + dq[:3] * keep)):
                    dq[:3] *= keep
                    break
        q = q + dq
        q[3:] = np.clip(q[3:], lo, hi)


@job(back=("stats",), hurry=6.0)
def solve_base(m, d, side, options, ignore=(), keep_out=None, path_blocked=None, tries=400, keep=4, seed=0,
               reach=(0.25, 1.05), touch_ok=None, stats: dict | None = None, self_collide=True, openings=None,
               open_to=None, placing=False):
    """Like plan_base, but solves the base and the arm together instead of trying the base on
    rings around the target, so it also finds the few spots left beside a long dishwasher door.

    `options` is a list of TCP pose lists (ways to do the same thing), tried in turn. The last
    pose is solved first and the others are reached from it along straight lines without
    changing the arm's configuration. keep_out(x, y, yaw) should be cheap; path_blocked is
    a slower check made only on otherwise good poses. `openings`: how far each finger is open (m)
    for each option; by default as they are now. `open_to` and `placing`: as for plan_base. Returns (BasePlan, option index) or None."""
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    ctrl = Controller(m, d2)
    rng = np.random.default_rng(seed)
    touch_ok = FINGERS[side] if touch_ok is None else touch_ok
    other = "l" if side == "r" else "r"
    other_lift = max(float(d.qpos[ctrl.qadr[other][0]]), 1.0)
    stats = {} if stats is None else stats
    found, thin = [], []  # thin: less than SELF_ROOM between the robot's own parts

    def bump(k, hits=()):
        stats[k] = stats.get(k, 0) + 1
        for h in hits:
            stats.setdefault("hits", {})[str(h)] = stats.setdefault("hits", {}).get(str(h), 0) + 1

    def solve(k):
        opt = k % len(options)
        poses = [(np.asarray(p, float), np.asarray(R, float)) for p, R in options[opt]]
        pos, R = poses[-1]
        for _ in range(200):  # a free spot to start from
            a, r = rng.uniform(-np.pi, np.pi), rng.uniform(*reach)
            b = np.array([pos[0] + r * np.cos(a), pos[1] + r * np.sin(a), a + np.pi + rng.uniform(-1.6, 1.6)])
            if keep_out is None or not keep_out(*b):
                break
        else:
            return bump("nowhere to stand")
        d2.qpos[:] = d.qpos
        d2.qpos[ctrl.qadr[other][0]] = other_lift
        if openings is not None:
            open_fingers(m, d2, side, openings[opt])
        q, err, ang = _solve_base_arm(ctrl, d2, side, pos, R, b, rng, keep_out)
        if err > 0.003 or ang > 0.05:
            return bump("no reach")
        base = q[:3]
        if keep_out is not None and keep_out(*base):
            return bump("keep_out")
        if ctrl.pitch_arm and q[6] < 0:
            return bump("elbow the other way")
        qs, prev, room = [None] * len(poses), q[3:], SELF_ROOM
        for i in range(len(poses) - 1, -1, -1):
            path = [prev]
            if i < len(poses) - 1:
                p0, R0 = poses[i + 1]
                n = max(1, int(np.ceil(np.linalg.norm(poses[i][0] - p0) / 0.04)))
                path = []
                for j in range(1, n + 1):
                    d2.qpos[ctrl.qadr[side]] = prev
                    qj, e = ctrl._ik_once(side, p0 + (poses[i][0] - p0) * j / n, False, 80, None, poses[i][1])
                    if e > 0.006 or np.abs(qj[1:] - prev[1:]).max() > 0.7:
                        return bump(f"no straight way to pose {i}")
                    path += [prev + (qj - prev) * k / BETWEEN for k in range(1, BETWEEN + 1)]
                    prev = qj
            for qj in path:
                d2.qpos[ctrl.qadr[side]] = qj
                mujoco.mj_forward(m, d2)
                hits = robot_collisions(m, d2, ignore, touch_ok=touch_ok if i == len(poses) - 1 else (),
                                        self_collide=self_collide)
                if hits:
                    return bump(f"collide_pose{i}", hits)
                if self_collide:
                    room = min(room, self_gap(m, d2, side))
            if i == len(poses) - 1 and open_to is not None and not can_open(m, d2, side, open_to):
                return bump("fingers can't open")
            qs[i] = path[-1]
        if path_blocked is not None and path_blocked(*base):
            return bump("path_blocked")
        if self_collide and room < SELF_STOP:
            return bump("too near itself")
        if placing and not way_down_clear(ctrl, d2, side, poses, qs, ignore):
            room -= 2 * SELF_ROOM
        travel = np.abs(qs[0][1:] - d.qpos[ctrl.qadr[side]][1:]).sum()
        (found if room >= SELF_ROOM else thin).append((travel, BasePlan(tuple(float(v) for v in base), qs, err), opt, room))

    for k in range(tries):
        solve(k)
        if len(found) >= keep or len(found) + len(thin) >= keep + MORE:
            break
    if found:
        return min(found, key=lambda f: f[0])[1:3]
    return max(thin, key=lambda f: f[3])[1:3] if thin else None


def _pitch_aligned_bases(m, d2, ctrl, side, pose, dists=(0.40, 0.35, 0.45, 0.30, 0.50, 0.55, 0.25, 0.60, 0.20, 0.65),
                         yaw_offsets=(0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4)):
    """Base poses for the pitch arm that put its shoulder-yaw axis on the vertical plane
    through the target TCP that holds the gripper's approach axis. Its yaw, three pitch
    joints and roll can then match the full pose exactly; with only five joints, a base
    pose off that plane can't (the old rings only matched it by luck). Returns rings (each one
    group) of ((x, y), yaw), most comfortable reach first, or [] when the approach is near vertical (then yaw and
    roll overlap and any base pose works)."""
    pos, R = pose
    jy, jr = ctrl.jids[side][1], ctrl.jids[side][5]
    anchor = {}  # shoulder-yaw axis xy with the base at (0, 0, yaw)
    _set_base(m, d2, 0.0, 0.0, 0.0)
    mujoco.mj_kinematics(m, d2)
    Rt = tcp_pose(m, d2, side)[1]
    col = int(np.argmax(np.abs(Rt.T @ d2.xaxis[jr])))
    sign = np.sign(Rt[:, col] @ d2.xaxis[jr]) or 1.0
    a = sign * np.asarray(R)[:, col]
    ah = a[:2]
    if np.linalg.norm(ah) < 0.25:
        return []
    ah = ah / np.linalg.norm(ah)
    head = np.arctan2(ah[1], ah[0])
    for off in yaw_offsets:
        _set_base(m, d2, 0.0, 0.0, head + off)
        mujoco.mj_kinematics(m, d2)
        anchor[off] = d2.xanchor[jy][:2].copy()
    rings = []
    for t in dists:
        q = np.asarray(pos)[:2] - t * ah  # shoulder axis behind the target along the approach
        ring = []
        for off in yaw_offsets:
            ring.append((q - anchor[off], head + off))
        rings.append([ring])
    return rings


def _path_clear(path, start, keep_out, step=0.02, ang_step=0.05) -> bool:
    """Whether every sampled base pose along the waypoint legs passes keep_out (False = free)."""
    cur = np.array(start, float)
    for p in path:
        nxt = np.array([p[0], p[1], cur[2] if p[2] is None else p[2]], float)
        nxt[2] = cur[2] + (nxt[2] - cur[2] + np.pi) % (2 * np.pi) - np.pi
        n = int(max(np.linalg.norm(nxt[:2] - cur[:2]) / step, abs(nxt[2] - cur[2]) / ang_step, 1))
        for t in np.linspace(0, 1, n + 1):
            if keep_out(*(cur + t * (nxt - cur))):
                return False
        cur = nxt
    return True


def base_path(start, x, y, yaw, clear_y: float | None = -1.0, keep_out=None):
    """Waypoints (x, y, yaw-or-None) from start=(x0, y0, yaw0) to the goal.

    Without keep_out: back out to clear_y, turn to face along x, drive, turn to yaw, drive in.
    With keep_out(x, y, yaw) -> blocked, a few orderings are tried (turn before or after the
    final approach, or a straight line) and the first whose swept poses stay clear is used.
    """
    x0, y0, yaw0 = start
    if clear_y is None or (abs(x - x0) <= 0.05 and abs(y - y0) <= 0.05):
        cands = [[(x, y, yaw)]]
    else:
        heading = 0.0 if x >= x0 else np.pi
        out = [(x0, clear_y, None), (x0, clear_y, heading), (x, clear_y, heading)]
        cands = [
            out + [(x, clear_y, yaw), (x, y, yaw)],  # turn in the clear lane, then drive in
            out + [(x, y, heading), (x, y, yaw)],  # drive in, then turn at the goal
            [(x0, clear_y, None), (x, clear_y, None), (x, clear_y, yaw), (x, y, yaw)],  # no heading turn
            [(x0, clear_y, None), (x0, clear_y, yaw), (x, clear_y, yaw), (x, y, yaw)],  # turn first
            [(x, y, yaw)],
        ]
        cands = [[p for p in c if not (p[0] == x0 and p[1] == y0 and p[2] is None)] for c in cands]
    if keep_out is None:
        return cands[0]
    for c in cands:
        if _path_clear(c, start, keep_out):
            return c
    return None


def hands_up(ctrl: Controller, far: float, to=None, held=()):
    """Before a drive of `far` metres: if a hand, or what it holds, is low and out beyond the bumper, the base would have to creep
    (hands.py). Lifts straight up first if that is quicker and nothing is in the way. to: the base pose where it goes down again,
    with hands_down(); that takes time too, and needs 1 cm of room all the way down. Where the fingers drive in around something
    there isn't, and they stay low and creep. Returns {side: joint targets} to go back to, or None if nothing was lifted."""
    if not hands.RULE:
        return None
    m, d, H = ctrl.m, ctrl.d, hands.of(ctrl.m)
    held = H.held(d) | {m.body(b).id if isinstance(b, str) else b for b in held}
    base = d.qpos[H.base].copy()
    if H.touching(d, {int(m.body_rootid[b]) for b in held}):  # it has hold of a drawer, or leans on something
        return None
    now, go = {s: np.array([d.ctrl[a] for a in ctrl.aids[s]]) for s in "rl"}, {}
    geom, both = H.geoms(held), H.most(d, held) < hands.lim.HAND_OUT
    at = m.geom_bodyid[geom]
    mine = {s: np.array([m.body(int(b)).name.startswith(f"link_{s}") for b in at]) for s in "rl"}
    for s in "rl":  # what each hand holds goes with it
        root = {int(m.body_rootid[b]) for b in held if both or np.linalg.norm(d.xpos[b] - tcp_pose(m, d, s)[0]) < np.linalg.norm(d.xpos[b] - tcp_pose(m, d, "l" if s == "r" else "r")[0])}
        mine[s] |= np.isin(m.body_rootid[at], list(root))
    c = H.corners(d, held)
    for s in "rl":
        p = c[mine[s]].reshape(-1, 3)
        bad = H.is_out(p, base)
        if bad.any():
            go[s] = hands.lim.LOW + 0.01 - float(p[bad, 2].min())
    if not go:
        return None
    if both:
        go = dict.fromkeys("rl", max(go.values()))
    by = max(go.values())
    secs = max(0.6, by / 0.2)
    if far / H.most(d, held) < (1 if to is None else 2) * secs + far / 0.3 or any(now[s][0] + u > m.jnt_range[ctrl.jids[s][0], 1] for s, u in go.items()):
        return None
    d2, free = mujoco.MjData(m), [m.jnt_qposadr[m.body_jntadr[m.body_rootid[b]]] for b in held]
    ours = np.zeros(m.ngeom, bool)
    ours[geom] = True
    b0, margin = base, m.geom_margin.copy()

    def touched(k, there):
        """What the hands and what they hold are on, 2k cm up, with the base here or there."""
        d2.qpos[:] = d.qpos
        for s, u in go.items():
            d2.qpos[ctrl.qadr[s][0]] += min(u, 0.02 * k)
        for a in free:
            d2.qpos[a + 2] += min(by, 0.02 * k)
        if there is not None:
            turn = there[2] - b0[2]
            c, s, q = np.cos(turn), np.sin(turn), np.zeros(4)
            d2.qpos[H.base] = there
            for a in free:
                x, y = d.qpos[a:a + 2] - b0[:2]
                d2.qpos[a:a + 2] = there[0] + c * x - s * y, there[1] + s * x + c * y
                mujoco.mju_mulQuat(q, np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)]), d.qpos[a + 3:a + 7])
                d2.qpos[a + 3:a + 7] = q
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_collision(m, d2)
        return {(int(a), int(b)) for a, b in d2.contact.geom[:d2.ncon] if ours[a] != ours[b]}

    ks = range(int(np.ceil(by / 0.02)) + 1)
    before = touched(0, None)
    if any(touched(k, None) - before for k in ks):
        return None
    if to is not None:
        own = {(a, b) for a, b in before if m.body_rootid[m.geom_bodyid[a]] == H.root and m.body_rootid[m.geom_bodyid[b]] == H.root}
        wide = margin.copy()
        wide[geom] = 0.01
        see_from(m, wide)
        try:
            if any(p for k in ks for p in touched(k, to) - own if m.body_rootid[m.geom_bodyid[p[0]]] != H.root or m.body_rootid[m.geom_bodyid[p[1]]] != H.root):
                return None
        finally:
            see_from(m, margin)
    n = max(1, int(secs / 0.02))
    for k in range(1, n + 1):
        f = 0.5 - 0.5 * np.cos(np.pi * k / n)
        for s, u in go.items():
            d.ctrl[ctrl.aids[s][0]] = now[s][0] + f * u
        ctrl.run(0.02)
    return {s: now[s] for s in go}


def hands_down(ctrl: Controller, was):
    """Back to where hands_up() started."""
    if was:
        now = {s: float(ctrl.d.ctrl[ctrl.aids[s][0]]) for s in was}
        n = max(1, int(max(0.6, max(now[s] - q[0] for s, q in was.items()) / 0.2) / 0.02))
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * k / n)
            for s, q in was.items():
                ctrl.d.ctrl[ctrl.aids[s][0]] = now[s] + f * (q[0] - now[s])
            ctrl.run(0.02)


def drive_base(ctrl: Controller, x, y, yaw, clear_y: float | None = -1.0, speed=0.4, settle=0.3,
               accel=0.5, yaw_accel=1.5, keep_out=None):
    """Drive the planar base to (x, y, yaw); via (·, clear_y) waypoints when clear_y is set.

    keep_out(x, y, yaw) -> True for blocked base poses picks a waypoint ordering that avoids them
    (see base_path); ctrl.path_blocked is set when none does.
    Commanded velocity is rate limited (accel m/s^2, yaw_accel rad/s^2), as a real diff-drive
    base would be; without it the velocity actuators jerk and shake held items loose.
    """
    m, d = ctrl.m, ctrl.d
    q = lambda j: d.qpos[m.joint(j).qposadr[0]]  # noqa: E731
    start = (q("base_x"), q("base_y"), q("base_yaw"))
    pts = base_path(start, x, y, yaw, clear_y, keep_out)
    ctrl.path_blocked = pts is None  # for this drive only (it used to stay set for later drives)
    if pts is None:  # nothing clear: fall back to the default ordering, and say so
        pts = base_path(start, x, y, yaw, clear_y)
    at, far = start, 0.0
    for p in pts:
        to = (p[0], p[1], at[2] if p[2] is None else p[2])
        far += np.hypot(to[0] - at[0], to[1] - at[1]) + 0.5 * abs((to[2] - at[2] + np.pi) % (2 * np.pi) - np.pi)
        at = to
    was = hands_up(ctrl, far, at)
    aid = {j: m.actuator(j).id for j in ("base_x", "base_y", "base_yaw")}
    dt = m.opt.timestep
    v_prev = np.zeros(3)
    for tx, ty, tyaw in pts:
        tyaw = q("base_yaw") if tyaw is None else tyaw
        # unwrap yaw target to the nearest equivalent angle
        tyaw = q("base_yaw") + (tyaw - q("base_yaw") + np.pi) % (2 * np.pi) - np.pi
        for _ in range(int((15.0 if not hands.RULE else 15.0 + np.hypot(tx - q("base_x"), ty - q("base_y")) / hands.lim.HANDS_OUT) / m.opt.timestep)):
            e = np.array([tx - q("base_x"), ty - q("base_y"), tyaw - q("base_yaw")])
            if np.linalg.norm(e[:2]) < 0.004 and abs(e[2]) < 0.006:
                break
            v = 2.0 * e
            # slow down early enough to stop within the acceleration limit
            dist = np.linalg.norm(e[:2])
            vmax = min(speed, np.sqrt(2 * accel * dist))
            n = np.linalg.norm(v[:2])
            if n > vmax:
                v[:2] *= vmax / n
            v[2] = np.clip(v[2], -min(1.0, np.sqrt(2 * yaw_accel * abs(e[2]))), min(1.0, np.sqrt(2 * yaw_accel * abs(e[2]))))
            v *= hands.share_now(ctrl, v)
            dv = v - v_prev
            lim = np.array([accel, accel, yaw_accel]) * dt
            dv[:2] *= min(1.0, lim[0] / max(np.linalg.norm(dv[:2]), 1e-12))
            dv[2] = np.clip(dv[2], -lim[2], lim[2])
            v = v_prev + dv
            v_prev = v
            for j, vv in zip(("base_x", "base_y", "base_yaw"), v):
                d.ctrl[aid[j]] = vv
            ctrl.run(m.opt.timestep)
    for j in aid.values():
        d.ctrl[j] = 0.0
    ctrl.run(settle)
    hands_down(ctrl, was)
    look_on_arrival(ctrl, x, y, yaw, speed, settle)


def look_on_arrival(ctrl: Controller, x, y, yaw, speed=0.4, settle=0.3):
    """It has only come where its wheels say: look, if it has eyes for that, and make up for what that was off by."""
    b, m, d = ctrl.belief, ctrl.m, ctrl.d
    q = lambda j: d.qpos[m.joint(j).qposadr[0]]  # noqa: E731
    if b and b.eyes and not b.looking:
        b.looking = True
        try:
            if b.eyes(ctrl) and np.hypot(x - q("base_x"), y - q("base_y")) + 0.5 * abs(
                    (yaw - q("base_yaw") + np.pi) % (2 * np.pi) - np.pi) > 0.004:
                drive_base(ctrl, x, y, yaw, clear_y=None, speed=min(speed, 0.1), settle=settle)
        finally:
            b.looking = False


# ------------------------------------------------------------------------- gripper
def set_gripper(ctrl: Controller, side, opening, seconds=0.6):
    ctrl.set(GRIPPER[side], opening)
    ctrl.run(seconds)


def open_slowly(ctrl: Controller, side, opening, seconds=0.8):
    """Open from where the fingers are now, evenly: told to open at once, they snap open and can flick a light dish."""
    now = float(ctrl.d.qpos[ctrl.m.joint(f"joint_{side}7r").qposadr[0]])
    for s in np.linspace(0, 1, 21)[1:]:
        ctrl.set(GRIPPER[side], now + s * (opening - now))
        ctrl.run(seconds / 20)


def close_gripper(ctrl: Controller, side, seconds=1.2):
    """Command the fingers fully closed and let them stall on whatever is between them."""
    ctrl.set(GRIPPER[side], 0.0)
    ctrl.run(seconds)
    return float(ctrl.d.qpos[ctrl.m.joint(f"joint_{side}7r").qposadr[0]])


def tip_past(m, side) -> float:
    """How far the fingertips reach past the TCP (m): 2 cm with any of the larger pads, 1.5 cm with the stock fingers and with our own hand."""
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_hand_box") >= 0:  # robot/cad/belt_hand, whose pads are always on
        return 0.015
    return 0.020 if any(m.geom(k).name.startswith(f"{side}_pad") for k in range(m.ngeom)) else 0.015


def finger_contacts(m, d, side, body) -> tuple[bool, bool]:
    """Whether the left / right finger touches `body` (or any body in its subtree)."""
    target = subtree(m, body)
    fl, fr = (m.body(f).id for f in FINGERS[side])
    touch = [False, False]
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for i, f in enumerate((fl, fr)):
            if (b1 == f and b2 in target) or (b2 == f and b1 in target):
                touch[i] = True
    return touch[0], touch[1]


def holding(m, d, side, body) -> bool:
    return all(finger_contacts(m, d, side, body))


# --------------------------------------------------------------------- carrying
def tcp_pose(m, d, side):
    s = m.site(f"{side}_tcp").id
    return d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()


def grasp_transform(m, d, side, body):
    """Item pose in the TCP frame (pos, R), to keep while carrying."""
    p, R = tcp_pose(m, d, side)
    b = m.body(body).id
    return R.T @ (d.xpos[b] - p), R.T @ d.xmat[b].reshape(3, 3)


def tcp_for_item(rel, item_pos, item_R):
    """TCP pose that puts a held item (grasp transform `rel`) at (item_pos, item_R)."""
    rp, rR = rel
    R = np.asarray(item_R) @ rR.T
    return np.asarray(item_pos) - R @ rp, R


def move_tcp_pose(ctrl: Controller, side, pos, R, seconds=1.5, tol=0.01):
    if getattr(ctrl, "pitch_arm", False):
        # The pitch-arm variant's joint-space moves can swing the hand well off the
        # straight line between two nearby poses, so go there in short Cartesian steps.
        # (The stock AhaRobot keeps the single joint-space move its results came from.)
        p0 = tcp_pose(ctrl.m, ctrl.d, side)[0]
        n = int(np.clip(np.linalg.norm(np.asarray(pos) - p0) / 0.03, 1, 12))
        err = 0.0
        for k in range(1, n + 1):
            pk = p0 + (np.asarray(pos) - p0) * k / n
            q, err = ctrl._ik_once(side, pk, False, 150, None, np.asarray(R, float))  # stay on this branch
            if err > 0.01:
                q, err = ctrl.ik_pose(side, pk, R)
            ctrl.move_joints(side, q, seconds / n, transit=False)
        return err
    q, err = ctrl.ik_pose(side, pos, R)
    ctrl.move_joints(side, q, seconds)
    return err


def carry_to(ctrl: Controller, side, rel, item_pos, item_R, seconds=1.5):
    return move_tcp_pose(ctrl, side, *tcp_for_item(rel, item_pos, item_R), seconds=seconds)
