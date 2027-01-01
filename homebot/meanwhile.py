"""Arm moves played while the base drives, for AhaRobotSim.drive_to(arms=...).

The arms follow how far the base has got along its route, not the clock: a base that is slowed down (by the cat, by a
slippery floor) slows the arms with it, and the robot never has a shape in a place that wasn't checked. Arms that
can't keep up hold the base back. Before it sets off, the whole robot and what it holds are checked at every 5 cm or so
of the way with the arms as they will be there, for starting the arms at once, 0.4 s later, and so on. If no start
is clear, the arms stay as they are on the way and move after it, as they did before.

HOMEBOT_TOGETHER=0 turns it off: one thing after the other.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np

import grasping as g
import hands

ON = os.environ.get("HOMEBOT_TOGETHER", "1") != "0"
LAG = 0.3  # s the arms may be behind the base before it waits for them
TICK = 0.01  # s between the poses of the worked-out drive
SIDE = {"left": "l", "right": "r"}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def toward(dist, top, accel, gain=5.0):
    """Speed for a distance still to go: as fast as braking at 80% of `accel` allows, and
    gain * dist over the last centimetres, without a step between the two."""
    a = 0.8 * accel
    return min(top, np.sqrt(2 * a * dist + (a / gain) ** 2) - a / gain)


def worked_out(start, path, near, speed=0.4, accel=0.5, turn=1.0, turn_accel=1.5):
    """(poses, times): the drive along `path` as _drive_leg's law will do it. near: how close
    (m, rad) counts as there at a waypoint on the way."""
    b, v, P = np.array(start, float), np.zeros(3), [np.array(start, float)]
    for i, goal in enumerate(path):
        tol = near if i < len(path) - 1 else (0.004, 0.006)
        for _ in range(int(40 / TICK)):
            e = np.array([goal[0] - b[0], goal[1] - b[1], wrap(goal[2] - b[2])])
            d = float(np.hypot(e[0], e[1]))
            if d < tol[0] and abs(e[2]) < tol[1]:
                break
            want = np.zeros(3)
            if d > 1e-9:
                want[:2] = e[:2] / d * toward(d, speed, accel)
            want[2] = np.sign(e[2]) * toward(abs(e[2]), turn, turn_accel)
            dv = want - v
            dv[:2] *= min(1.0, accel * TICK / max(float(np.hypot(*dv[:2])), 1e-12))
            dv[2] = np.clip(dv[2], -turn_accel * TICK, turn_accel * TICK)
            v = v + dv
            b = b + v * TICK
            P.append(b.copy())
    return np.array(P), np.arange(len(P)) * TICK


class Along:
    """One planned overlap. moves: [(hand, [(q, seconds), ...], held bodies)], one after the other."""

    def __init__(self, robot, path, moves, carried, near):
        r = self.r = robot
        self.moves = moves
        self.now = {h: np.array([r.d.ctrl[a] for a in r.ctrl.aids[SIDE[h]]]) for h in r.hands}
        self.parts, t = [], 0.0  # (begins, ends, hand, from, to)
        at = dict(self.now)
        for hand, steps, _ in moves:
            for q, secs in steps:
                self.parts.append((t, t + secs, hand, at[hand], np.asarray(q, float)))
                at[hand], t = np.asarray(q, float), t + secs
        self.long = t
        pace = getattr(r, "pace", 1.0)
        self.P, self.T = worked_out(r.base_pose(), path, near, 0.4 * pace, 0.5 * pace, 1.0, 1.5 * pace)
        self.carried, self.held = tuple(carried), {h: tuple(b for b in held if b) for h, _, held in moves}
        self.start = self._first_clear()
        self.k, self.t, self.rate, self.held_s, self.ticks = 0, 0.0, 1.0, 0.0, 0
        self.own_time = self.start == 0.0 and self.low_now and self._any_time()
        self.top = self._fastest() if r.guard is not None else 0.0

    def arms(self, t):
        """{hand: joint targets} t seconds into the arm moves."""
        out = {}
        for a, b, hand, q0, q1 in self.parts:
            if t < a and hand in out:
                continue
            x = float(np.clip((t - a) / max(b - a, 1e-9), 0.0, 1.0))
            out[hand] = q0 + (0.5 - 0.5 * np.cos(np.pi * x)) * (q1 - q0)
        return out

    # ---------------------------------------------------------------- check
    def _first_clear(self):
        """Seconds after setting off at which the arms may start; None if at no time before it arrives."""
        seen, start = {}, self._near(self.P[0], {})
        self.low_now = self._low(self.P[0])
        every = max(1, int(0.08 / TICK))
        ks = [*range(0, len(self.P), every), len(self.P) - 1]
        for s in np.arange(0.0, max(self.T[-1] - 0.3, 0.05), 0.4):
            if self._clear(s, ks, start, seen):
                return float(s)
        return None

    def _clear(self, s, ks, start, seen):
        for k in reversed(ks):
            for late in (0.0, LAG):
                t = round(min(max(self.T[k] - s - late, 0.0), self.long) / 0.04) * 0.04
                if (k, t) not in seen:
                    near = self._near(self.P[k], self.arms(t))
                    seen[k, t] = all(d >= start.get(p, 1.0) - 0.005 for p, d in near.items())
                    if seen[k, t] and not self.low_now and k < len(self.P) - 1 and self._low(self.P[k]):  # it would have to creep: rather wait
                        seen[k, t], near = False, {}
                    if not seen[k, t]:
                        self.blocked = ["hand low and out"] if not near else [self.r.m.geom(i).name or self.r.m.body(self.r.m.geom_bodyid[i]).name for p in near for i in p][:2]
                if not seen[k, t]:
                    return False
        return True

    def _low(self, base):
        """Whether a hand or what it holds is low and out beyond the bumper, as _near left them."""
        if not hands.RULE:
            return False
        H = hands.of(self.r.m)
        p = H.corners(self.r._dc, [self.r.m.body(n).id for n in self.carried]).reshape(-1, 3)
        return bool(H.is_out(p, base).any())

    def _any_time(self):
        """Whether the arms may be at any point of their way at any point of the base's. With hands that start low and out the base
        creeps until they are up or in, and they needn't wait for it."""
        start = self._near(self.P[0], {})
        ks = np.unique(np.linspace(0, len(self.P) - 1, 14).astype(int))
        return all(d >= start.get(p, 1.0) - 0.005 for k in ks for t in np.linspace(0.0, self.long, 14) if t >= self.T[k] - 0.3 for p, d in self._near(self.P[k], self.arms(t)).items())

    def _near(self, base, arms):
        """{(geom, geom): distance} under the robot's clearance, between it or what it carries and everything else."""
        r, m, d = self.r, self.r.m, self.r.d
        mc, dc = r._checker()
        mask, adrs = r._moving(self.carried)
        dc.qpos[:] = d.qpos
        for h, q in arms.items():
            dc.qpos[r.ctrl.qadr[SIDE[h]]] = q
        g._set_base(mc, dc, *base)
        mujoco.mj_kinematics(mc, dc)
        if adrs:
            b0 = r.base_pose()
            Rb = g.rot_about([0, 0, 1], base[2] - b0[2])
            own = {a: h for h, names in self.held.items() for a in r._moving(names)[1]} if arms else {}
            quat, out = np.zeros(4), np.zeros(4)
            for a in adrs:
                if a in own:
                    site = m.site(f"{SIDE[own[a]]}_tcp").id
                    p0, R0 = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
                    p1, R = dc.site_xpos[site], dc.site_xmat[site].reshape(3, 3) @ R0.T
                else:
                    p0, p1, R = np.array([b0[0], b0[1], 0.0]), np.array([base[0], base[1], 0.0]), Rb
                mujoco.mju_mat2Quat(quat, R.reshape(9))
                dc.qpos[a:a + 3] = p1 + R @ (d.qpos[a:a + 3] - p0)
                mujoco.mju_mulQuat(out, quat, d.qpos[a + 3:a + 7])
                dc.qpos[a + 3:a + 7] = out
            mujoco.mj_kinematics(mc, dc)
        mujoco.mj_collision(mc, dc)
        out = {}
        for i in range(dc.ncon):
            a, b = int(dc.contact.geom1[i]), int(dc.contact.geom2[i])
            dist = float(dc.contact.dist[i])
            if mask[a] != mask[b] and dist < r._reach and not r._is_plane[b if mask[a] else a]:
                out[a, b] = min(out.get((a, b), 1.0), dist)
        return out

    # ---------------------------------------------------------------- play
    def _fastest(self):
        """m/s of the fastest hand, from the arm moves alone."""
        r, top, last = self.r, 0.0, {}
        d2 = mujoco.MjData(r.m)
        d2.qpos[:] = r.d.qpos
        for t in np.arange(0.0, self.long + 0.1, 0.1):
            for h, q in self.arms(t).items():
                d2.qpos[r.ctrl.qadr[SIDE[h]]] = q
            mujoco.mj_kinematics(r.m, d2)
            for h in self.held:
                p = g.tcp_pose(r.m, d2, SIDE[h])[0].copy()
                top = max(top, float(np.linalg.norm(p - last[h])) / 0.1) if h in last else top
                last[h] = p
        return top

    def _advance(self, want, dt):
        if self.r.guard is not None and self.ticks % 25 == 0:
            self.rate = min(1.0, self.r.guard.arm_speed() / max(self.top, 1e-3)) if self.t < self.long else 1.0
        self.ticks += 1
        self.t = min(self.long, self.t + min(max(want - self.t, 0.0), dt * self.rate))
        for h, q in self.arms(self.t).items():
            for a, v in zip(self.r.ctrl.aids[SIDE[h]], q):
                self.r.d.ctrl[a] = v

    def tick(self, base, dt) -> float:
        """Called at every step of the drive: moves the arms on. Returns how much of its speed the base may use."""
        far = lambda k: np.hypot(*(self.P[k, :2] - base[:2])) + 0.5 * abs(wrap(self.P[k, 2] - base[2]))  # noqa: E731
        while self.k + 1 < len(self.P) and far(self.k + 1) <= far(self.k) + 1e-5:
            self.k += 1
        want = self.T[self.k] - self.start
        if self.own_time:
            want = max(want, self.t + dt)
        self._advance(want, dt)
        behind = min(want, self.long) - self.t
        return float(np.clip((LAG - behind) / (0.5 * LAG), 0.0, 1.0))

    def finish(self, patience=8.0):
        """The base is there: play what is left of the arm moves."""
        dt, held = self.r.m.opt.timestep, 0.0
        while self.t < self.long - 1e-9:
            self._advance(self.t + dt, dt)
            held = held + dt if self.rate < 0.02 else 0.0
            if held > patience:
                return
            self.r.ctrl.step(False)
        self.r.ctrl.step(True)
