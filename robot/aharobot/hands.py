"""Where the hands may be while the base drives (docs/safety.md, "Pushing sideways with an arm").

Each hand and forearm, and everything a hand holds, stays behind the bumper or above 75 cm (limits.LOW) while the base moves or
turns. The bumper feels what it touches and the wheels stop; an arm out in front of it pushes a cat with up to 182 N
(41 lbf), or 35 N (7.9 lbf) with its servos watched. What can't be high or behind creeps: nothing low and out moves over the
floor faster than limits.HAND_OUT (0.1 m/s), counting driving, turning and the arm's own movement together.

    H = of(m)                    # one per model
    pts = H.out(d, held)         # (n, 2) of what is low and out, from the middle of the turning point; empty: drive as you like
    share(pts, vx, vy, turn)     # how much of that speed the base may use
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

import variants

sys.path.append(str(Path(__file__).resolve().parents[2]))
from homebot import limits as lim  # noqa: E402

BEYOND = 0.03  # m past the edge of the base that still counts as behind the bumper
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
JOINTS = ("base_x", "base_y", "base_yaw")


class Hands:
    def __init__(self, m):
        self.m = m
        solid = (m.geom_contype | m.geom_conaffinity) > 0
        name = lambda i: m.body(int(m.geom_bodyid[i])).name  # noqa: E731
        self.arm = np.array([i for i in range(m.ngeom) if solid[i] and name(i).startswith(("link_r", "link_l")) and name(i)[6:7] in "34567"], int)
        self.fingers = {s: [m.body(f"link_{s}7l").id, m.body(f"link_{s}7r").id] for s in "rl"}
        self.base = [m.joint(j).qposadr[0] for j in JOINTS]
        self.solid, self._geoms = solid, {}

    def held(self, d) -> frozenset:
        """Roots of the loose bodies that the robot holds: both fingers of a hand are on it, or both hands are, or they lie on such a thing."""
        m, n = self.m, d.ncon
        if not n:
            return frozenset()
        b = m.geom_bodyid[d.contact.geom[:n]]
        on = {f: set() for s in "rl" for f in self.fingers[s]}
        for x, y in ((0, 1), (1, 0)):
            for f in on:
                on[f].update(m.body_rootid[b[b[:, x] == f, y]].tolist())
        r, l = ((on[f[0]], on[f[1]]) for f in (self.fingers["r"], self.fingers["l"]))
        got = (r[0] & r[1]) | (l[0] & l[1]) | ((r[0] | r[1]) & (l[0] | l[1]))
        return frozenset(x for x in got if self._loose(x))

    def _loose(self, body):
        j = self.m.body_jntadr[body]
        return body != 0 and j >= 0 and self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE

    def geoms(self, held=()):
        key = frozenset(held)
        if key not in self._geoms:
            roots = {int(self.m.body_rootid[b]) for b in key}
            self._geoms[key] = np.r_[self.arm, np.flatnonzero(self.solid & np.isin(self.m.geom_bodyid, [b for b in range(self.m.nbody) if int(self.m.body_rootid[b]) in roots]))].astype(int)
        return self._geoms[key]

    def corners(self, d, held=()):
        """World places of the corners of the boxes round the hands, forearms and what is held; d with up to date kinematics."""
        i = self.geoms(held)
        box = self.m.geom_aabb[i]
        local = box[:, None, :3] + CORNERS[None] * box[:, None, 3:]
        return d.geom_xpos[i][:, None] + np.einsum("nij,nkj->nki", d.geom_xmat[i].reshape(-1, 3, 3), local)

    def out(self, d, held=()):
        """(n, 2): level places, from the base's turning point, of corners that are low and out beyond the bumper."""
        p = self.corners(d, held).reshape(-1, 3)
        base = d.qpos[self.base]
        return p[self.is_out(p, base), :2] - base[:2]

    def is_out(self, p, base):
        """Which of the places p (n, 3) are low and out beyond the bumper of a base at `base`."""
        r, yaw = p[:, :2] - base[:2], base[2]
        c, s = np.cos(yaw), np.sin(yaw)
        fwd, left = c * r[:, 0] + s * r[:, 1], -s * r[:, 0] + c * r[:, 1]
        (x0, x1), (y0, y1) = variants.base_extent()
        return (p[:, 2] < lim.LOW) & ((fwd > x1 + BEYOND) | (fwd < x0 - BEYOND) | (left > y1 + BEYOND) | (left < y0 - BEYOND))


def over_floor(pts, vx, vy, turn) -> float:
    """m/s of the fastest of `pts` with the base moving so."""
    return float(np.hypot(vx - turn * pts[:, 1], vy + turn * pts[:, 0]).max()) if len(pts) else 0.0


def share(pts, vx, vy, turn, most=lim.HAND_OUT) -> float:
    return min(1.0, most / max(over_floor(pts, vx, vy, turn), 1e-9))


_OF: dict = {}


def of(m) -> Hands:
    if id(m) not in _OF or _OF[id(m)].m is not m:
        _OF[id(m)] = Hands(m)
    return _OF[id(m)]
