"""Where the hands may be while the base drives (docs/safety.md, "Pushing sideways with an arm").

Each hand and forearm, and everything a hand holds, stays behind the bumper or above 75 cm (limits.LOW) while the base moves or
turns. The bumper feels what it touches and the wheels stop; an arm out in front of it pushes a cat with up to 182 N
(41 lbf). What can't be high or behind creeps: nothing low and out moves over the floor faster than limits.HAND_OUT
(0.05 m/s: 15 to 20 N, 3.4 to 4.5 lbf, with the servos watched), or limits.HANDS_OUT (0.03 m/s) if both hands hold it,
counting driving, turning and the arm's own movement together (sim/safety/carry_push.py).

    H = of(m)                    # one per model
    pts = H.out(d, held)         # (n, 2) of what is low and out, from the base's turning point; empty: drive as you like
    share(pts, vx, vy, turn)     # how much of that speed the base may use
    share_now(ctrl, v)           # the same for the robot as it is now and the base speed v = (vx, vy, turn), for code that steers by itself

The servos feel a push late if its line passes both the shoulder's and the elbow's axis nearer than SIDEWAYS (blind()), so with
the arm nearly straight along the way the base goes. Planners avoid that where they have a choice.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

import variants

sys.path.append(str(Path(__file__).resolve().parents[2]))
from homebot import limits as lim  # noqa: E402

RULE = os.environ.get("HOMEBOT_LOW_HANDS", "") != "1"  # HOMEBOT_LOW_HANDS=1: drive at full speed with low hands, to compare
SIDEWAYS = 0.10  # m (sim/safety/side_feel.py)
BEYOND = 0.03  # m past the edge of the base that still counts as behind the bumper
HANGS_UPRIGHT = np.cos(np.radians(15))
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
        self.hangs = set()  # body ids of things that dangles() is for: skills that carry one add it
        self.solid, self._geoms = solid, {}
        self.root = int(m.body_rootid[m.body("link_r7l").id])
        self.axes = [[m.joint(f"joint_{s}{k}").id for k in (2, 3)] for s in "rl"]  # shoulder and elbow
        self.tcp = [m.site(f"{s}_tcp").id for s in "rl"]

    def servos(self, d):
        """(hands (2, 2), axes of shoulder and elbow (2, 2, 2)): level places in the world, right arm first."""
        return d.site_xpos[self.tcp][:, :2].copy(), d.xanchor[self.axes][:, :, :2].copy()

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

    def touching(self, d, held) -> bool:
        """Whether an arm, or its fingers, touch anything but the robot and what it holds: a handle, a rack, a pedal."""
        m, c = self.m, d.contact
        for (x, y), dist in zip(c.geom[:d.ncon], c.dist[:d.ncon]):
            if dist < 0:
                a, b = (int(m.geom_bodyid[i]) for i in (x, y))
                for p, q in ((a, b), (b, a)):
                    if m.body_rootid[p] == self.root and m.body(p).name.startswith("link_") and m.body_rootid[q] != self.root and m.body_rootid[q] not in held:
                        return True
        return False

    def most(self, d, held) -> float:
        """m/s for what is low and out: less if both hands hold one thing."""
        if not held:
            return lim.HAND_OUT
        b = self.m.geom_bodyid[d.contact.geom[:d.ncon]]
        roots = {int(self.m.body_rootid[x]) for x in held}
        by = {s: {int(self.m.body_rootid[y]) for x, y in np.r_[b, b[:, ::-1]].tolist() if x in self.fingers[s]} for s in "rl"}
        return lim.HANDS_OUT if by["r"] & by["l"] & roots else lim.HAND_OUT

    def _loose(self, body):
        j = self.m.body_jntadr[body]
        return body != 0 and j >= 0 and self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE

    def geoms(self, held=()):
        key = frozenset(held)
        if key not in self._geoms:
            roots = {int(self.m.body_rootid[b]) for b in key}
            self._geoms[key] = np.r_[self.arm, np.flatnonzero(self.solid & np.isin(self.m.geom_bodyid, [b for b in range(self.m.nbody) if int(self.m.body_rootid[b]) in roots]))].astype(int)
        return self._geoms[key]

    def dangles(self, d, body) -> bool:
        """A light long thing that hangs upright from the fingers, such as a mop. It gives way when it's pushed, by turning in the fingers, so it
        needs no creeping: under 17 N up to 0.35 m/s (sim/safety/mop_push.py), until it touches the skirt, whose switches then stop the base."""
        root = int(self.m.body_rootid[body])
        return root in self.hangs and float(d.xmat[root][8]) > HANGS_UPRIGHT

    def corners(self, d, held=()):
        """World places of the corners of the boxes round the hands, forearms and what is held; d with up to date kinematics."""
        i = self.geoms([b for b in held if not self.dangles(d, b)])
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


def share(pts, vx, vy, turn, most=None) -> float:
    if not len(pts):
        return 1.0
    most = lim.HAND_OUT if most is None else most
    return min(1.0, most / max(over_floor(pts, vx, vy, turn), 1e-9))


def blind(pts, servos, vx, vy, turn) -> bool:
    """Whether a push on what goes ahead of the base would hardly show in the servos. pts and servos: places in one frame."""
    v = np.array([vx, vy])
    fast = float(np.hypot(*v))
    if not len(pts) or fast < 0.005 or abs(turn) * 0.5 > fast:  # turning shows in every pose
        return False
    u, (tcp, axes) = v / fast, servos
    along = pts @ u
    lead = pts[along > along.max() - 0.03].mean(0)
    near = axes[int(np.argmin(np.hypot(*(tcp - lead).T)))]
    return bool(np.abs((lead - near)[:, 0] * u[1] - (lead - near)[:, 1] * u[0]).max() < SIDEWAYS)


def share_now(ctrl, v, held=()) -> float:
    """Share of the base speed v that it may use with the arms where they are. held: bodies known to be held, besides those
    that the fingers touch. Worked out 50 times a second."""
    d = ctrl.d
    H = of(ctrl.m)
    last = getattr(ctrl, "_low_out", None)
    if last is None or not 0.0 <= d.time - last[0] < 0.02:
        held = H.held(d) | frozenset(held)
        pts = H.out(d, held) if RULE else np.zeros((0, 2))
        last = ctrl._low_out = (float(d.time), pts, H.most(d, held) if len(pts) else 0.0)
    return share(last[1], *v, last[2])


_OF: dict = {}


def of(m) -> Hands:
    if id(m) not in _OF or _OF[id(m)].m is not m:
        _OF[id(m)] = Hands(m)
    return _OF[id(m)]
