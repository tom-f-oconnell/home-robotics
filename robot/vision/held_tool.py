"""Where a long tool in the hand really is, from the head camera, while it slides and twists in the fingers.

The hand knows where it is, and that the handle runs through it. What it can't feel is how far up the handle
it holds, which way the handle leans and how it has turned about itself. Each look starts from where the tool
should be now (it has followed the hand since the last look), draws the edges that should show from there
(Landmarks.expect, so what an arm hides is left out), and shifts and turns the tool until they fall on edges
in the picture.

    eye = HeldTool(m, WETJET)                       # m: the robot's model (a Belief's copy, if one is in use)
    got = eye.find(frame, d, (p, R), hand=(hp, hR))  # where it should be now, and the hand that holds it
    got.sure, got.pos, got.R

Nothing here reads where the simulator has the tool: the picture comes from the camera, all else from the
robot's joints and the tool's known shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .camera import Camera
from .landmarks import Landmarks
from .leaning import _rot, _View

REACH = (-0.055, 0.004)  # m: how far along the hand's approach the handle can lie between the fingers, from the palm to the tips
PULL = 0.05  # how much it holds to what it expected, against what the picture shows
GRIP = (0.09, 0.13, 0.17, 0.21)  # m above the hand, where the grip of the tool shows, in the same colour as its head


class NarrowCamera(Camera):
    """A Camera whose picture has the fine grain of real surfaces only round the points that `watch()` gives (n, 3, in the
    robot's belief), which takes a third of the time. Look nowhere else in it."""

    watch, box, room = None, None, 130  # px

    def see(self, d):
        if self.watch is not None and self.box is None:
            m, (h, w) = self.m, self.size
            c = m.camera(self.name).id
            q = (np.asarray(self.watch()) - d.cam_xpos[c]) @ d.cam_xmat[c].reshape(3, 3)
            q = q[q[:, 2] < -0.05]
            if len(q):
                f = (h / 2) / np.tan(np.radians(m.cam_fovy[c]) / 2)
                u, v = f * q[:, 0] / -q[:, 2] + w / 2, -f * q[:, 1] / -q[:, 2] + h / 2
                self.box = [int(np.clip(k, 0, n)) for k, n in ((v.min() - self.room, h), (v.max() + self.room, h), (u.min() - self.room, w), (u.max() + self.room, w))]
                try:
                    return super().see(d)
                finally:
                    self.box = None
        return super().see(d)

    def _photo(self, d, rgb, depth, f, gain, which="left"):
        if self.box:
            a, b, c, e = self.box
            near = np.full_like(depth, 99.0)  # from 4 m on there is no grain
            near[a:b, c:e] = depth[a:b, c:e]
            depth = near
        return super()._photo(d, rgb, depth, f, gain, which)


@dataclass(frozen=True)
class Tool:
    body: str  # with a free joint; its z axis runs along the handle
    head: str  # the part that lies on the floor, on two hinges
    hinges: tuple  # about y, then about x
    lean: float  # the head is level when the first hinge is at 0 and the handle leans this much (rad)
    joint_h: float  # height of the hinge over the floor with the head flat


WETJET = Tool("wetjet", "wetjet_head", ("wetjet_pitch", "wetjet_roll"), np.radians(10), 0.045)


@dataclass
class Found:
    pos: np.ndarray
    R: np.ndarray
    sure: bool
    share: float  # of the expected edges that show within 3 px
    edges: int
    moved_mm: float  # from where it was expected, at the head
    turned_deg: float


@dataclass
class HeldTool:
    m: mujoco.MjModel
    tool: Tool = WETJET
    size: tuple = (540, 960)
    log: list = field(default_factory=list)

    def __post_init__(self):
        m, t = self.m, self.tool
        root = m.body(t.body).id
        geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and m.geom_rgba[g, 3] > 0]
        self.marks = Landmarks(m, geoms=geoms, size=self.size)
        self.head = np.array([m.body(t.head).id == m.geom_bodyid[g] for g in range(m.ngeom)] + [False])
        self.d = mujoco.MjData(m)
        self.adr = m.jnt_qposadr[m.body_jntadr[root]]
        self.hinge = [m.joint(h).qposadr[0] for h in t.hinges]

    def close(self):
        self.marks.close()

    def level(self, R):
        """The hinges' angles and the head's rotation with the head level, as it lies on the floor or hangs."""
        u = R.T @ [0, 0, 1.0]
        f, a = -np.arcsin(np.clip(u[1], -1, 1)), np.arctan2(u[0], u[2])
        cf, sf, ca, sa = np.cos(f), np.sin(f), np.cos(a), np.sin(a)
        return (a + self.tool.lean, f), R @ np.array([[ca, sa * sf, sa * cf], [0, cf, -sf], [-sa, ca * sf, ca * cf]])

    def _expect(self, d, p, R):
        """Edges that should show: points and directions in the tool's own axes, and which lie on the head."""
        d2, q = self.d, np.zeros(4)
        d2.qpos[:] = d.qpos
        mujoco.mju_mat2Quat(q, R.ravel())
        d2.qpos[self.adr:self.adr + 3], d2.qpos[self.adr + 3:self.adr + 7] = p, q
        d2.qpos[self.hinge], Rh = self.level(R)
        mujoco.mj_kinematics(self.m, d2)
        mujoco.mj_camlight(self.m, d2)
        out = []
        for head, most in ((True, 400), (False, 400)):
            use = self.marks.use & (self.head if head else ~self.head)
            P, D = self.marks.expect(d2, most=most, use=use)
            F = Rh if head else R
            out.append(((P - p) @ F, D @ F))
        return out

    # ------------------------------------------------------------------ by colour
    def _colour(self, frame):
        """Which pixels have the colour of the head, in any light."""
        m = self.m
        g = [g for g in range(m.ngeom) if self.head[g] and self.marks.use[g]]
        g = max(g, key=lambda g: np.prod(m.geom_size[g][:2]) * np.ptp(m.geom_rgba[g][:3]))  # the large coloured part
        want = m.geom_rgba[g][:3] / m.geom_rgba[g][:3].sum()
        self.plate = m.geom_pos[g].copy(), m.geom_size[g].copy()
        x = frame.rgb.astype(np.float32)
        t = x.sum(-1)
        return (t > 45) & (np.abs(x / np.maximum(t, 1)[..., None] - want).sum(-1) < 0.16)

    def score(self, frame, mask, p, R):
        """How much more of the head's colour there is where the head would be than round it, -1 to 1. p (n, 3), R (n, 3, 3)."""
        c, h = self.plate
        a, b = np.meshgrid(np.linspace(-0.85, 0.85, 5), np.linspace(-0.9, 0.9, 9), indexing="ij")
        on = np.c_[a.ravel() * h[0], b.ravel() * h[1], 0 * a.ravel() + h[2]] + c
        k = np.linspace(-1, 1, 7)
        r = (h[0] + 0.03, h[1] + 0.03)
        by = np.r_[np.c_[k * r[0], 0 * k + r[1]], np.c_[k * r[0], 0 * k - r[1]], np.c_[0 * k + r[0], k * r[1]], np.c_[0 * k - r[0], k * r[1]]]
        by = np.c_[by, 0 * by[:, 0]] + c
        H, W = mask.shape
        out = []
        for q, Q in zip(p, R):
            uv = np.round(frame.project(np.r_[on, by] @ self.level(Q)[1].T + q)).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
            v = np.zeros(len(uv))
            v[ok] = mask[uv[ok, 1], uv[ok, 0]]
            out.append(v[:len(on)].mean() - v[len(on):].mean())
        return np.array(out)

    @staticmethod
    def twist(R, hand):
        """How far the handle has turned about itself in the fingers (rad). 0 is the way it is picked up: the front of the tool
        where the hand points."""
        f = hand[1][:, 2] @ R
        return float(-np.arctan2(f[1], f[0]))

    def _odd(self, Rs, hand):
        """What a handle turned far in the fingers costs in the score: nothing up to 50 degrees, and too much from 90."""
        a = np.abs([self.twist(R, hand) for R in Rs])
        return np.clip((a - np.radians(50)) / np.radians(40), 0, None) ** 2

    def agree(self, frame, mask, p, R, hand):
        """The score, less if the handle is turned oddly in the hand or if the grip, above the hand and of the head's colour,
        doesn't show where it would be: it is what else can pass for the head."""
        p, R = np.asarray(p), np.asarray(R)
        z = R[:, :, 2]
        at = p + ((hand[0] - p) * z).sum(1)[:, None] * z
        uv = np.round(frame.project((at[:, None] + np.array(GRIP)[None, :, None] * z[:, None]).reshape(-1, 3))).astype(int)
        H, W = mask.shape
        ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
        v = np.zeros(len(uv))
        v[ok] = mask[uv[ok, 1], uv[ok, 0]]
        grip = v.reshape(len(p), -1).mean(1)
        return self.score(frame, mask, p, R) - self._odd(R, hand) - 0.4 * (1 - grip)

    def _round_the_hand(self, frame, mask, p0, R0, hand, floor=True):
        """Its head lies on the floor and its handle runs from there through the hand, so it lies on a circle: the place on it,
        and the turn of the head, that the colours fit best. Off the floor it hangs from the hand, at any lean up to 25 degrees.
        Returns (p, R), score."""
        L = float((hand[0] - p0) @ R0[:, 2])
        o = p0 + L * R0[:, 2]  # the handle's own point there: it can lie against the palm, 2 cm from the hand's middle
        up = o[2] - self.tool.joint_h
        rad = np.sqrt(max(L * L - up * up, 0.0))
        d = (p0 - o)[:2]
        at = np.arctan2(d[1], d[0]) if np.hypot(*d) > 0.02 else 0.0

        def poses(rads, angs, rolls):
            P, Q = [], []
            for r in rads:
                for a in angs:
                    p = np.array([o[0] + r * np.cos(a), o[1] + r * np.sin(a), self.tool.joint_h if floor else o[2] - np.sqrt(L * L - r * r)])
                    z = (o - p) / np.linalg.norm(o - p)
                    v = np.cross(R0[:, 2], z)
                    s = np.linalg.norm(v)
                    T = _rot(v / max(s, 1e-9) * np.arctan2(s, R0[:, 2] @ z)) @ R0
                    for w in rolls:
                        P.append(p), Q.append(T @ _rot(np.array([0, 0, w])))
            return np.array(P), np.array(Q)

        # a small lean leaves the radius open: 1 cm of height is then many cm of radius
        rads = sorted({round(float(np.sqrt(max((L + e) ** 2 - up * up, 0.0))), 3) for e in (-0.02, -0.01, 0.0, 0.01, 0.02)})
        if not floor:
            rads = [L * np.sin(np.radians(a)) for a in range(0, 26, 3)]
        for wide in (48, 174) if floor else (174,):  # further round only if it is not near where it was: on the other side the grip can pass for the head
            P, Q = poses(rads, at + np.radians(np.arange(-wide, wide + 1, 6)), np.radians(np.arange(-60, 61, 15)))
            s = self.agree(frame, mask, P, Q, hand)
            k = int(s.argmax())
            if s[k] > 0.35:
                break
        return (P[k], Q[k]), float(s[k])

    # ------------------------------------------------------------------ looking
    def find(self, frame, d, guess, hand=None, floor=False, rest=None, sd=None, rounds=2) -> Found:
        """Where the tool is, from one picture. d: the robot's data (joints, and the camera with them). guess: (pos, R) where it
        should be; hand: pose of the hand that holds it, None if none does; floor: its head lies flat on the floor; rest: a point the
        handle leans at, in its holder (to about 1 cm).
        sd: how far off the guess may be, 1 sigma: across the handle, along it (m), leaning, turned about itself (rad)."""
        from scipy.optimize import least_squares

        p0, R0 = np.array(guess[0], float), np.array(guess[1], float)
        seen = None
        if hand is not None:
            mask = self._colour(frame)
            a = self.twist(R0, hand)
            if abs(a) > np.pi / 2:  # the head looks the same from both sides: it is the other way round
                R0 = R0 @ _rot(np.array([0, 0, np.pi]))
            new, seen = self._round_the_hand(frame, mask, p0, R0, hand, floor)
            if seen > 0.3 and seen > self.agree(frame, mask, [p0], [R0], hand)[0] + 0.1:
                p0, R0 = new
        o = p0 if hand is None else hand[0]  # it turns about where it is held
        sd = sd or ((0.012, 0.012, np.radians(5), np.radians(10)) if hand is not None else (0.03, 0.003, np.radians(0.7), np.radians(5)))
        each = np.array([sd[0], sd[0], sd[1], sd[2], sd[2], sd[3]])

        def put(q):
            T = _rot(R0 @ [q[3], q[4], 0.0]) @ R0 @ _rot(np.array([0, 0, q[5]]))
            return o + R0 @ q[:3] + T @ (R0.T @ (p0 - o)), T

        h, w = frame.rgb.shape[:2]
        view = None
        q, n, share = np.zeros(6), 0, 0.0
        for k in range(rounds):
            p, R = put(q)
            sets = self._expect(d, p, R)
            n = sum(len(P) for P, _ in sets)
            if n < 40:
                break
            if view is None:
                uv = frame.project(np.concatenate([P @ R.T + p for P, _ in sets]))
                view = _View(frame, (*(uv.min(0) - 90), *(uv.max(0) + 90)))

            def off(q):
                p, R = put(q)
                Rh = self.level(R)[1]
                return np.concatenate([view.off(P @ F.T + p, D @ F.T) for (P, D), F in zip(sets, (Rh, R)) if len(P)])

            def res(q, s):
                was = q / each
                if hand is not None:  # from the fingertips to the palm one place is as likely as another
                    a = R0.T @ hand[1][:, 2]
                    was = np.r_[(q[:3] - (q[:3] @ a) * a) / each[:3], was[3:]]
                out = [np.sqrt(1 - np.exp(-(off(q) / s) ** 2)), np.sqrt(n) * PULL * was]
                if floor:
                    out.append([np.sqrt(n) * 0.5 * (put(q)[0][2] - self.tool.joint_h) / 0.004])
                if hand is not None:  # the handle runs between the fingers
                    p, R = put(q)
                    v = hand[0] - p
                    c = hand[1].T @ ((v @ R[:, 2]) * R[:, 2] - v)
                    out.append(np.sqrt(n) * 0.25 * np.array([c[0] / 0.005, c[1] / 0.005, max(c[2] - REACH[1], 0.0, REACH[0] - c[2]) / 0.004]))
                if rest is not None:
                    p, R = put(q)
                    v = np.asarray(rest) - p
                    out.append(np.sqrt(n) * 0.25 * (v - (v @ R[:, 2]) * R[:, 2]) / 0.008)
                return np.concatenate(out)

            starts = [q]
            if k == 0 and hand is not None:  # it may have slid along the fingers, towards the palm
                L = (hand[0] - p0) @ R0[:, 2]
                c = float((p0 + L * R0[:, 2] - hand[0]) @ hand[1][:, 2])
                for to in (-0.052, -0.027, 0.0):
                    if abs(to - c) > 0.01:  # the head stays, and the handle leans over to there
                        z = hand[0] + to * hand[1][:, 2] - p0
                        v = np.cross(R0[:, 2], z / np.linalg.norm(z))
                        v *= np.arcsin(min(np.linalg.norm(v), 1.0)) / max(np.linalg.norm(v), 1e-9)
                        starts.append(np.r_[R0.T @ (p0 - o - _rot(v) @ (p0 - o)), (R0.T @ v)[:2], 0.0])
            if k == 0:
                starts += [q + [0, 0, 0, 0, 0, a * sd[3]] for a in (-1.5, 1.5)] + [q + [0, 0, 0, a * sd[2], b * sd[2], 0] for a, b in ((1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5))]
                if hand is None:  # somebody may have hung it up differently
                    starts += [q + [a * sd[0], b * sd[0], 0, 0, 0, 0] for a in (-1.5, 0, 1.5) for b in (-1.5, 0, 1.5) if a or b]
                starts = sorted(starts, key=lambda q: float((res(q, 8.0) ** 2).sum()))[:4 if hand is not None else 6]
            ends = []
            for q in starts:
                for s in (8.0, 4.0, 2.0) if k == 0 else (3.0, 2.0):
                    q = least_squares(res, q, args=(s,), x_scale=each, max_nfev=10, diff_step=1e-3 / np.maximum(np.abs(q), 1e-2) * 0.3).x
                ends.append((float((res(q, 2.0) ** 2).sum()), tuple(q)))
            q = np.array(min(ends)[1])
            share = float((off(q) < 3).mean())
        p, R = put(q)
        sure = n >= 80 and share > 0.5
        if seen is not None:  # the colours must agree
            fits = self.agree(frame, mask, [p], [R], hand)[0]
            sure = n >= 40 and share > 0.4 and fits > max(0.3, seen - 0.25)
            if not sure and seen > 0.5:  # too little of it shows for its edges: the colours alone then, good to a few cm
                p, R, sure = *new, True
        turn = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))
        got = Found(p, R, bool(sure), round(share, 2), n, round(1e3 * float(np.linalg.norm(p - p0)), 1), round(float(turn), 1))
        self.log.append(got)
        return got
