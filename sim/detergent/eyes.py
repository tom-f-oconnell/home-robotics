"""What the detergent chore sees with the head camera: itself, the jug with its tap, the washer, and the cup.

The robot has a map: the shelf, the wall and the cabinet where they are, the jug and the washer about where they
should be. `upset` puts the real ones elsewhere without telling it. Its own place, its camera's mounting and the furniture
are robot/vision's work (belief.py, landmarks.py); `find_cup` is for a plain round cup on a surface of known height.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROBOT = Path(__file__).resolve().parents[2] / "robot"
sys.path[:0] = [str(ROBOT), str(ROBOT / "aharobot")]
import belief  # noqa: E402
from vision.aim import turn_head  # noqa: E402
from vision.landmarks import Eyes, Landmarks, fixed_furniture, look  # noqa: E402

JUG = (0.025, 0.010, np.radians(6))  # how far the jug may be from its usual place: along the shelf, across it, turned
WASHER = (0.020, 0.015, np.radians(1.5))
CUP = 0.008  # m, the cup from the middle of its spot, each way


def upset(b, rng):
    """Jug (with the cup along) and washer shifted for real, and the cup on its spot; the robot isn't told."""
    b.shift_real("jug", *(rng.uniform(-1, 1, 3) * JUG), along=["cup", *(n for n in names(b.m) if n.startswith("ball"))])
    b.shift_real("washer", *(rng.uniform(-1, 1, 3) * WASHER))
    dx = rng.uniform(-CUP, CUP, 2)
    for n in names(b.m):
        if n == "cup" or n.startswith("ball"):
            a = b.m.jnt_qposadr[b.m.body(n).jntadr[0]]
            b.d.qpos[a:a + 2] += dx
    mujoco.mj_forward(b.m, b.d)
    b.refresh()


def names(m):
    return [m.body(k).name for k in range(m.nbody)]


class Look:
    def __init__(self, b, ctrl, seed, cup):
        """cup: (radius outside, height)."""
        self.b, self.c, self.r, self.h = b, ctrl, *cup
        self.eyes = b.eyes = Eyes(b, seed)
        self.eyes.marks.close()
        self.eyes.marks = Landmarks(b.bm, geoms=fixed_furniture(b.bm, skip=("jug", "washer")))
        self.log = []

    def here(self):
        """Where the robot stands, whatever it has driven since."""
        b = self.b
        b.since = max(b.since, 1.0)
        b.looking = True
        try:
            return self.eyes(self.c)
        finally:
            b.looking = False

    def nod(self, body=None):
        """Turn the head until the thing is wholly in the picture; None: back to its usual place."""
        t = self.eyes.aim(body) if body else None
        if t is None:
            turn_head(self.c, 0.0, 0.0)
        elif t:
            turn_head(self.c, 0.0, t + float(self.b.bd.ctrl[self.b.bm.actuator("head_tilt").id]))

    def find(self, body, sd):
        """Puts the jug or the washer right on the map, and from then on goes by it too. False if unsure."""
        self.nod(body)
        fix = self.eyes.find(body, sd=sd)
        self.nod()
        if not (fix and fix.sure):
            return False
        m = self.b.bm
        k = m.body(body).id
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] == k:
                self.eyes.marks.use[g] = True
        return True

    def find_cup(self, near, sd=0.015, seed=0):
        """Middle of the cup's bottom (x, y), standing upright at height near[2] somewhere about near. None if unsure.
        The edges a cup shows are its rim, the front of its bottom and its two sides; what the map says is in front of them is left out."""
        from scipy.optimize import least_squares
        from vision.leaning import _View

        b, r, h = self.b, self.r, self.h
        self.nod("jug")
        f = self.eyes.camera.see(b.bd)
        hidden = self._depth()
        self.nod()
        ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)

        def outline(xy):
            o = np.array([*xy, near[2]])
            ring = np.c_[np.cos(ang), np.sin(ang), 0 * ang]
            way = np.c_[-np.sin(ang), np.cos(ang), 0 * ang]
            to = f.pos - o
            front = ring @ to > r  # of the bottom, only the side towards the camera shows
            a0, half = np.arctan2(to[1], to[0]), np.arccos(np.clip(r / np.hypot(*to[:2]), -1, 1))
            up = np.linspace(0.05, 0.95, 16)[:, None] * h * np.array([0, 0, 1.0])
            P, D = [o + r * ring + [0, 0, h], o + r * ring], [way, way]
            for a in (a0 - half, a0 + half):
                P.append(o + r * np.array([np.cos(a), np.sin(a), 0]) + up)
                D.append(np.tile([0, 0, 1.0], (len(up), 1)))
            return np.concatenate(P), np.concatenate(D), np.r_[front | True, front, np.ones(2 * len(up), bool)]  # always as many points

        P, *_ = outline(near[:2])
        uv = f.project(P)
        pad = 60 + f.f * 2.5 * sd / max(0.2, np.linalg.norm(f.pos - near))
        view = _View(f, (*(uv.min(0) - pad), *(uv.max(0) + pad)))
        H, W = hidden.shape

        def seen(P):
            uv = np.round(f.project(P)).astype(int)
            z = (P - f.pos) @ f.R[:, 2]
            ok = (uv >= 3).all(1) & (uv[:, 0] < W - 3) & (uv[:, 1] < H - 3)
            out = np.zeros(len(P), bool)
            u, v = uv[ok].T
            near_ = np.min([hidden[v + j, u + i] for i in (-3, 0, 3) for j in (-3, 0, 3)], axis=0)
            out[ok] = z[ok] < near_ + 0.012
            return out

        def cost(xy, s):
            P, D, shows = outline(xy)
            k = seen(P) & shows
            e = np.where(k, view.off(P, D), 0.0)
            if k.sum() < 35:  # out of the picture or hidden: nothing to go by, which is no good fit
                return np.full(len(P), 1 / np.sqrt(len(P))), k, e + 99
            return np.sqrt(1 - np.exp(-(e / s) ** 2)) / np.sqrt(k.sum()), k, e

        g = np.arange(-2.5 * sd, 2.5 * sd + 1e-9, 0.004)
        starts = sorted(((float((cost(near[:2] + [x, y], 6.0)[0] ** 2).sum()) + 0.02 * (x * x + y * y) / sd**2, x, y) for x in g for y in g))
        ends, apart = [], []
        for _, x, y in starts:
            if all(np.hypot(x - p, y - q) > 0.010 for p, q in apart):
                apart.append((x, y))
            if len(apart) == 5:
                break
        for x, y in apart:
            q = near[:2] + np.array([x, y])
            for s in (6.0, 3.0, 2.0):
                q = least_squares(lambda p: np.r_[cost(p, s)[0], 0.03 * (p - near[:2]) / sd], q, x_scale=sd, max_nfev=15, diff_step=3e-4).x
            c, k, e = cost(q, 2.0)
            ends.append((float((c**2).sum()), *q, float((e[k] < 3).mean()), int(k.sum())))
        ends.sort()
        best = ends[0]
        other = min((e[0] for e in ends if np.hypot(e[1] - best[1], e[2] - best[2]) > 0.008), default=np.inf)
        sure = best[3] > 0.6 and best[4] >= 35 and other / best[0] > 1.1
        real = belief.move(b.E, b.d.body("cup").xpos)  # for the score only
        self.log.append(dict(cup=sure, share=round(best[3], 2), points=best[4], second=round(min(other / best[0], 9.9), 2),
                             off_mm=(1000 * (np.array(best[1:3]) - real[:2])).round(1).tolist()))
        return np.array([best[1], best[2], near[2]]) if sure else None

    def _depth(self):
        """How far what is on the map is, in the picture, without the cup and what is in it."""
        b, marks = self.b, self.eyes.marks
        m = b.bm
        loose = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "cup" or m.body(m.geom_bodyid[g]).name.startswith("ball")]
        keep = m.geom_group[loose].copy()
        m.geom_group[loose] = 5
        try:
            return marks._draw(b.bd, "depth").astype(float)
        finally:
            m.geom_group[loose] = keep
