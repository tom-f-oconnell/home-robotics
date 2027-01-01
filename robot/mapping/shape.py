"""Where exactly does a thing of known shape stand, and which way does it face, when its place is known to within a hand or two?

    shape = Shape(boxes)                                   # [(middle, half sizes, 3x3 rotation)], in the thing's own frame, floor at z 0
    fit = shape.fit(views, rough)                          # views: [(depth, f, cam, pose)], rough: (x, y) of its middle
    fit.pose, fit.sure                                     # (x, y, yaw), in the frame of the views' poses

This is the step between the map, which has a thing's middle to 5 to 15 cm and no direction, and a chore, which wants a few cm and
some degrees. The shape is tried at every direction round the rough place. Each bit of its surface that faces the camera should
be where the depth picture has something. Seeing past it counts against the place, something in front of it doesn't. And what is seen
inside the shape must lie on one of its surfaces: that tells the side with the opening from the one without.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from floor_map import level, points

CLEAR = 0.03  # by how much the best direction must beat the others
GRID = 0.01  # m, of the distances to the surface


@dataclass
class Fit:
    pose: np.ndarray  # x, y, yaw
    score: float  # 1: all of it is where it should be
    rival: float  # the best score at a direction over 30 degrees away
    sure: bool


class Shape:
    def __init__(self, boxes, step=0.02, front=None):
        """front: the direction (x, y) of the side that tells front from back. The robot is only sure if it has looked at that side."""
        self.front = front
        P, N = [], []
        for mid, half, R in boxes:
            half, R = np.asarray(half, float), np.asarray(R, float)
            for a in range(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                u, v = (np.linspace(-half[k], half[k], max(2, int(2 * half[k] / step) + 1)) for k in (b, c))
                for s in (-1, 1):
                    q = np.zeros((len(u) * len(v), 3))
                    q[:, a] = s * half[a]
                    q[:, b], q[:, c] = (g.ravel() for g in np.meshgrid(u, v))
                    n = np.zeros(3)
                    n[a] = s
                    P.append(q @ R.T + mid), N.append(np.tile(R @ n, (len(q), 1)))
        P, N = np.concatenate(P), np.concatenate(N)
        # only what can be seen from outside matters: edges of thin walls would count many times over
        _, i = np.unique(np.c_[np.round(P / step), np.round(N)].astype(int), axis=0, return_index=True)
        self.p, self.n = P[i], N[i]
        self.lo, self.hi = P.min(0), P.max(0)
        self.x0 = self.lo - 0.05
        g = [np.arange(self.x0[k], self.hi[k] + 0.05, GRID) for k in range(3)]
        q = np.stack(np.meshgrid(*g, indexing="ij"), -1)
        far = np.full(q.shape[:3], 9.0)
        for mid, half, R in boxes:
            e = np.abs((q - mid) @ np.asarray(R, float)) - half
            far = np.minimum(far, np.abs(np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0)))
        self.far = far

    @classmethod
    def of_bodies(cls, m, names, front=None):
        """From the box-shaped geoms of MuJoCo bodies as they stand in the model; the first body's middle is the frame's."""
        import mujoco

        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        ids = [m.body(n).id for n in names]
        R0, p0 = d.xmat[ids[0]].reshape(3, 3), d.xpos[ids[0]]
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in ids and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                out.append((R0.T @ (d.geom_xpos[g] - p0), m.geom_size[g].copy(), R0.T @ d.geom_xmat[g].reshape(3, 3)))
        return cls(out, front=front)

    def fit(self, views, rough, reach=0.24, least=0.55) -> Fit:
        """reach: how far off `rough` may be, m."""
        V = []
        for depth, f, cam, pose in views:
            a, b, c = level(*points(depth, f, cam, step=8))
            p, z = points(depth, f, cam, step=6, far=3.0)
            p[:, 2] -= a + b * p[:, 0] + c * p[:, 1]
            p = _turn(p, pose)
            near = (np.hypot(*(p[:, :2] - rough[:2]).T) < reach + np.hypot(*self.hi[:2]) + 0.05) & (p[:, 2] > 0.03)
            V.append((depth, f, cam, np.asarray(pose, float), a, p[near][:: max(1, near.sum() // 500)]))
        d = np.arange(-reach, reach + 1e-6, 0.04)
        xy = np.stack(np.meshgrid(d, d), -1).reshape(-1, 2) + rough[:2]
        tops = []
        few = np.random.default_rng(0).permutation(len(self.p))[:350]
        for yaw in np.arange(0, 2 * math.pi, math.radians(10)):
            s = self._score(V, xy, yaw, few, 0.05)
            k = int(s.argmax())
            tops.append((float(s[k]), np.array([*xy[k], yaw])))
        tops.sort(key=lambda t: -t[0])
        ends = []
        for _, q in tops[:12]:
            for step, turn, tol in ((0.02, 0.06, 0.04), (0.01, 0.03, 0.03), (0.005, 0.012, 0.03)):
                g = np.stack(np.meshgrid(*[np.arange(-2, 3) * step] * 2), -1).reshape(-1, 2)
                best = max(((float(s.max()), np.array([*(q[:2] + g[s.argmax()]), q[2] + t])) for t in np.arange(-2, 3) * turn
                            for s in [self._score(V, q[:2] + g, q[2] + t, few if step > 0.005 else slice(None), tol)]), key=lambda t: t[0])
                q = best[1]
            ends.append(best)
        ends.sort(key=lambda t: -t[0])
        s, q = ends[0]
        other = [t for t, r in ends if abs((r[2] - q[2] + math.pi) % (2 * math.pi) - math.pi) > 0.5]
        rival = max(other, default=min(t[0] for t in tops[:12]))
        q[2] = (q[2] + math.pi) % (2 * math.pi) - math.pi
        return Fit(q, s, rival, bool(s > least and s - rival > CLEAR and self._faced(q, views)))

    def _faced(self, q, views):
        """Whether one of the pictures was taken from within 55 degrees of straight before the telling side."""
        if self.front is None:
            return True
        side = q[2] + math.atan2(self.front[1], self.front[0])
        return any(math.cos(math.atan2(v[3][1] - q[1], v[3][0] - q[0]) - side) > math.cos(math.radians(55)) for v in views)

    def _score(self, V, xy, yaw, which, tol):
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        p, n = self.p[which] @ R.T, self.n[which] @ R.T
        good, faces, odd, inside = (np.zeros(len(xy)) for _ in range(4))
        for depth, f, (at, Rc), pose, a, obs in V:
            h, w = depth.shape
            cp, sp = math.cos(pose[2]), math.sin(pose[2])
            Z = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
            eye, Rw = Z @ at + [pose[0], pose[1], -a], Z @ Rc
            q = p[None] + np.c_[xy, np.zeros(len(xy))][:, None]
            ray = q - eye
            front = (ray * n).sum(-1) < -0.15 * np.linalg.norm(ray, axis=-1)
            e = ray @ Rw
            z = np.maximum(e[..., 2], 0.05)
            u, v = np.round(e[..., 0] / z * f + w / 2 - 0.5).astype(int), np.round(e[..., 1] / z * f + h / 2 - 0.5).astype(int)
            ok = front & (e[..., 2] > 0.2) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
            seen = depth[v.clip(0, h - 1), u.clip(0, w - 1)]
            ok &= seen > 0.1
            gap = seen - z
            hit, past = ok & (np.abs(gap) < tol), ok & (gap > 1.5 * tol)
            good += hit.sum(1) - past.sum(1)
            faces += hit.sum(1) + past.sum(1) + 0.3 * (ok & (gap < -tol)).sum(1)  # hidden by something nearer, mostly by itself
            if len(obs):
                r = (obs[None] - np.c_[xy, np.zeros(len(xy))][:, None]) @ R  # in the thing's frame
                within = ((r > self.lo - 0.02) & (r < self.hi + 0.02)).all(-1)  # with a wall seen where the shape has its opening
                i = np.round((r - self.x0) / GRID).astype(int).clip(0, np.array(self.far.shape) - 1)
                odd += (within & (self.far[i[..., 0], i[..., 1], i[..., 2]] > tol)).sum(1)
                inside += (((r > self.lo - 0.03) & (r < self.hi + 0.03)).all(-1)).sum(1)
        return good / np.maximum(faces, 0.15 * len(p) * len(V)) - odd / np.maximum(inside, 20)


def _turn(p, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.c_[pose[0] + c * p[:, 0] - s * p[:, 1], pose[1] + s * p[:, 0] + c * p[:, 1], p[:, 2]]
