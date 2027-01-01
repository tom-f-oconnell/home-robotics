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
    def __init__(self, boxes, step=0.02, front=None, opening=None, clutter=()):
        """clutter: boxes like the others where anything may be seen without its counting against the shape, such as wire racks.
        front: the direction (x, y) of the side that tells front from back. The robot is only sure if it has looked at that side.
        opening: (half width, bottom, top) of the opening in that side, m, to be looked for in the colour picture as well."""
        self.front, self.opening = front, opening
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
        for mid, half, R in clutter:
            far[(np.abs((q - mid) @ np.asarray(R, float)) <= half).all(-1)] = 0.0
        self.far = far

    @classmethod
    def of_bodies(cls, m, names, front=None, opening=None, d=None, clutter=()):
        """From the box-shaped geoms of MuJoCo bodies as they stand in the model, or in the data `d`; the first body's middle is the frame's.
        clutter: bodies that count as such, by the box round them."""
        import mujoco

        if d is None:
            d = mujoco.MjData(m)
            mujoco.mj_kinematics(m, d)
        ids = [m.body(n).id for n in names]
        R0, p0 = d.xmat[ids[0]].reshape(3, 3), d.xpos[ids[0]]
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in ids and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                out.append((R0.T @ (d.geom_xpos[g] - p0), m.geom_size[g].copy(), R0.T @ d.geom_xmat[g].reshape(3, 3)))
        rough = []
        for n in clutter:
            g = np.flatnonzero(m.geom_bodyid == m.body(n).id)
            q = (d.geom_xpos[g] - p0) @ R0
            lo, hi = q.min(0) - 0.03, q.max(0) + 0.03
            rough.append(((lo + hi) / 2, (hi - lo) / 2, np.eye(3)))
        return cls(out, front=front, opening=opening, clutter=rough)

    def fit(self, views, rough, reach=0.24, least=0.55, facing=None) -> Fit:
        """reach: how far off `rough` may be, m. facing: its direction (rad) if that is known to 20 degrees or so; then `sure` is only about its
        place, and something else should confirm it. A view may have its colour picture as a fifth part."""
        V = []
        for depth, f, cam, pose, *_ in views:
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
        for yaw in np.arange(0, 2 * math.pi, math.radians(10)) if facing is None else facing + np.radians([-20, -10, 0, 10, 20]):
            s = self._score(V, xy, yaw, few, 0.05)
            k = int(s.argmax())
            tops.append((float(s[k]), np.array([*xy[k], yaw])))
        tops.sort(key=lambda t: -t[0])

        def refine(q):
            for step, turn, tol in ((0.02, 0.06, 0.04), (0.01, 0.03, 0.03), (0.005, 0.012, 0.03)):
                g = np.stack(np.meshgrid(*[np.arange(-2, 3) * step] * 2), -1).reshape(-1, 2)
                best = max(((float(s.max()), np.array([*(q[:2] + g[s.argmax()]), q[2] + t])) for t in np.arange(-2, 3) * turn
                            for s in [self._score(V, q[:2] + g, q[2] + t, few if step > 0.005 else slice(None), tol)]), key=lambda t: t[0])
                q = best[1]
            return best

        ends = []
        for _, q in tops[:12]:
            best = refine(q)
            ends.append(best)
        ends.sort(key=lambda t: -t[0])
        s, q = ends[0]
        other = [t for t, r in ends if abs((r[2] - q[2] + math.pi) % (2 * math.pi) - math.pi) > 0.5]
        rival = max(other, default=min(t[0] for t in tops[:12]))
        sure = s > least and (s - rival > CLEAR or facing is not None) and self._faced(q, views)
        if self.opening is not None:
            # the opening's outline in the colour picture: there, or clearly not there, on the side that it looks at
            turned = next(((t, r) for t, r in ends if abs(abs((r[2] - q[2] + math.pi) % (2 * math.pi) - math.pi) - math.pi) < 0.3), None) or refine(q + [0, 0, math.pi])
            for (s1, this), (s2, that) in (((s, q), turned), (turned, (s, q))):
                seen = [opening_seen(v[4], v[1], v[2], v[3], this, self.front, self.opening, abs(np.dot(self.front, self.hi[:2])))
                        for v in views if len(v) > 4 and self._faced(this, [v], 50)]
                seen = [x for x in seen if x is not None]
                if seen and max(seen) > 2.5 and s1 > 0.35:
                    s, q, rival, sure = s1, this, s2, True
                elif seen and max(seen) < 1.3 and s2 > 0.35 and self._faced(this, views, 30):
                    s, q, rival, sure = s2, that, s1, True
        q[2] = (q[2] + math.pi) % (2 * math.pi) - math.pi
        return Fit(q, s, rival, bool(sure))

    def _faced(self, q, views, within=55):
        """Whether one of the pictures was taken from nearly straight before the telling side."""
        if self.front is None:
            return True
        side = q[2] + math.atan2(self.front[1], self.front[0])
        return any(math.cos(math.atan2(v[3][1] - q[1], v[3][0] - q[0]) - side) > math.cos(math.radians(within)) for v in views)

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


def opening_seen(rgb, f, cam, pose, q, front, opening, y):
    """How clearly the outline of an opening stands out in the picture, were the thing at q = (x, y, yaw): the weakest of its two sides and
    its top, in units of the picture's usual contrast there. A see-through hood has no depth to go by, but the edge of its opening shows.
    opening: (half width, bottom, top), in a wall `y` out from the thing's middle towards `front`. None: not all of it is in the picture."""
    import cv2

    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.5).astype(np.float32)
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    h, w = grey.shape
    out = np.asarray([*front, 0.0]) * y
    side = np.array([-front[1], front[0], 0.0])
    a, lo, hi = opening
    c, s = math.cos(q[2]), math.sin(q[2])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cp, sp = math.cos(pose[2]), math.sin(pose[2])
    Z = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
    eye, Rw = Z @ cam[0] + [pose[0], pose[1], 0], Z @ cam[1]
    t = np.linspace(0.08, 0.92, 40)[:, None]
    lines = []
    for k, (p0, p1) in enumerate((((-a, lo), (-a, hi)), ((a, lo), (a, hi)), ((-a, hi), (a, hi)))):
        p = np.array([side * p0[0] + out + [0, 0, p0[1]]]) * (1 - t) + np.array([side * p1[0] + out + [0, 0, p1[1]]]) * t
        e = (p @ R.T + [q[0], q[1], 0] - eye) @ Rw
        if (e[:, 2] < 0.2).any():
            return None
        uv = e[:, :2] / e[:, 2:] * f + [w / 2 - 0.5, h / 2 - 0.5]
        d = uv[-1] - uv[0]
        n = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-6)
        lines.append((uv, n))
    allp = np.concatenate([u for u, _ in lines])
    near = int(0.035 * f / max(float(np.linalg.norm(np.array([q[0], q[1], lo]) - eye)), 0.3))  # its place is some cm off
    x0, y0 = allp.min(0) - near - 2
    x1, y1 = allp.max(0) + near + 2
    if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
        return None
    usual = np.median(np.hypot(gx, gy)[int(y0): int(y1), int(x0): int(x1)]) + 1.0
    d = np.arange(-near, near + 1, 2)
    dx, dy = (g.ravel() for g in np.meshgrid(d, d))
    worst = np.full(len(dx), 1e9)
    for uv, n in lines:
        i, j = np.round(uv[:, 1][None] + dy[:, None]).astype(int), np.round(uv[:, 0][None] + dx[:, None]).astype(int)
        g = gx[i, j] * n[0] + gy[i, j] * n[1]
        worst = np.minimum(worst, np.abs(g.mean(1)))  # an edge has the same sign all along, clutter doesn't
    return float(worst.max() / usual)


def _turn(p, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.c_[pose[0] + c * p[:, 0] - s * p[:, 1], pose[1] + s * p[:, 0] + c * p[:, 1], p[:, 2]]
