"""Detergent pods in a pile, each as a box of known size, from two pictures by the camera on the wrist.

Only pods that show whole are found, which are the ones on top, and the only ones worth reaching for.

1. Two straight edges that meet in a corner could be two sides of a pod's face. Their three end points and the known
   sizes give up to four places in space where that pod would have to be.
2. A place counts if the pod's outline falls on edges in the picture and all of it has one of the pods' colours.
3. The best ones are adjusted until their edges fall on those in all the pictures. In one picture a pod's long face can pass for
   a shorter one nearer by; from another place it can't.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .leaning import _rot, _View

# hue (OpenCV: 0 to 180) ranges of the pods' colours; None: white or grey, which has no hue
COLOURS = {"blue": (95, 125), "green": (62, 92), "white": None}


@dataclass
class Pod:
    pos: np.ndarray
    R: np.ndarray  # its axes, in the order of the half sizes, as columns
    edges: float  # share of its visible edges found, 0 to 1
    colour: float  # share of its visible faces in one colour
    kind: str = ""

    @property
    def score(self):
        return self.edges * self.colour


def colour_map(rgb, colours=COLOURS):
    """Per pixel which of the colours it has, counted from 1; 0: none."""
    import cv2

    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.5), cv2.COLOR_RGB2HSV)
    h, s, v = (hsv[..., k].astype(int) for k in range(3))
    out = np.zeros(h.shape, np.uint8)
    for k, c in enumerate(colours.values()):
        out[(s < 45) & (v > 45) if c is None else (s > 80) & (h >= c[0]) & (h <= c[1])] = k + 1
    return out


class PodFinder:
    def __init__(self, half, colours=COLOURS):
        """half: the pod's half sizes, m."""
        self.half, self.names = np.array(half, float), list(colours)
        self.colours = colours
        P, D, F = [], [], []  # points on the edges, their directions, the two faces each belongs to
        t = np.linspace(-0.92, 0.92, 13)
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            for a in (-1, 1):
                for b in (-1, 1):
                    p = np.zeros((len(t), 3))
                    p[:, k], p[:, i], p[:, j] = t, a, b
                    P.append(p * self.half)
                    D.append(np.tile(np.eye(3)[k], (len(t), 1)))
                    F.append(np.tile([2 * i + (a > 0), 2 * j + (b > 0)], (len(t), 1)))
        self.P, self.D, self.F = np.concatenate(P), np.concatenate(D), np.concatenate(F)
        g = np.linspace(-0.85, 0.85, 6)
        S, SF = [], []
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            for a in (-1, 1):
                p = np.zeros((36, 3))
                p[:, k], p[:, i], p[:, j] = a, np.repeat(g, 6), np.tile(g, 6)
                S.append(p * self.half)
                SF.append(np.full(36, 2 * k + (a > 0)))
        self.S, self.SF = np.concatenate(S), np.concatenate(SF)
        self.normal = np.array([s * np.eye(3)[k] for k in range(3) for s in (-1, 1)])

    def _shown(self, pos, R, eye):
        """Which of the six faces look at the eye, not too much from the side."""
        N = self.normal @ R.T
        c = pos + N * self.half.repeat(2)[:, None]
        v = eye - c
        return (N * v).sum(1) > 0.08 * np.linalg.norm(v, axis=1)

    def _edges(self, view, pos, R, s):
        on = self._shown(pos, R, view.f.pos)[self.F].any(1)
        return np.exp(-(view.off(pos + self.P[on] @ R.T, self.D[on] @ R.T) / s) ** 2).mean()

    def _colour(self, frame, cmap, pos, R):
        on = self._shown(pos, R, frame.pos)[self.SF]
        uv = np.round(frame.project(pos + self.S[on] @ R.T)).astype(int)
        h, w = cmap.shape
        ok = (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
        if not ok.all():
            return 0.0, 0
        n = np.bincount(cmap[uv[:, 1], uv[:, 0]], minlength=len(self.names) + 1) / len(uv)
        k = int(n[1:].argmax()) + 1
        return float(n[k]), k

    def _corners(self, seg, near=14.0):
        """Triples (corner, end, end) of picture points where two lines meet."""
        long = np.hypot(*(seg[:, 2:] - seg[:, :2]).T)
        A, B, way = seg[:, :2], seg[:, 2:], (seg[:, 2:] - seg[:, :2]) / long[:, None]
        # a line broken in two by a shadow is one line too
        more = []
        for i in range(len(seg)):
            d = A - B[i]
            gap = np.hypot(*d.T)
            for j in np.flatnonzero((gap < 25) & (way @ way[i] > 0.997) & (np.abs(d @ [-way[i][1], way[i][0]]) < 2.0)):
                if j != i:
                    more.append([*A[i], *B[j]])
        if more:
            seg = np.concatenate([seg, more])
            long = np.hypot(*(seg[:, 2:] - seg[:, :2]).T)
            way = (seg[:, 2:] - seg[:, :2]) / long[:, None]
        ends = np.concatenate([seg[:, :2], seg[:, 2:]])
        other = np.concatenate([seg[:, 2:], seg[:, :2]])
        n, out = len(seg), []
        for i in range(2 * n):
            for j in np.flatnonzero(np.hypot(*(ends[i + 1:] - ends[i]).T) < near) + i + 1:
                a, b = way[i % n], way[j % n]
                cross = a[0] * b[1] - a[1] * b[0]
                if j % n == i % n or abs(cross) < 0.35:
                    continue
                d = ends[j] - ends[i]
                c = ends[i] + a * (d[0] * b[1] - d[1] * b[0]) / cross
                if np.hypot(*(c - ends[i])) < near:
                    out.append((c, other[i], other[j]))
        return out

    def find(self, frames, low, high, centre=None, radius=None, best=40, sure=0.45):
        """Pods whose middle is between the heights low and high (m, in the room), and within radius of centre (x, y)."""
        import cv2
        from scipy.optimize import least_squares

        frames = frames if isinstance(frames, (list, tuple)) else [frames]
        frame = frames[0]
        h, w = frame.rgb.shape[:2]
        mid = np.array([*(centre if centre is not None else (0, 0)), (low + high) / 2])
        box = (0, 0, w, h)
        if centre is not None:
            r = radius * np.array([[i, j] for i in (-1, 1) for j in (-1, 1)])
            uv = frame.project(np.concatenate([np.c_[mid[:2] + r, np.full(4, z)] for z in (low, high)]))
            box = (*(uv.min(0) - 60), *(uv.max(0) + 60))
            if box[2] - max(box[0], 0) < 60 or box[3] - max(box[1], 0) < 60:
                return []
        view, cmap = _View(frame, box), colour_map(frame.rgb, self.colours)
        views = [(frame, view, cmap)] + [(f, _View(f, (0, 0, w, h)), colour_map(f.rgb, self.colours)) for f in frames[1:]]
        K = np.array([[frame.f, 0, w / 2 - 0.5], [0, frame.f, h / 2 - 0.5], [0, 0, 1.0]])
        a = self.half * 2
        seen = []

        def inside(p):
            return low <= p[2] <= high and (centre is None or np.hypot(*(p[:2] - mid[:2])) < radius)

        for c, e1, e2 in self._corners(view.seg):
            img = np.array([c, e1, e2], np.float32).reshape(3, 1, 2)
            for i in range(3):
                for j in range(3):
                    if i == j:
                        continue
                    k = 3 - i - j
                    # the corner at (-, -) of the face, its sides along axes i and j
                    obj = np.zeros((3, 3), np.float32)
                    obj[1, i], obj[2, j] = a[i], a[j]
                    n, rv, tv = cv2.solveP3P(obj.reshape(3, 1, 3), img, K, None, flags=cv2.SOLVEPNP_AP3P)
                    for q in range(n):
                        if not 0.08 < tv[q][2, 0] < 0.8:
                            continue
                        Rc = cv2.Rodrigues(rv[q])[0]
                        corner, R = frame.pos + frame.R @ tv[q][:, 0], frame.R @ Rc
                        face = corner + R @ (np.eye(3)[i] * a[i] + np.eye(3)[j] * a[j]) / 2
                        for s in (-1, 1):  # the rest of the pod is behind the face
                            if s * R[:, k] @ (face - frame.pos) <= 0:
                                continue
                            pos = face + s * R[:, k] * self.half[k]
                            if inside(pos):
                                seen.append((pos, R))
        ranked = []
        for pos, R in seen:
            e = self._edges(view, pos, R, 6.0)
            if e > 0.35:
                col, _ = self._colour(frame, cmap, pos, R)
                if col > 0.8:
                    ranked.append((e * col, pos, R))
        ranked.sort(key=lambda t: -t[0])
        out = []
        for _, pos, R in ranked[:best * 6]:
            if sum(np.linalg.norm(pos - o.pos) < 0.006 for o in out) >= 3 or len(out) >= best * 2:
                continue

            def place(x):
                return pos + x[:3], _rot(x[3:]) @ R

            for s in (5.0, 2.0):
                p0, R0 = pos, R
                ons = [self._shown(p0, R0, f.pos)[self.F].any(1) for f in frames]

                def res(x):
                    p, Q = place(x)
                    off = np.concatenate([v.off(p + self.P[on] @ Q.T, self.D[on] @ Q.T) for (_, v, _), on in zip(views, ons)])
                    return np.r_[np.sqrt(1 - np.exp(-(off / s) ** 2)), x[:3] * 20, x[3:]]

                pos, R = place(least_squares(res, np.zeros(6), x_scale=[1e-3] * 3 + [0.03] * 3, max_nfev=15).x)
            if inside(pos):
                cols = [self._colour(f, c, pos, R) for f, _, c in views]
                if len({k for _, k in cols}) == 1:
                    worst = min(float(self._edges(v, pos, R, 2.5)) for _, v, _ in views)
                    out.append(Pod(pos, R, worst, min(c for c, _ in cols), self.names[cols[0][1] - 1] if cols[0][1] else ""))
        out = sorted((o for o in out if o.score > sure), key=lambda o: -o.score)
        keep = []
        for o in out:
            if not any(self._overlap(o, k) for k in keep):  # two pods can't be in the same place: the surer one is right
                keep.append(o)
        return keep[:best]

    def _overlap(self, a, b, spare=0.003):
        if np.linalg.norm(a.pos - b.pos) < 2 * self.half.min() - spare:
            return True
        pts = lambda o: o.pos + self.S * (1 - spare / self.half) @ o.R.T  # noqa: E731
        inside = lambda p, o: (np.abs((p - o.pos) @ o.R) < self.half - spare).all(1).any()  # noqa: E731
        return inside(pts(a), b) or inside(pts(b), a)

    @staticmethod
    def _rim(size, n=17):
        """Points on a rectangle's four sides, and the sides' directions."""
        t = np.linspace(-0.92, 0.92, n)
        o, z = np.ones(n), np.zeros(n)
        P = np.concatenate([np.c_[t, o, z], np.c_[t, -o, z], np.c_[o, t, z], np.c_[-o, t, z]]) * [*size, 1]
        return P, np.repeat(np.eye(3)[[0, 0, 1, 1]], n, axis=0)

    @staticmethod
    def _climb(f, x, steps):
        """Small steps uphill from x, for each (step sizes, sharpness) in turn."""
        for step, s in steps:
            v = f(x, s)
            for _ in range(8):
                w, y = max((f(y, s), y) for y in (tuple(a + i * b for a, b, i in zip(x, step, q)) for q in np.ndindex(*[3] * len(x)))
                           for y in [tuple(a - b for a, b in zip(y, step))])
                if w <= v + 1e-9:
                    break
                v, x = w, y
        return x

    def find_rim(self, frame, rim, size, axes, far=0.016, view=None, more=None):
        """Where a hollow's opening is: (how far along its two directions and turned (rad, about the third) from where it was said to be, 0 to 1 how much of it shows).
        rim: the opening's middle, to within `far`; size: its half sizes; axes: the hollow's, as columns (length, width, up).
        more: (points, directions) of other edges that are fixed to it, from the rim's middle and along the axes, such as a lid beside it."""
        h, w = frame.rgb.shape[:2]
        view = view or _View(frame, (0, 0, w, h))
        C, CD = self._rim(size)
        if more is not None:
            C, CD = np.concatenate([C, more[0]]), np.concatenate([CD, more[1]])

        def score(x, s):
            c, si = np.cos(x[2]), np.sin(x[2])
            T = axes @ np.array([[c, -si, 0], [si, c, 0], [0, 0, 1.0]])
            return float(np.exp(-(view.off(rim + axes[:, 0] * x[0] + axes[:, 1] * x[1] + C @ T.T, CD @ T.T) / s) ** 2).mean())

        # a lid or a shadow beside the hollow can look like its edge: of two that fit about as well take the nearer
        worth = lambda x, s: score(x, s) - 0.2 / far * np.hypot(x[0], x[1]) - 1.5 * abs(x[2])  # noqa: E731
        g = np.arange(-far, far + 1e-4, 0.002)
        turns = (0.0,) if more is None else (-0.03, 0.0, 0.03)  # alone it is too small to tell its turn
        tops = sorted(((worth((a, b, t), 6.0), a, b, t) for a in g for b in g for t in turns), reverse=True)[:8]
        t = 0.0 if more is None else 1.0
        x = max((self._climb(worth, q[1:], (((0.001, 0.001, 0.01 * t), 4.0), ((0.0004, 0.0004, 0.003 * t), 2.5))) for q in tops), key=lambda x: worth(x, 2.5))
        return np.array(x), score(x, 2.5)

    def find_lying(self, frames, rim, size, axes, depth, far=0.016, sure=0.55, more=None):
        """A pod that lies flat in a hollow it only just fits, where the hollow's edges hide most of its corners. Its place along two
        directions and its turn are open. depth: how far below the opening its middle is; the rest as in find_rim.
        Returns (pod or None, how far the rim is from where it was said to be (m, m, rad), or None, {colour: share of the opening})."""
        h, w = frames[0].rgb.shape[:2]
        T, TD = self._rim(self.half[:2])
        T = T + [0, 0, self.half[2]]
        g = np.linspace(-0.8, 0.8, 21)
        G = np.stack([np.repeat(g, 21) * size[0], np.tile(g, 21) * size[1], np.full(441, self.half[2] - depth)], 1) @ axes.T
        views, offs, share = [], [], []
        for f in frames:
            view = _View(f, (0, 0, w, h))
            x, sc = self.find_rim(f, rim, size, axes, far, view, more)
            if sc > 0.55:
                cmap, o = colour_map(f.rgb, self.colours), axes[:, 0] * x[0] + axes[:, 1] * x[1]
                uv = np.round(f.project(rim + o + G)).astype(int)
                if (uv < 0).any() or (uv >= [w, h]).any():
                    continue
                share.append(np.bincount(cmap[uv[:, 1], uv[:, 0]], minlength=len(self.names) + 1)[1:] / len(uv))
                views.append((f, view, cmap, o))
                offs.append(x)
        if not views:
            return None, None, {}
        share = dict(zip(self.names, np.mean(share, 0)))

        def pose(x):
            c, s = np.cos(x[2]), np.sin(x[2])
            return rim - axes[:, 2] * depth + axes[:, 0] * x[0] + axes[:, 1] * x[1], axes @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

        def score(x, s):
            p, R = pose(x)
            return float(np.mean([np.exp(-(v.off(p + o + T @ R.T, TD @ R.T) / s) ** 2).mean() for _, v, _, o in views]))

        room = np.maximum(np.asarray(size) - min(self.half[:2]), 0)
        grid = [(a, b, t) for a in np.arange(-room[0], room[0] + 1e-4, 0.002) for b in np.arange(-room[1], room[1] + 1e-4, 0.002)
                for t in np.radians(np.arange(0, 180, 6.0))]
        found, mid = [], np.mean(offs, 0)
        for x in sorted(grid, key=lambda x: -score(x, 6.0))[:10]:
            x = self._climb(score, x, (((0.001, 0.001, 0.03), 4.0), ((0.0004, 0.0004, 0.01), 2.5)))
            p, R = pose(x)
            cols = [self._colour(f, c, p + o, R) for f, _, c, o in views]
            k = cols[0][1]
            found.append(Pod(p + axes[:, 0] * mid[0] + axes[:, 1] * mid[1], R, score(x, 2.5), min(c for c, _ in cols), self.names[k - 1] if k else ""))
        o = max(found, key=lambda o: o.score)
        # a coloured pod shows by its colour alone; its place is then good enough to know that it is in there
        hue = max((share[n] for n, c in self.colours.items() if c is not None), default=0)
        return o if o.score > sure or (hue > 0.3 and self.colours.get(o.kind)) else None, mid, share
