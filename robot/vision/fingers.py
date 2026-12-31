"""Where exactly is the wrist camera on the hand? It can tell by looking at its own fingers.

The fingertips are 7 cm from the camera, so being 3 mm wrong about its place there shifts everything
between them by some 30 px, too much to tell what they hold. The shape of the fingers and how far they
are open are known, so their edges in one or two pictures give the camera's real place in the hand.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .leaning import _rot, _View


def mesh_edges(V, F, sharp=30.0, step=0.002):
    """Sharp edges of a triangle mesh as (points, directions, outward normals of the two faces)."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    size = np.linalg.norm(n, axis=1)
    n = n / np.maximum(size, 1e-15)[:, None]
    _, same = np.unique(np.round(V, 6), axis=0, return_inverse=True)  # corners are often stored twice
    same = same.ravel()
    at = {}
    for k, f in enumerate(F):
        if size[k] > 1e-12:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                i, j = same[f[a]], same[f[b]]
                at.setdefault((min(i, j), max(i, j)), []).append((k, f[a], f[b]))
    P, D, N = [], [], []
    for q in at.values():
        if len(q) != 2 or n[q[0][0]] @ n[q[1][0]] > np.cos(np.radians(sharp)):
            continue
        a, b = V[q[0][1]], V[q[0][2]]
        L = np.linalg.norm(b - a)
        k = max(1, round(L / step))
        P.append(a + (np.arange(k)[:, None] + 0.5) / k * (b - a))
        D.append(np.tile((b - a) / L, (k, 1)))
        N.append(np.tile(np.stack([n[q[0][0]], n[q[1][0]]]), (k, 1, 1)))
    return np.concatenate(P), np.concatenate(D), np.concatenate(N)


def moved(frame, t, w):
    """The frame with the camera shifted by t and turned by the rotation vector w (hand axes)."""
    return replace(frame, pos=frame.pos + t, R=_rot(np.asarray(w)) @ frame.R)


def calibrate(frames, edges, reach=0.010):
    """How far off the camera's believed place is: (shift, rotation vector, score 0 to 1), for moved().
    frames: pictures with the camera's pose in the hand's axes; edges: for each, (points, directions,
    normals) of both fingers there at that opening."""
    from scipy.optimize import least_squares

    views = [_View(f, (0, 0, f.rgb.shape[1], f.rgb.shape[0])) for f in frames]
    base = [v.f for v in views]
    pts = []
    for f, (P, D, N) in zip(base, edges):  # those that face the camera and are in its picture
        uv, h, w = f.project(P), *f.rgb.shape[:2]
        z = (P - f.pos) @ f.R[:, 2]
        k = ((N * (f.pos - P)[:, None]).sum(2) > 0).any(1) & (z > 0.03) & (uv > 60).all(1) & (uv[:, 0] < w - 60) & (uv[:, 1] < h - 60)
        pts.append((P[k], D[k]))

    def off(q, thin=1):
        r = []
        for v, f, (P, D) in zip(views, base, pts):
            v.f = moved(f, q[:3], q[3:])
            r.append(v.off(P[::thin], D[::thin]))
            v.f = f
        return np.concatenate(r)

    good = lambda q, s, thin=1: np.exp(-(off(q, thin) / s) ** 2).mean()  # noqa: E731
    a, b = np.arange(-reach, reach + 1e-6, 0.001), np.arange(-reach, reach + 1e-6, 0.0025)
    # moving sideways and turning look nearly the same from here, so turning can wait
    grid = [np.array([x, y, z, 0, 0, 0]) for x in a for y in a for z in b]
    first = np.argsort([-good(q, 6.0, 7) for q in grid])[:5]
    best = (-1.0, np.zeros(6))
    for i in first:
        q = grid[i]
        for _ in range(2):
            q = least_squares(lambda p: np.r_[np.sqrt(1 - np.exp(-(off(p * [1, 1, 1, 10, 10, 10], 2) / 4.0) ** 2)), p[3:] * 30],
                              q / [1, 1, 1, 10, 10, 10], x_scale=1e-3, diff_step=None, max_nfev=20).x * [1, 1, 1, 10, 10, 10]
        s = good(q, 2.0)
        if s > best[0]:
            best = (float(s), q)
    return best[1][:3], best[1][3:], best[0]


def still_edges(pictures, turns=12):
    """Edges that stay where they are in all the pictures: the fingers and what they hold, as the
    background moves. Boolean image."""
    import cv2

    found = []
    for rgb in pictures:
        g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.2))
        gx, gy = cv2.Sobel(g, cv2.CV_16S, 1, 0), cv2.Sobel(g, cv2.CV_16S, 0, 1)
        found.append((cv2.Canny(gx, gy, 40, 110, L2gradient=True) > 0, np.arctan2(gy, gx) % np.pi))
    on, a = found[0]
    keep = on.copy()
    k = np.minimum((a / np.pi * turns).astype(int), turns - 1)
    for on2, a2 in found[1:]:
        near = np.zeros_like(on)
        for b in range(turns):  # a like edge at most 1 px away
            off = np.abs((a2 - (b + 0.5) * np.pi / turns + np.pi / 2) % np.pi - np.pi / 2)
            near |= on & (k == b) & (cv2.dilate((on2 & (off < 1.5 * np.pi / turns)).astype(np.uint8), np.ones((3, 3))) > 0)
        keep &= near
    _, lab, st, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    return keep & (st[lab, 4] >= 12)


@dataclass
class InHand:
    type: str
    pos: np.ndarray  # in the hand's axes
    R: np.ndarray
    score: float  # 0 to 2


class HeldFinder:
    """Which piece of cutlery hangs from the fingers, and how. Everything is in the hand's axes: x across,
    y the way the fingers close, z out of the hand, origin between the fingertips."""

    def __init__(self, catalogue, scale=0.4):
        self.scale, self.parts = scale, {}
        box = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 16, endpoint=False), np.radians((-45, 0, 45)))
        ball = np.c_[(np.cos(v) * np.cos(u)).ravel(), (np.cos(v) * np.sin(u)).ravel(), np.sin(v).ravel()]
        th = 0.0025
        for t, (L, wh, wd, lh) in catalogue.items():
            hl = L - lh
            hx = -L / 2 + hl + lh / 2
            p = [box * [hl / 2, wh / 2, th * 1.6] + [-L / 2 + hl / 2, 0, 0]]
            if "spoon" in t:
                p.append(ball * [lh / 2, wd / 2, 0.006] + [hx, 0, 0])
            elif t == "fork":
                p.append(box * [lh * 0.2, wd / 2, th] + [hx - lh * 0.3, 0, 0])
                p += [box * [lh * 0.32, wd * 0.08, th] + [hx + lh * 0.18, y * wd / 2, 0] for y in (-0.75, -0.25, 0.25, 0.75)]
            else:
                p.append(box * [lh / 2, wd / 2, th] + [hx, 0, 0])
            self.parts[t] = (L, p)
        self.cat = catalogue

    def _mask(self, points):
        """Convex parts, each (n, 3), filled in."""
        import cv2

        m = np.zeros(self.size, np.uint8)
        for q in points:
            c = (q - self.f.pos) @ self.f.R
            c = c[c[:, 2] > 0.01]
            if len(c) > 2:
                uv = np.clip(((self.f.f * c[:, :2] / c[:, 2:] + self.mid) * self.scale), -4000, 4000)
                cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        return m

    def look(self, frames, fingers):
        """frames: pictures from different places, the camera's pose in the hand's axes the same in all and
        put right with calibrate(). fingers: the triangles (n, 3, 3) of both fingers as they are now."""
        import cv2

        self.f = f = frames[0]
        h, w = f.rgb.shape[:2]
        self.size, self.mid = (round(h * self.scale), round(w * self.scale)), np.array([w / 2, h / 2])
        on = still_edges([q.rgb for q in frames])
        v, u = np.nonzero(on)
        small = np.zeros(self.size, np.uint8)
        small[np.minimum((v * self.scale).astype(int), self.size[0] - 1), np.minimum((u * self.scale).astype(int), self.size[1] - 1)] = 1
        hand = cv2.dilate(self._mask(fingers), np.ones((7, 7)))
        self.free = hand == 0
        self.dt = cv2.distanceTransform(1 - small, cv2.DIST_L2, 3)
        # only where a piece can be: a cone below the fingertips and what sticks up between them
        at = [np.array([x, y, z]) for x in (-0.15, 0.15) for y in (-0.028, 0.028) for z in (0.17,)] + \
             [np.array([x, y, z]) for x in (-0.05, 0.05) for y in (-0.028, 0.028) for z in (-0.04,)]
        room = self._mask([np.array(at)])
        self.edge = (small > 0) & self.free & (room > 0)
        self.n = max(self.edge.sum(), 1)

    def score(self, t, pos, R, s=1.5):
        """How much of the outline lies on still edges, plus how many of the still edges it explains."""
        import cv2

        m = self._mask([pos + q @ R.T for q in self.parts[t][1]])
        line = (cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & (m > 0)
        line[[0, -1]] = line[:, [0, -1]] = False
        line &= self.free
        n = line.sum()
        if n < 40:
            return 0.0
        a = np.exp(-(self.dt[line] / s) ** 2).mean()
        b = (self.edge & (cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0)).sum() / self.n
        return float(a + b)

    def width(self, t, pos, R):
        """How far apart the fingers would be, closed on it."""
        L, wh, wd, lh = self.cat[t]
        ax = R[:, 0]
        at = -(pos @ ax) + np.linspace(-0.007, 0.007, 5) - (L / 2 - lh)  # the fingertips reach 7 mm either way
        k = at > 0  # by the head
        r = np.sqrt(np.clip(1 - ((at - lh / 2) / (lh / 2)) ** 2, 0.05, 1)) if "spoon" in t else 1.0
        w = np.where(k, wd * r, wh) / 2 * abs(R[1, 1])
        th = np.where(k, (0.00625 if "spoon" in t else 0.0025) * r, 0.004) * abs(R[1, 2])
        return 2 * (np.hypot(w, th) if "spoon" in t else w + th).max()

    def pose(self, t, q, end):
        """q: lean (rad), upper end above the fingertips (m), roll (rad), across (m), along the fingers' way (m)."""
        a, up, w, x, y = q
        down, side = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
        ax = end * down
        n = np.cos(w) * np.array([0, 1.0, 0]) + np.sin(w) * side
        return down * (self.parts[t][0] / 2 - up) + side * x + [0, y, 0], np.stack([ax, n, np.cross(ax, n)], 1)

    def fit(self, t, pos, R, gap, s=2.0):
        off = (self.width(t, pos, R) - gap) / 0.002 if gap else 0.0
        return self.score(t, pos, R, s) - 0.3 * min(off * off, 2.0)

    def find(self, upper, gap=None, types=None, best=4):
        """The best pose of every type, surest first. upper: about how far the piece's upper end is above
        the fingertips. gap: how far apart the fingers stand, as the motor tells."""
        from scipy.optimize import minimize

        out = []
        for t in types or self.parts:
            tried = []
            for end in (1, -1):  # 1: held by the handle, the head hangs
                for a in np.radians(np.arange(-48, 49, 6)):
                    for up in upper + np.array([-0.010, 0.0, 0.010]):
                        for w in np.radians(np.arange(0, 180, 30)):
                            q = (a, up, w, 0.0, 0.0)
                            tried.append((self.fit(t, *self.pose(t, q, end), gap, 3.0), end, q))
            tried.sort(key=lambda r: -r[0])
            first = []
            for r in tried:
                if len(first) < best and not any(r[1] == k[1] and abs(r[2][0] - k[2][0]) < 0.15 and abs(np.sin(r[2][2] - k[2][2])) < 0.6 for k in first):
                    first.append(r)
            k = np.array([0.05, 0.005, 0.2, 0.002, 0.001])
            top = None
            for _, end, q in first:
                cost = lambda z: -self.fit(t, *self.pose(t, np.array(q) + z * k, end), gap) + 0.02 * max(0.0, abs(z[3]) - 2.5) + 0.02 * max(0.0, abs(z[4]) - 1.5)  # noqa: E731
                r = minimize(cost, np.zeros(5), method="Nelder-Mead", options=dict(maxfev=160, initial_simplex=np.r_[np.zeros((1, 5)), np.eye(5)]))
                if top is None or -r.fun > top.score:
                    top = InHand(t, *self.pose(t, np.array(q) + r.x * k, end), -float(r.fun))
            out.append(top)
        return sorted(out, key=lambda o: -o.score)
