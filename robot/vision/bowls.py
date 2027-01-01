"""Finding bowls that lie any way round in a dishwasher rack, from pictures by the head camera.

racks.py slides outlines over the rack for dishes that stand the way they should. A bowl put in carelessly can lean
any way, so here the shape is fitted in space instead. The pictures are first lined up on the rack's own wires. What
depth sees in the rack and isn't a wire is taken to be dishes. A bowl's turned shape is fitted to those points from many
starting attitudes, then fitted again to its outline and its rim and foot in all pictures at once, because edges place a thing
better than depth does. Known beforehand: the bowl's shape, the rack's shape and how far the rack is out.
A bowl is round, so the way it is turned about its own axis stays open.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .leaning import BINS, FAR, _rot, _View
from .racks import line_up

NEAR = 0.012  # m: points this close to a wire or wall of the rack are left out
DISPARITY = 0.002  # 1/m, 1 sigma: how far all depth readings may be off together (two cameras 12 cm apart turned 0.014 degrees against each other)


@dataclass
class Found:
    pos: np.ndarray  # world, body origin: the middle of the underside
    R: np.ndarray  # its z axis points out of the opening
    edges: float  # share of its outline that lies on an edge in the pictures, 0 to 1
    seen: float  # share of its visible outside where depth sees it
    past: float  # share where the view goes at least 5 cm past
    points: int  # depth readings on it


def _axis(R0, a):
    return R0 @ _rot(np.array([a[0], a[1], 0.0]))


def depth_off(frame, map_depth):
    """How far the depth is off on what the map knows, and on how many pixels: 1/m, because two cameras that have turned a
    little against each other are off by the same number of pixels everywhere."""
    ok = ndimage.binary_erosion(map_depth > 0, iterations=12) & (frame.depth > 0)
    ok[::2] = False
    if ok.sum() < 3000:
        return 0.0, 0
    e = 1 / frame.depth[ok] - 1 / map_depth[ok]
    e = e[np.abs(e) < 0.03]
    return (float(np.median(e)), len(e)) if len(e) > 2000 else (0.0, 0)


def right_depth(frame, off):
    z = frame.depth
    return replace(frame, depth=np.where(z > 0, 1 / np.maximum(1 / np.maximum(z, 1e-3) - off, 1e-3), 0.0))


def sphere(n):
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    s = np.sqrt(1 - z * z)
    return np.c_[s * np.cos(a), s * np.sin(a), z]


def _frame(n):
    """A rotation whose z axis is n."""
    x = np.cross([0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0, 0], n)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n], 1)


def _in_picture(f, uv, least=40) -> bool:
    """Is at least a strip of `least` pixels of what lies at uv in the picture?"""
    h, w = f.rgb.shape[:2]
    return bool((np.minimum(uv.max(0), [w, h]) - np.maximum(uv.min(0), 0) >= least).all())


class BowlFinder:
    def __init__(self, mask, height):
        """mask: the bowl cut through its axis, (radius, height) in 1 mm cells, True where there is material."""
        self.h = height
        self.doubted = []  # (position, rotation) of finds that turned out to be no good when reached for: others go before them
        pad = 80
        both = np.pad(np.vstack([mask[::-1], mask]), pad)
        d = ndimage.distance_transform_edt(~both) - ndimage.distance_transform_edt(both)
        self.sdf = (d[len(mask) + pad:] / 1000).astype(np.float32)  # from the axis outwards
        self.pad = pad
        k = np.nonzero(mask.any(0))[0]
        ro = np.array([np.nonzero(mask[:, j])[0].max() + 1 for j in k]) / 1000
        self.z, self.ro = (k + 0.5) / 1000, ro
        self.size = float(ro.max())
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        self.e = np.c_[np.cos(a), np.sin(a), 0 * a]
        pick = np.unique(np.linspace(0, len(k) - 1, 14).astype(int))
        self.rings = [self.e * ro[j] + [0, 0, self.z[j]] for j in pick]  # the outside
        self.rim = self.e * ro[-1] + [0, 0, height]
        low = ro[self.z < 0.006].max()
        self.foot = self.e * low
        slope = np.gradient(ndimage.gaussian_filter1d(ro, 2), self.z)
        N = [self.e - [0, 0, slope[j]] for j in pick]
        self.skin, N = np.concatenate(self.rings), np.concatenate(N)
        self.skin_n = N / np.linalg.norm(N, axis=1, keepdims=True)

    # ------------------------------------------------------------------ the bowl against points in space
    def off(self, X, mid, R):
        """Signed distance of points (n, 3) from the bowl whose middle is at mid."""
        q = (X - mid) @ R
        r, z = np.hypot(q[:, 0], q[:, 1]) * 1000 - 0.5, (q[:, 2] + self.h / 2) * 1000 - 0.5 + self.pad
        return ndimage.map_coordinates(self.sdf, [r, z], order=1, mode="nearest")

    def _fit(self, X, mid, R0, steps=((0.02, 15), (0.008, 15))):
        z = np.zeros(5)
        for s, n in steps:
            def res(z):
                d = self.off(X, mid + z[:3], _axis(R0, z[3:] * 10)) / s
                return np.sqrt(1 - np.exp(-d * d))

            z = self._lsq(res, z, n)
        return mid + z[:3], _axis(R0, z[3:] * 10), float((res(z) ** 2).mean())

    @staticmethod
    def _lsq(res, z, n):
        def jac(z):
            f = res(z)
            return np.stack([(res(z + e) - f) / 3e-4 for e in np.eye(len(z)) * 3e-4], 1)

        return least_squares(res, z, jac=jac, max_nfev=n).x

    # ------------------------------------------------------------------ the bowl against edges in the pictures
    def outline(self, f, mid, R, n=150):
        """Points, directions and weights of what would show as an edge: the outline, and the rim or the foot, whichever faces the camera."""
        import cv2

        o = mid - R @ [0, 0, self.h / 2]
        out = []

        def add(uv, w):
            step = np.roll(uv, -1, 0) - uv
            long = np.sqrt((step * step).sum(1)) + 1e-9
            end = np.cumsum(long)
            m = (np.arange(n) + 0.5) / n * end[-1]
            k = np.searchsorted(end, m)
            way = (step / long[:, None])[k]
            c = np.empty((n, 5))
            c[:, :2] = uv[k] + way * (m - end[k] + long[k])[:, None]
            c[:, 2:4], c[:, 4] = way, w / n
            out.append(c)

        uv = f.project(np.concatenate([self.skin, self.rim]) @ R.T + o)
        add(cv2.convexHull(uv.astype(np.float32))[:, 0].astype(float), 1.0)
        eye = (f.pos - o) @ R
        if eye[2] > self.h:
            add(f.project(self.rim @ R.T + o), 0.7)
        else:
            add(f.project(self.foot @ R.T + o), 0.4 * (eye[2] < 0))
        return np.concatenate(out)

    @staticmethod
    def _edge_off(v, c):
        u, w = c[:, 0] - v.o[0], c[:, 1] - v.o[1]
        b = np.round((np.arctan2(c[:, 3], c[:, 2]) % np.pi) / np.pi * BINS).astype(int) % BINS
        H, W = v.dt.shape[1:]
        d = ndimage.map_coordinates(v.dt, [b, np.clip(w, 0, H - 1), np.clip(u, 0, W - 1)], order=1, mode="nearest")
        return np.where((u < 0) | (w < 0) | (u > W - 1) | (w > H - 1), FAR, np.minimum(d, FAR))

    def edges(self, views, mid, R, s=2.5):
        t = [self.outline(v.f, mid, R) for v in views]
        return float(np.mean([(np.exp(-(self._edge_off(v, c) / s) ** 2) * c[:, 4]).sum() / c[:, 4].sum() for v, c in zip(views, t)]))

    def _polish(self, views, clouds, mid, R0, steps=(6.0, 3.0, 2.0), fine=150):
        """Both together. clouds: (points, where the camera was) per picture. Also returns how far off all depth is (1/m)."""
        near = []
        for X, eye in clouds:
            X = X[np.linalg.norm(X - mid, axis=1) < self.size + 0.04]
            X = X[np.abs(self.off(X, mid, R0)) < 0.015]
            X = X[:: len(X) // 400 + 1]
            d = np.linalg.norm(X - eye, axis=1)
            near.append((X, (X - eye) / np.maximum(d, 1e-9)[:, None], d * d))

        n = max(sum(len(X) for X, *_ in near), 1)

        def res(z, s):
            p, R = mid + z[:3], _axis(R0, z[3:5] * 10)
            out = [z[5:] * 10]
            for v, (X, ray, d2) in zip(views, near):
                c = self.outline(v.f, p, R, fine)
                d = self._edge_off(v, c) / s
                out.append(np.sqrt((1 - np.exp(-d * d)) * c[:, 4] * 100))
                if len(X):  # all readings may be too far or too near together
                    d = self.off(X + ray * (d2 * z[5] * 10 * DISPARITY)[:, None], p, R) / 0.006
                    out.append(np.sqrt((1 - np.exp(-d * d)) * 60 / n * len(views)))
            return np.concatenate(out)

        z = np.zeros(6)
        for s in steps:
            z = self._lsq(lambda q, s=s: res(q, s), z, 12)
        return mid + z[:3], _axis(R0, z[3:5] * 10), z[5] * 10 * DISPARITY

    def _sight(self, views, mid, R, far=0.0):
        """(share seen there, share the view goes past, readings) over the outside that faces each camera."""
        o = mid - R @ [0, 0, self.h / 2]
        p, n = self.skin @ R.T + o, self.skin_n @ R.T
        D = []
        for v in views:
            to = v.f.pos - p
            q = p[(n * to).sum(1) > 0.3 * np.linalg.norm(to, axis=1)]
            uv = np.round(v.f.project(q)).astype(int)
            h, w = v.f.depth.shape
            ok = (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
            z = v.f.depth[uv[ok, 1], uv[ok, 0]]
            z = z + far * z * z * (z > 0)
            D.append((z - (q[ok] - v.f.pos) @ v.f.R[:, 2])[z > 0])
        D = np.concatenate(D)
        return (float(np.mean(np.abs(D) < 0.02)), float(np.mean(D > 0.05)), len(D)) if len(D) else (0.0, 0.0, 0)

    # ------------------------------------------------------------------ searching
    def _look(self, frames, rack, half, lines, skip, fixed, known=None):
        """The pictures lined up, and what depth sees in the rack that isn't a wire."""
        o, Ro = rack
        box = np.array([[a * half[0], b * half[1], z] for a in (-1, 1) for b in (-1, 1) for z in (0.0, 0.28)])
        views = []
        for f in frames:
            uv = f.project(box @ Ro.T + o)
            views.append(_View(f, (*(uv.min(0) - 20), *(uv.max(0) + 20))))
        if lines and not fixed:
            self.fix = line_up(views, lines, rack)
        if known:
            off, n = zip(*(depth_off(v.f, known(v.f)) for v in views))
            self.depth_off = float(np.average(off, weights=n)) if sum(n) else 0.0
            for v in views:
                v.f = right_depth(v.f, self.depth_off)
        wires = np.concatenate([np.full((1, 3), 9.0)] + [a + np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.004)))[:, None] * (b - a) for a, b, *_ in lines])
        wires = cKDTree(wires)
        clouds = []
        for v in views:
            x0, y0 = v.o
            H, W = v.dt.shape[1:]
            on = np.zeros(v.f.depth.shape, bool)
            on[y0:y0 + H:2, x0:x0 + W:2] = True
            X = v.f.points(on)
            q = (X - o) @ Ro
            ok = (np.abs(q[:, :2]) < np.array(half)).all(1) & (q[:, 2] > 0.01) & (q[:, 2] < 0.30)
            for a, b in skip:
                ok &= ~((q > a) & (q < b)).all(1)
            X, q = X[ok], q[ok]
            clouds.append((X[wires.query(q)[0] > NEAR], v.f.pos))
        self.views, self.clouds = views, clouds

    def again(self, frames, pos, R, turns=(np.eye(3),), bodies=()) -> Found | None:
        """Where a bowl is that is roughly at (pos, R), for example in the hand: fitted from there, and from there turned by each of
        `turns` (rotations, about its middle). The frames are taken as they are. bodies: points on things near it that are not it (the fingers), left out."""
        mid = pos + R @ [0, 0, self.h / 2]
        near = self.size + 0.06
        views, clouds = [], []
        for f in frames:
            uv = f.project(mid + near * np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]))
            if not _in_picture(f, uv):  # a bowl in a hand that the camera doesn't see
                continue
            v = _View(f, (*(uv.min(0) - 20), *(uv.max(0) + 20)))
            on = np.zeros(f.depth.shape, bool)
            H, W = v.dt.shape[1:]
            on[v.o[1]:v.o[1] + H:2, v.o[0]:v.o[0] + W:2] = True
            X = f.points(on)
            X = X[np.linalg.norm(X - mid, axis=1) < near]
            if len(bodies) and len(X):
                X = X[cKDTree(bodies).query(X)[0] > NEAR]
            views.append(v)
            clouds.append((X, f.pos))
        self.views, self.clouds = views, clouds
        if not views:
            return None
        f = self._judge([self._polish(views, clouds, mid, T @ R) for T in turns])
        return f if f.edges > 0.5 else None

    def level(self, frames, z, xs, ys, step=0.01) -> Found | None:
        """The bowl that stands level, either way up, on a surface at height z, within xs and ys (from, to). That leaves so few ways
        that its outline alone will do: on an open bowl's dark wall the depth is often wrong. The frames are taken as they are."""
        box = np.array([[x, y, h] for x in xs for y in ys for h in (z, z + self.h)])
        views = []
        for f in frames:
            uv = f.project(box)
            if _in_picture(f, uv):
                views.append(_View(f, (*(uv.min(0) - 60), *(uv.max(0) + 60))))
        self.views = views
        if not views:
            return None
        mid = lambda q: np.array([q[0], q[1], z + self.h / 2])  # noqa: E731
        both = [np.diag([1.0, u, u]) for u in (1.0, -1.0)]

        def off(q, R, s, n=150):
            out = []
            for v in views:
                c = self.outline(v.f, mid(q), R, n)
                out.append(np.sqrt((1 - np.exp(-(self._edge_off(v, c) / s) ** 2)) * c[:, 4]))
            return np.concatenate(out)

        grid = [(float((off((x, y), R, 9.0, 40) ** 2).sum()), x, y, k) for k, R in enumerate(both)
                for x in np.arange(*xs, step) for y in np.arange(*ys, step)]
        grid.sort()
        best = []
        for k in (0, 1):
            tried = []
            for c, x, y, i in grid:
                if i == k and all(np.hypot(x - a, y - b) > 0.025 for a, b in tried):
                    tried.append((x, y))
                if len(tried) == 4:
                    break
            for q in tried:
                q = np.array(q)
                for s in (9.0, 4.0, 2.0):
                    q = q + self._lsq(lambda e, s=s, q=q: off(q + e, both[k], s), np.zeros(2), 12)
                best.append((self.edges(views, mid(q), both[k]), q, both[k]))
        e, q, R = max(best, key=lambda b: b[0])
        seen, past, n = self._sight(views, mid(q), R)
        return Found(mid(q) - R @ [0, 0, self.h / 2], R, e, seen, past, n) if e > 0.6 else None

    def find(self, frames, rack, half, lines, most=6, skip=(), fixed=False, known=None, seen=()) -> list[Found]:
        """Bowls in the rack at `rack` = (position, rotation) that reaches `half` = (x, y) from its middle. lines: racks.rack_lines.
        seen: (position, rotation) of bowls seen earlier, looked for there first. most: no more than this many.
        skip: (low corner, high corner) of boxes in the rack that hold something else, such as the cutlery basket.
        fixed: the frames are lined up already. known(frame): the depth (m, 0 = don't know) that the map says such a picture should have on
        the furniture, by which the cameras' depth is put right."""
        self._look(frames, rack, half, lines, skip, fixed, known)
        views, clouds = self.views, self.clouds
        self.tried = []
        left, got = np.concatenate([X for X, _ in clouds]), []
        eye = np.mean([v.f.pos for v in views], 0)
        stale = []
        for pos, R in seen:
            f = self._judge([self._polish(views, clouds, pos + R @ [0, 0, self.h / 2], R)])
            self.tried.append(f)
            if self.there(f) and np.linalg.norm(f.pos - pos) < 0.03:
                got.append(f)
                left = left[self.off(left, f.pos + f.R @ [0, 0, self.h / 2], f.R) > 0.035]
        for _ in range(3 * most):
            if len(left) < 150 or len(got) >= most or len(stale) >= 9:
                break
            t = cKDTree(left)
            some = left[:: len(left) // 800 + 1]
            n = np.array([len(k) for k in t.query_ball_point(some, 0.05)], float)
            if stale:
                n[(np.linalg.norm(some[:, None] - [p for p, _ in stale], axis=2) < [r for _, r in stale]).any(1)] = 0
            if n.max() < 120:
                break
            at = some[n.argmax()]
            best = self._start(left, at, eye)
            # nothing like a bowl there: leave its surroundings out too. Otherwise it may be a bowl begun at the wrong end
            near = 0.03 if self.like > 0.6 else 0.08
            if best is None:
                stale.append((at, near))
                continue
            f = self._judge(best)
            self.tried.append(f)
            mid = f.pos + f.R @ [0, 0, self.h / 2]
            if not self.there(f) or any(np.linalg.norm(mid - g.pos - g.R @ [0, 0, self.h / 2]) < 0.04 for g in got):
                stale.append((at, near))
                continue
            got.append(f)
            left = left[self.off(left, mid, f.R) > 0.035]
        return got

    def _start(self, left, at, eye):
        """The best few fits to the points round `at`, each then fitted to the edges too."""
        ray = (at - eye) / np.linalg.norm(at - eye)
        fits = []
        for wide, back in ((2.0, 0.03), (1.2, 0.05), (1.2, 0.0)):  # a neighbour's points can lead astray, and so can too few
            X = left[np.linalg.norm(left - at, axis=1) < wide * self.size]
            X = X[:: len(X) // 500 + 1]
            few = X[:: len(X) // 160 + 1]
            rough = []
            for n in sphere(40):
                p, R, cost = self._fit(few, at + back * ray, _frame(n), ((0.02, 10),))
                if all(np.linalg.norm(p - q[1]) > 0.012 or R[:, 2] @ q[2][:, 2] < 0.97 for q in rough):
                    rough.append((cost, p, R))
            rough.sort(key=lambda k: k[0])
            for _, p, R in rough[:12]:
                p, R, _ = self._fit(X, p, R, ((0.008, 10),))
                fits.append((np.exp(-(self.off(X, p, R) / 0.006) ** 2).mean() + self.edges(self.views, p, R, 8.0), p, R))
        fits.sort(key=lambda k: -k[0])
        some = []
        for k in fits:
            if all(np.linalg.norm(k[1] - j[1]) > 0.015 or k[2][:, 2] @ j[2][:, 2] < 0.95 for j in some):
                some.append(k)
        rough = []
        for _, p, R in some[:12]:
            p, R, far = self._polish(self.views, self.clouds, p, R, (6.0,), 50)
            rough.append((self.edges(self.views, p, R, 4.0), p, R))
        rough.sort(key=lambda k: -k[0])
        self.like = rough[0][0] if rough else 0.0
        if self.like < 0.5:
            return None
        return [self._polish(self.views, self.clouds, p, R) for _, p, R in rough[:3]]

    def _judge(self, fits) -> Found:
        out = []
        for p, R, far in fits:
            e = self.edges(self.views, p, R)
            seen, past, n = self._sight(self.views, p, R, far)
            out.append(Found(p - R @ [0, 0, self.h / 2], R, e, seen, past, n))
        def good(f):
            doubt = any(np.linalg.norm(f.pos - p) < 0.02 and f.R[:, 2] @ R[:, 2] > 0.94 for p, R in self.doubted)
            return f.edges + 0.2 * (f.seen - f.past) - 0.06 * doubt

        return max(out, key=good)

    @staticmethod
    def there(f: Found) -> bool:
        return f.edges > 0.55 and f.past < 0.3 and f.seen > 0.3 and f.points > 200
