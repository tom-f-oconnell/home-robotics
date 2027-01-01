"""Find cutlery that leans in a basket, from several pictures by one camera that moves.

locate.py needs a thing that lies or stands on a flat surface; in a basket nothing does. Here
every piece may be turned any way. The shapes are known (measured beforehand), and a pose is
right if the edges of the shape fall on edges in all the pictures:

1. straight lines in the pictures, matched between two of them, give straight lines in space;
2. each may be a long edge of a handle: try every kind of piece, either end up, every roll;
3. score how much of the shape's edges have a picture edge beside them in the same direction,
   polish the best, and keep those that don't overlap.

Input is pictures and where the camera was (Frame); nothing comes from the simulator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

BINS = 12  # edge directions
FAR = 12.0  # px at which an edge no longer counts


@dataclass
class Leaning:
    type: str
    pos: np.ndarray  # middle of the piece
    R: np.ndarray  # x handle to head, z normal of the flat face
    score: float  # 0 to 1: share of its edges seen, averaged over the pictures
    scores: dict  # best score of every type at this place
    outline: float = 0.0  # how well the outline SlimSAM draws there agrees, 0 to 1
    named: float = 0.0  # the detector's score for this name here
    margin: float = 0.0  # how much surer than the next best type

    @property
    def sure(self):
        return self.score + self.outline + 0.5 * min(self.margin, 0.2) + self.named


def wire(t, dims):
    """A piece as edges: (points (n, 3), directions (n, 3), outward normals of the two faces
    that meet there (n, 2, 3)). dims = length, handle width, head width, head length."""
    L, wh, wd, lh = dims
    th = 0.0025
    hl = L - lh
    pts, dirs, nor = [], [], []

    def box(c, h, step=0.004, sides=(0, 1, 2)):
        for ax in sides:
            a, b = [k for k in range(3) if k != ax]
            n = max(2, int(2 * h[ax] / step))
            for sa in (-1, 1):
                for sb in (-1, 1):
                    p = np.tile(np.array(c, float), (n, 1))
                    p[:, ax] += np.linspace(-h[ax], h[ax], n)
                    p[:, a] += sa * h[a]
                    p[:, b] += sb * h[b]
                    e = np.zeros((n, 2, 3))
                    e[:, 0, a], e[:, 1, b] = sa, sb
                    pts.append(p), dirs.append(np.tile(np.eye(3)[ax], (n, 1))), nor.append(e)

    box((-L / 2 + hl / 2, 0, 0), (hl / 2, wh / 2, th * 1.6))
    hx = -L / 2 + hl + lh / 2
    if t in ("spoon", "teaspoon"):
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        p = np.c_[hx + lh / 2 * np.cos(a), wd / 2 * np.sin(a), 0 * a]
        pts.append(p), dirs.append(np.c_[-lh / 2 * np.sin(a), wd / 2 * np.cos(a), 0 * a])
        e = np.zeros((len(a), 2, 3))
        e[:, 0, 2], e[:, 1, 2] = 1, -1  # a rim: seen from everywhere
        nor.append(e)
    elif t == "fork":
        box((hx - lh * 0.3, 0, 0), (lh * 0.2, wd / 2, th))
        for y in (-0.75, -0.25, 0.25, 0.75):
            box((hx + lh * 0.18, y * wd / 2, 0), (lh * 0.32, wd * 0.08, th), sides=(0,))
    else:
        box((hx, 0, 0), (lh / 2, wd / 2, th))
    d = np.concatenate(dirs)
    return np.concatenate(pts), d / np.linalg.norm(d, axis=1, keepdims=True), np.concatenate(nor)


class _View:
    """One picture: straight lines, and for each edge direction the distance to the nearest edge."""

    def __init__(self, frame, region):
        import cv2

        self.f = frame
        h, w = frame.rgb.shape[:2]
        x0, y0, x1, y1 = (int(v) for v in (max(region[0], 0), max(region[1], 0), min(region[2], w), min(region[3], h)))
        self.o = np.array([x0, y0])
        g = cv2.cvtColor(frame.rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        g = cv2.createCLAHE(3.0, (6, 6)).apply(cv2.GaussianBlur(g, (0, 0), 1.0))
        gx, gy = cv2.Sobel(g, cv2.CV_16S, 1, 0), cv2.Sobel(g, cv2.CV_16S, 0, 1)
        on = cv2.Canny(gx, gy, 60, 150, L2gradient=True) > 0
        ang = (np.arctan2(gy, gx) + np.pi / 2) % np.pi  # along the edge
        k = np.round(ang / np.pi * BINS).astype(int) % BINS
        self.dt = np.stack([cv2.distanceTransform((~(on & (((k - b) % BINS <= 1) | ((b - k) % BINS <= 1)))).astype(np.uint8),
                                                  cv2.DIST_L2, 3) for b in range(BINS)])
        seg = cv2.createLineSegmentDetector().detect(g)[0]
        seg = np.zeros((0, 4)) if seg is None else seg.reshape(-1, 4).astype(float)
        seg = seg[np.hypot(*(seg[:, 2:] - seg[:, :2]).T) > 28] + [x0, y0, x0, y0]
        self.seg = seg
        self.emb = None
        self.wide = None  # a larger view whose outlines to use instead. Not self: a loop would keep 20 MB a view alive

    def off(self, p, dirs):
        """Distance in px from each projected edge point (..., 3) to a like edge."""
        c = (p - self.f.pos) @ self.f.R
        e = dirs @ self.f.R
        z = np.maximum(c[..., 2], 1e-3)
        h, w = self.f.rgb.shape[:2]
        u = self.f.f * c[..., 0] / z + w / 2 - 0.5 - self.o[0]
        v = self.f.f * c[..., 1] / z + h / 2 - 0.5 - self.o[1]
        du, dv = e[..., 0] * z - c[..., 0] * e[..., 2], e[..., 1] * z - c[..., 1] * e[..., 2]
        b = np.round((np.arctan2(dv, du) % np.pi) / np.pi * BINS).astype(int) % BINS
        H, W = self.dt.shape[1:]
        i, j = np.floor(np.clip(v, 0, H - 1.001)).astype(int), np.floor(np.clip(u, 0, W - 1.001)).astype(int)
        a, q = np.clip(v, 0, H - 1.001) - i, np.clip(u, 0, W - 1.001) - j
        t = self.dt
        r = (t[b, i, j] * (1 - a) * (1 - q) + t[b, i + 1, j] * a * (1 - q)
             + t[b, i, j + 1] * (1 - a) * q + t[b, i + 1, j + 1] * a * q)
        out = (u < 0) | (v < 0) | (u >= W - 1) | (v >= H - 1)
        return np.where(out, FAR, np.minimum(r, FAR))


def _rot(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class LeaningFinder:
    def __init__(self, catalogue: dict):
        """catalogue: type -> (length, handle width, head width, head length) in metres."""
        self.cat, self.log = catalogue, False
        self.wires = {t: wire(t, v) for t, v in catalogue.items()}

    def silhouette(self, frame, t, pos, R):
        """The outline filled in, as an image-sized mask."""
        import cv2

        L, wh, wd, lh = self.cat[t]
        hl, th = L - lh, 0.0025
        hx = -L / 2 + hl + lh / 2
        m = np.zeros(frame.rgb.shape[:2], np.uint8)
        boxes = [((-L / 2 + hl / 2, 0, 0), (hl / 2, wh / 2, th * 1.6))]
        if t in ("spoon", "teaspoon"):
            a = np.linspace(0, 2 * np.pi, 24)
            blobs = [np.c_[hx + lh / 2 * np.cos(a), wd / 2 * np.sin(a), 0 * a]]
        else:
            blobs = []
            boxes.append(((hx, 0, 0), (lh / 2, wd / 2, th)))
        for c, h in boxes:
            blobs.append(np.array(c) + np.array(h) * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]))
        for b in blobs:
            hull = cv2.convexHull(frame.project(pos + b @ R.T).astype(np.float32))
            cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
        return m > 0

    def outlined(self, views, t, pos, R):
        """Does SlimSAM, pointed at the middle of the piece, draw the same outline? Overlap (IoU) per picture."""
        import cv2
        from . import detector

        L, wh, _, lh = self.cat[t]
        hl, up = L - lh, np.sign(R[2, 0])
        out = []
        for v in (v.wide or v for v in views):
            if v.emb is None:
                h, w = v.dt.shape[1:]
                x0, y0 = v.o
                v.s = 1024 / max(h, w)
                im = cv2.resize(v.f.rgb[y0:y0 + h, x0:x0 + w], (round(w * v.s), round(h * v.s)), interpolation=cv2.INTER_CUBIC)
                x = np.zeros((1, 3, 1024, 1024), np.float32)
                x[0, :, :im.shape[0], :im.shape[1]] = ((im - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]).transpose(2, 0, 1)
                v.emb = detector._run(detector._sam()[0], dict(pixel_values=x))
            mine = self.silhouette(v.f, t, pos, R)[v.o[1]:v.o[1] + v.dt.shape[1], v.o[0]:v.o[0] + v.dt.shape[2]]
            # on it: along the handle; off it: beside the handle and past its upper end
            at = lambda x, y: pos + R @ np.array([x, y, 0.0])  # noqa: E731
            side = R.T @ np.cross(R[:, 0], v.f.pos - pos)
            side = side / np.linalg.norm(side) * (wh / 2 + 0.007)
            xs = -L / 2 + hl * np.array([0.2, 0.5, 0.8])
            on = [at(x, 0) for x in xs]
            offp = [pos + R @ (np.array([x, 0, 0]) + q * side) for x in xs[::2] for q in (-1, 1)] + [at(up * (L / 2 + 0.01), 0)]
            uv = (v.f.project(np.array(on + offp)) - v.o) * v.s
            r = detector._run(detector._sam()[1], dict(input_points=uv[None, None].astype(np.float32),
                              input_labels=np.array([[[1] * len(on) + [0] * len(offp)]], np.int64), **v.emb))
            best = 0.0
            small = cv2.resize(mine.astype(np.float32), None, fx=v.s / 4, fy=v.s / 4, interpolation=cv2.INTER_AREA) > 0.5
            for low in r["pred_masks"][0, 0]:
                a = low[:small.shape[0], :small.shape[1]] > 0
                b = small[:a.shape[0], :a.shape[1]]
                best = max(best, (a & b).sum() / max((a | b).sum(), 1))
            out.append(best)
        return out

    def _residual(self, views, t, pos, R, thin=1, see=True):
        """(px off per edge point, does it face the camera), one row per view. pos (n, 3), R (n, 3, 3)."""
        P, D, N = (a[::thin] for a in self.wires[t])
        p = pos[:, None] + np.einsum("nij,kj->nki", R, P)
        e = np.einsum("nij,kj->nki", R, D)
        if not see:
            return [v.off(p, e) for v in views]
        nn = np.einsum("nij,kfj->nkfi", R, N)
        out = []
        for v in views:
            faces = (np.einsum("nkfi,nki->nkf", nn, v.f.pos - p) > 0).any(2)
            out.append((v.off(p, e), faces))
        return out

    def score(self, views, t, pos, R, thin=1, s=2.0):
        r = [((np.exp(-(o / s) ** 2) * see).sum(1) / np.maximum(see.sum(1), 1)) for o, see in
             self._residual(views, t, pos, R, thin)]
        return np.mean(r, 0)

    def _polish(self, views, t, pos, R, rounds=2, thin=1):
        from scipy.optimize import least_squares

        for _ in range(rounds):
            see = [q[1][0] for q in self._residual(views, t, pos[None], R[None], thin)]

            def f(qs):
                Rq = np.stack([R @ _rot(q[3:] * 10) for q in qs])  # 1 mm counts like 0.6 degrees
                rs = self._residual(views, t, pos + qs[:, :3], Rq, thin, see=False)
                return np.concatenate([np.sqrt(1 - np.exp(-(o / 3.0) ** 2))[:, s] for o, s in zip(rs, see)], 1)

            step = np.concatenate([np.eye(6), -np.eye(6)]) * 5e-4

            def jac(q):
                r = f(q + step)
                return (r[:6] - r[6:]).T / 1e-3

            q = least_squares(lambda q: f(q[None])[0], np.zeros(6), jac=jac, x_scale=1e-3, max_nfev=15).x
            pos, R = pos + q[:3], R @ _rot(q[3:] * 10)
        return pos, R

    def _lines(self, views, lo, hi):
        """Straight lines in space from pairs of pictures: (upper end, direction down, length)."""
        out = []
        for a in range(len(views)):
            for b in range(len(views)):
                if a == b:
                    continue
                A, B = views[a], views[b]
                sa, sb = A.seg, B.seg
                if not len(sa) or not len(sb):
                    continue
                r0, r1 = A.f.rays(sa[:, :2]), A.f.rays(sa[:, 2:])
                n = np.cross(B.f.rays(sb[:, :2]), B.f.rays(sb[:, 2:]))
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                k = (B.f.pos - A.f.pos) @ n.T  # (nb,)
                d0, d1 = r0 @ n.T, r1 @ n.T
                with np.errstate(divide="ignore", invalid="ignore"):
                    p0 = A.f.pos + r0[:, None] * (k / d0)[..., None]
                    p1 = A.f.pos + r1[:, None] * (k / d1)[..., None]
                m = np.cross(r0, r1)
                m /= np.linalg.norm(m, axis=1, keepdims=True)
                ok = np.abs(m @ n.T) < np.cos(np.radians(4))  # planes that cross clearly
                for p in (p0, p1):
                    ok &= np.isfinite(p).all(-1) & (p > lo).all(-1) & (p < hi).all(-1)
                i, j = np.nonzero(ok)
                p, q = p0[i, j], p1[i, j]
                # the ends of B's line must be near those of A's
                e0, e1 = B.f.project(p), B.f.project(q)
                g = sb[j]
                u = (g[:, 2:] - g[:, :2]) / np.linalg.norm(g[:, 2:] - g[:, :2], axis=1, keepdims=True)
                s = np.sort(np.c_[((e0 - g[:, :2]) * u).sum(1), ((e1 - g[:, :2]) * u).sum(1)], 1)
                ln = np.linalg.norm(g[:, 2:] - g[:, :2], axis=1)
                both = np.minimum(s[:, 1], ln) - np.maximum(s[:, 0], 0)
                L = np.linalg.norm(p - q, axis=1)
                keep = (both > 0.5 * np.maximum(ln, s[:, 1] - s[:, 0])) & (L > 0.03) & (L < 0.16)
                p, q, L = p[keep], q[keep], L[keep]
                up = p[:, 2] > q[:, 2]
                top, bot = np.where(up[:, None], p, q), np.where(up[:, None], q, p)
                out.append(np.c_[top, (bot - top) / L[:, None], L])
        return np.concatenate(out) if out else np.zeros((0, 7))

    def find(self, frames, lo, hi, n=40, min_score=0.45, stands=None) -> list[Leaning]:
        """Pieces between the corners lo and hi (world), surest first. stands(low, up) says for
        lower ends (n, 3) and directions (n, 3) from there which are possible, e.g. on a basket's floor."""
        t0 = time.time()
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        views = []
        for f in frames:
            c = f.project(corners)
            (x0, y0), (x1, y1) = np.maximum(c.min(0), 0), np.minimum(c.max(0), f.rgb.shape[1::-1])
            if x1 - x0 > 40 and y1 - y0 > 40:  # some of it is in the picture
                views.append(_View(f, (*c.min(0), *c.max(0))))
        self.views = views
        if len(views) < 2:
            return []
        ln = self._lines(views, lo, hi)
        ln = ln[ln[:, 5] < -0.3]  # steeper than 17 degrees
        ln, keep = ln[np.argsort(-ln[:, 6])], []
        for i, q in enumerate(ln):  # the same line from other pairs of pictures
            k = ln[keep]
            if not keep or not ((np.linalg.norm(k[:, :3] - q[:3], axis=1) < 0.004) & (k[:, 3:6] @ q[3:6] > 0.998)).any():
                keep.append(i)
        ln = ln[keep]
        best = []
        for t, (L, wh, _, lh) in self.cat.items():
            hl, th = L - lh, 0.004
            for head_up in (False, True):
                for roll in np.radians(np.arange(0, 180, 30)):
                    for ey, ez in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                        down = ln[:, 3:6]
                        x = -down if head_up else down
                        y = np.cross(np.tile([0, 0, 1.0], (len(x), 1)), x)
                        y /= np.linalg.norm(y, axis=1, keepdims=True)
                        z = np.cross(x, y)
                        y, z = np.cos(roll) * y + np.sin(roll) * z, -np.sin(roll) * y + np.cos(roll) * z
                        R = np.stack([x, y, z], 2)
                        # the line is one long edge of the handle, from its upper end
                        mid = ln[:, :3] + down * hl / 2 - ey * wh / 2 * y - ez * th * z
                        pos = mid + x * (L / 2 - hl / 2)
                        if stands is not None:
                            ok = stands(pos + down * L / 2, -down)
                            pos, R = pos[ok], R[ok]
                        if len(pos):
                            s = self.score(views, t, pos, R, thin=6, s=5.0)
                            for i in np.argsort(-s)[:n]:
                                best.append((s[i], t, pos[i], R[i]))
        best.sort(key=lambda b: -b[0])
        if self.log:
            print('lines', [len(v.seg) for v in views], len(ln), 'kept', len(best), round(time.time() - t0, 1), 's')
        # polish the best few at each place
        done, tried = [], []
        for s, t, pos, R in best:
            ax = R[:, 0]
            near = [q for q in tried if q[0] == t and np.linalg.norm(q[1] - pos) < 0.012 and q[2] @ ax > 0.98
                    and abs(q[3] @ R[:, 2]) > 0.92]
            end = pos + np.sign(ax[2]) * ax * self.cat[t][0] / 2
            crowd = sum(np.linalg.norm(q[4] - end) < 0.02 and abs(q[2] @ ax) > 0.97 for q in tried)
            if near or crowd >= 6 or len(tried) >= 3 * n:
                continue
            tried.append((t, pos, ax, R[:, 2], end))
            p2, R2 = self._polish(views, t, pos, R, rounds=1, thin=3)
            if self.score(views, t, p2[None], R2[None], thin=2)[0] < 0.38:
                continue
            p2, R2 = self._polish(views, t, p2, R2, rounds=1)
            up = np.sign(R2[2, 0]) * R2[:, 0]
            if stands is not None and not stands((p2 - up * self.cat[t][0] / 2)[None], up[None])[0]:
                continue
            done.append((float(self.score(views, t, p2[None], R2[None])[0]), t, p2, R2))
        done.sort(key=lambda b: -b[0])
        if self.log:
            print('polished', len(tried), len(done), round(time.time() - t0, 1), 's')
        out = []
        for s, t, pos, R in done:
            if s < min_score:
                break
            same = next((o for o in out if self._overlap(o, t, pos, R)), None)
            if same:
                same.scores.setdefault(t, s)
                continue
            out.append(Leaning(t, pos, R, s, {t: s}))
        return out

    def again(self, frames, seen, stands=None, reach=0.03, types=None) -> Leaning | None:
        """A closer look at a piece already found (`seen`), which may have slid: its lower end by up
        to half of `reach`, its upper end by `reach`. The best pose of its kind near there, checked
        against the other kinds: it only becomes another kind if that fits much better. None if nothing there looks like a piece."""
        L = self.cat[seen.type][0]
        up = np.sign(seen.R[2, 0]) * seen.R[:, 0]
        low, top = seen.pos - up * L / 2, seen.pos + up * L / 2
        box = np.array([e + [i, j, k] for e in (low, top) for i in (-0.05, 0.05) for j in (-0.05, 0.05) for k in (-0.01, 0.03)])
        self.views = views = []
        for f in frames:
            q, (h, w) = f.project(box), f.rgb.shape[:2]
            (x0, y0), (x1, y1) = np.maximum(q.min(0), 0), np.minimum(q.max(0), (w, h))
            if x1 - x0 > 40 and y1 - y0 > 40:  # some of it is in the picture
                views.append(_View(f, (x0, y0, x1, y1)))
        if len(views) < 2:
            return None
        st = 0.0075
        a, b = np.arange(-reach / 2, reach / 2 + 1e-6, st), np.arange(-reach, reach + 1e-6, st)
        g = np.array([q for q in np.stack(np.meshgrid(a, a, b, b, indexing="ij"), -1).reshape(-1, 4)
                      if np.hypot(*q[:2]) <= reach / 2 + 1e-6 and np.hypot(*q[2:]) <= reach + 1e-6])
        lo = low + np.c_[g[:, :2], 0 * g[:, 0]]
        ax = top + np.c_[g[:, 2:], 0 * g[:, 0]] - lo
        ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        if stands is not None:
            ok = stands(lo, ax)
            g, lo, ax = g[ok], lo[ok], ax[ok]
        if not len(g):
            return None
        end = np.sign(seen.R[2, 0])
        x = ax * end
        y0 = seen.R[:, 1] - (x @ seen.R[:, 1])[:, None] * x  # turned as little as possible
        y0 /= np.linalg.norm(y0, axis=1, keepdims=True)
        z0 = np.cross(x, y0)
        best = []
        far = np.hypot(np.hypot(g[:, 0], g[:, 1]), np.hypot(g[:, 2], g[:, 3])) / reach
        for roll in np.radians((-50, -25, 0, 25, 50)):
            y, z = np.cos(roll) * y0 + np.sin(roll) * z0, -np.sin(roll) * y0 + np.cos(roll) * z0
            R, pos = np.stack([x, y, z], 2), lo + ax * L / 2
            s = self.score(views, seen.type, pos, R, thin=4, s=8.0) - 0.05 * far - 0.02 * abs(roll)
            best += [(s[i], pos[i], R[i]) for i in np.argsort(-s)[:12]]
        best.sort(key=lambda q: -q[0])
        found, tried = [], []
        for _, pos, R in [(0, seen.pos, seen.R)] + best:
            if len(tried) >= 16:
                break
            if any(np.linalg.norm(pos - p) < 0.005 and np.trace(R.T @ Q) > 2.95 for p, Q in tried):
                continue
            tried.append((pos, R))
            p, Q = self._polish(views, seen.type, pos, R, rounds=2, thin=2)
            u = np.sign(Q[2, 0]) * Q[:, 0]
            if stands is not None and not stands((p - u * L / 2)[None], u[None])[0]:
                continue
            found.append(Leaning(seen.type, p, Q, float(self.score(views, seen.type, p[None], Q[None])[0]), {}))
        found.sort(key=lambda o: -o.score)
        if not found:
            return None
        o = self.confirm(found[:4], n=3)[0]
        if o.type != seen.type and o.margin < 0.3:  # not sure enough to call it something else
            found[0].scores = o.scores
            o = found[0]
        return o

    def look(self, frames, box) -> list:
        """The part of each picture that shows the box between two corners (world), where enough of it is in view."""
        c = np.array([[box[i][0], box[j][1], box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        views = []
        for f in frames:
            q, (h, w) = f.project(c), f.rgb.shape[:2]
            (x0, y0), (x1, y1) = np.maximum(q.min(0), 0), np.minimum(q.max(0), (w, h))
            if x1 - x0 > 40 and y1 - y0 > 40:
                views.append(_View(f, (x0, y0, x1, y1)))
        return views

    def standing(self, frames, t, low, stands, reach=(0.02, 0.055), step=(0.01, 0.011), wide=None) -> Leaning | None:
        """The one piece of kind t that stands in a narrow well, if any, with its lower end within reach[0] of
        `low` and its upper end within reach[1] of straight above that. Such a piece is seen nearly end-on, and shows
        find() no lines long enough to start from; here every way it can stand is tried instead. wide: what look()
        gave for all wells together, so that they share its outlines (the slow part)."""
        L = self.cat[t][0]
        views = self.views = self.look(frames, [low + [-0.06, -0.06, 0.3 * L], low + [0.06, 0.06, L + 0.01]])
        for v in views:
            v.wide = next((w for w in wide or () if w.f is v.f), None)
        if len(views) < 2:
            return None
        a, b = (np.arange(-r, r + 1e-6, q) for r, q in zip(reach, step))
        g = np.stack(np.meshgrid(a, a, b, b, indexing="ij"), -1).reshape(-1, 4)
        g = g[(np.hypot(g[:, 0], g[:, 1]) <= reach[0] + 1e-6) & (np.hypot(g[:, 2], g[:, 3]) <= reach[1] + 1e-6)]
        lo = low + np.c_[g[:, :2], 0 * g[:, 0]]
        ax = np.c_[g[:, 2:], np.sqrt(L * L - (g[:, 2:] ** 2).sum(1))] / L
        ok = stands(lo, ax)
        lo, ax = lo[ok], ax[ok]
        if not len(lo):
            return None
        best = []
        for end in (1, -1):
            for roll in np.radians(np.arange(0, 180, 22.5)):
                x = ax * end
                y = np.tile([np.cos(roll), np.sin(roll), 0.0], (len(x), 1))
                y -= (x * y).sum(1)[:, None] * x
                y /= np.linalg.norm(y, axis=1, keepdims=True)
                R, pos = np.stack([x, y, np.cross(x, y)], 2), lo + ax * L / 2
                s = self.score(views, t, pos, R, thin=5, s=8.0)
                best += [(s[i], pos[i], R[i]) for i in np.argsort(-s)[:8]]
        best.sort(key=lambda q: -q[0])
        found, tried = [], []
        for _, pos, R in best:
            if len(tried) >= 14:
                break
            if any(np.linalg.norm(pos - p) < 0.006 and np.trace(R.T @ Q) > 2.9 for p, Q in tried):
                continue
            tried.append((pos, R))
            p, Q = self._polish(views, t, pos, R, rounds=2, thin=2)
            u = np.sign(Q[2, 0]) * Q[:, 0]
            if stands((p - u * L / 2)[None], u[None])[0]:
                found.append(Leaning(t, p, Q, float(self.score(views, t, p[None], Q[None])[0]), {}))
        found.sort(key=lambda o: -o.score)
        if not found:
            return None
        every, self.cat = self.cat, {t: self.cat[t]}
        o = self.confirm(found[:4], n=2)[0]
        self.cat = every
        return o

    def confirm(self, found, n=10, doubt=None) -> list[Leaning]:
        """The likeliest finds with their outlines checked and every other type tried in the
        same place, surest first. Uses the pictures of the last find(). doubt(lower end) is taken off
        a find's score, e.g. for a piece too short to reach the floor it should stand on."""
        views, out = self.views, []
        both = lambda t, p, R: float(np.sort(self.outlined(views, t, p, R))[-2:].mean())  # noqa: E731
        low = lambda t, p, R: p - np.sign(R[2, 0]) * R[:, 0] * self.cat[t][0] / 2  # noqa: E731
        off = lambda t, p, R: doubt(low(t, p, R)) if doubt else 0.0  # noqa: E731
        for o in found[:3 * n]:
            o.outline = both(o.type, o.pos, o.R)
            o.score -= off(o.type, o.pos, o.R)
        for o in sorted(found[:3 * n], key=lambda o: -o.score - o.outline)[:n]:
            up = np.sign(o.R[2, 0]) * o.R[:, 0]
            tip = o.pos + up * self.cat[o.type][0] / 2
            tries = [o]
            for t in self.cat:
                for end in (1, -1):  # the same end up, or the other
                    if (t, end) == (o.type, 1):
                        continue
                    R = o.R @ np.diag([end, end, 1.0])
                    p, R = self._polish(views, t, tip - up * self.cat[t][0] / 2, R, rounds=1)
                    s = float(self.score(views, t, p[None], R[None])[0]) - off(t, p, R)
                    if s > o.score - 0.2 and np.linalg.norm(p + np.sign(R[2, 0]) * R[:, 0] * self.cat[t][0] / 2 - tip) < 0.03:
                        tries.append(Leaning(t, p, R, s, {}, both(t, p, R)))
            tries.sort(key=lambda q: -q.score - q.outline)
            b = tries[0]
            rest = [q.score + q.outline for q in tries if q.type != b.type]
            b.margin = b.score + b.outline - max(rest, default=0.0)
            b.scores = {q.type: (round(q.score, 2), round(q.outline, 2)) for q in reversed(tries)}
            out.append(b)
        out.sort(key=lambda o: -o.sure)
        keep = []
        for o in out:
            if not any(self._overlap(k, o.type, o.pos, o.R) for k in keep):
                keep.append(o)
        return keep

    def _overlap(self, o, t, pos, R):
        """Two bars in the same place: less than 7 mm apart over a good part of their length."""
        a = np.linspace(-0.5, 0.5, 20)[:, None]
        p = o.pos + a * self.cat[o.type][0] * o.R[:, 0]
        q = pos + a * self.cat[t][0] * R[:, 0]
        d = np.linalg.norm(p[:, None] - q[None], axis=2)
        return (d.min(1) < 0.007).mean() > 0.4 or (d.min(0) < 0.007).mean() > 0.4

    def lying(self, frames, slots, min_sure=0.8) -> list[dict]:
        """For each slot of a drawer, the best find of every type: {type: Leaning}. A slot is
        (middle of its floor, direction along it, half width, half length); pieces lie along it."""
        box = []
        for c, along, hw, hl in slots:
            across = np.array([-along[1], along[0], 0.0])
            box += [c + a * hl * along + b * hw * across + [0, 0, z] for a in (-1, 1) for b in (-1, 1) for z in (0, 0.03)]
        views = []
        for f in frames:
            q = f.project(np.array(box))
            views.append(_View(f, (*(q.min(0) - 25), *(q.max(0) + 25))))
        named = self._named(views, slots)
        out = []
        for k, (c, along, hw, hl) in enumerate(slots):
            c, along = np.asarray(c, float), np.asarray(along, float)
            across = np.array([-along[1], along[0], 0.0])
            best = {}
            for t, (L, _, wd, _) in self.cat.items():
                X, Y, W, Z, S = (g.ravel() for g in np.meshgrid(
                    np.arange(-hw + wd / 2, hw - wd / 2 + 1e-6, 0.004), np.arange(-hl + L / 2, hl - L / 2 + 1e-6, 0.006),
                    np.radians((-9, -4.5, 0, 4.5, 9)), (0.010,), (1, -1), indexing="ij"))
                x = S[:, None] * (np.cos(W)[:, None] * along + np.sin(W)[:, None] * across)
                z = np.tile([0, 0, 1.0], (len(x), 1))
                R = np.stack([x, np.cross(z, x), z], 2)
                pos = c + X[:, None] * across + Y[:, None] * along + Z[:, None] * [0, 0, 1.0]
                s = self.score(views, t, pos, R, thin=5, s=6.0)
                tried, found = [], []
                for i in np.argsort(-s):
                    if len(tried) >= 10:
                        break
                    if any(np.linalg.norm(pos[i] - q[0]) < 0.007 and R[i][:, 0] @ q[1] > 0 for q in tried):
                        continue
                    if sum(R[i][:, 0] @ q[1] > 0 for q in tried) >= 6:
                        continue
                    tried.append((pos[i], R[i][:, 0]))
                    p, Rp = self._polish(views, t, pos[i], R[i], rounds=1, thin=3)
                    if abs(Rp[2, 0]) > 0.25 or abs(Rp[:, 0] @ along) < 0.8 or np.any(np.abs((p - c) @ np.c_[across, along]) > [hw, hl]):
                        continue
                    p, Rp = self._polish(views, t, p, Rp, rounds=1)
                    found.append(Leaning(t, p, Rp, float(self.score(views, t, p[None], Rp[None])[0]), {}))
                found.sort(key=lambda o: -o.score)
                for o in found[:3]:
                    o.outline = float(np.sort(self.outlined(views, t, o.pos, o.R))[-2:].mean())
                    if o.sure > min_sure and (t not in best or o.sure > best[t].sure):
                        best[t] = o
            for t, o in best.items():
                o.named = named[k].get("spoon" if t == "teaspoon" else t, 0.0)
            out.append(best)
        return out

    def _named(self, views, slots):
        """What the detector (OWLv2) calls the things in each slot: {name: score}, averaged over the
        pictures. It knows lying cutlery well, but not which end is where nor a teaspoon from a spoon."""
        from . import detector

        names = {k: detector.PROMPTS[k] for k in ("fork", "table_knife", "spoon")}
        out = [dict.fromkeys(names, 0.0) for _ in slots]
        for v in views:
            h, w = v.dt.shape[1:]
            b, p = detector.boxes(v.f.rgb[v.o[1]:v.o[1] + h, v.o[0]:v.o[0] + w], names)
            mid = (b[:, :2] + b[:, 2:]) / 2 + v.o
            for (c, along, hw, hl), o in zip(slots, out):
                q = v.f.on_plane(mid, c[2] + 0.008) - c
                inside = (np.abs(q @ [-along[1], along[0], 0]) < hw) & (np.abs(q @ along) < hl)
                size = np.linalg.norm(b[:, 2:] - b[:, :2], axis=1) * np.linalg.norm(c - v.f.pos) / v.f.f
                for i, n in enumerate(names):  # as big as a piece, not a shadow or the whole drawer
                    q = p[inside & (size > 0.10) & (size < 0.28), i]
                    o[n] += (q.max() if len(q) else 0.0) / len(views)
        return out


def assign(finds: list[dict]) -> dict:
    """One slot per type, so that the finds are surest together: {type: (slot number, find)}."""
    return assign_margin(finds)[0]


def assign_margin(finds: list[dict]) -> tuple[dict, float]:
    """The same, and how much surer that is, summed over the types, than the next best way."""
    from itertools import permutations

    types = sorted({t for f in finds for t in f})
    if not types:
        return {}, 0.0
    slots = list(range(len(finds))) + [None] * max(0, len(types) - len(finds))
    sure = lambda t, k: finds[k][t].sure if k is not None and t in finds[k] else 0.0  # noqa: E731
    all_ = {}  # leaving a type out in two ways is the same answer
    for p in permutations(slots, len(types)):
        key = tuple(k if sure(t, k) > 0 else None for t, k in zip(types, p))
        all_[key] = sum(sure(t, k) for t, k in zip(types, key))
    best = sorted(all_.items(), key=lambda q: -q[1])
    got = {t: (k, finds[k][t]) for t, k in zip(types, best[0][0]) if k is not None}
    return got, best[0][1] - (best[1][1] if len(best) > 1 else 0.0)


def together(a: list[dict], b: list[dict]) -> list[dict]:
    """The finds of two looks at the same slots as one: the surer find of each type, as sure as both on
    average (a type that one look missed counts there as 0.8, the least that lying() reports)."""
    from dataclasses import replace

    out = []
    for x, y in zip(a, b):
        out.append({})
        for t in {*x, *y}:
            both = [q[t] for q in (x, y) if t in q]
            top = max(both, key=lambda o: o.sure)
            mean = (sum(o.sure for o in both) + 0.8 * (2 - len(both))) / 2
            out[-1][t] = replace(top, named=top.named - top.sure + mean)
    return out
