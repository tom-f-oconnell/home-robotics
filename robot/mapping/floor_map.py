"""A floor map from depth pictures: where the floor is bare, where something stands or lies on it, and what hasn't been seen.

Each picture is kept as a short list of floor cells seen from where it was taken, so that the whole map can be drawn again
when the SLAM moves the pictures. Heights are measured from the floor each picture itself shows, which takes out most of the
camera's mounting error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL = 0.05
TOP = 1.95  # m: higher things are passed under
LOW = 0.010  # m: what is lower than this is taken for bare floor, close by; further off it has to be higher
FORGET = 12  # pictures after which a bump no longer counts
TALL = 0.40  # m: higher things are furniture
DROP = 0.05  # m: floor this far below the rest is an edge to fall over. From further off it has to be lower, as the depth is rougher
LARGE = 36  # cells of drop, 0.09 m2, for which one picture will do
DROP_ROOM = 0.25  # m round a drop that counts as taken, beside the room that every route keeps anyway
SURE_LOW = 0.6  # of what the near pictures say of a cell, for a low thing that it mustn't drive over even if that shuts it out
UNKNOWN, FREE, TAKEN = 0, 1, 2


@dataclass
class View:
    """What one picture says about the floor, in the robot's frame when it was taken."""
    xy: np.ndarray  # (n, 2)
    bare: np.ndarray  # (n,) weight for "bare floor"
    stuff: np.ndarray  # (n,) weight for "something there"
    top: np.ndarray  # (n,) highest thing seen there, m
    odd: np.ndarray = None  # (n,) a thing by its colour only
    close: np.ndarray = None  # (n,) near enough to see a low thing
    drop: np.ndarray = None  # (m, 3): x, y and weight of cells that lie clearly below the floor


def points(depth, f, cam, step=3, far=4.5):
    """(points in the robot's frame, distance along the view axis)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth[::step, ::step]
    ok = (z > 0.2) & (z < far)
    z = z[ok]
    p = np.stack([(u[ok] - w / 2 + 0.5) / f * z, (v[ok] - h / 2 + 0.5) / f * z, z], -1)
    return p @ cam[1].T + cam[0], z


def level(p, z):
    """The floor in this picture, as (a, b, c): z = a + bx + cy, fitted to what is near 0."""
    near = (np.abs(p[:, 2]) < 0.06) & (z < 3.5)
    if near.sum() < 400:
        return np.zeros(3)
    q = p[near]
    A, w, x = np.c_[np.ones(len(q)), q[:, :2]], 1 / z[near] ** 2, np.zeros(3)
    for k in range(8):
        r = q[:, 2] - A @ x
        g = np.abs(r) < (0.04 if k < 2 else 0.018)
        # a light pull towards what the camera's place says, for when only a strip of floor is in view
        x = np.linalg.solve((A[g] * w[g, None]).T @ A[g] + np.diag([1e-1, 30, 30]), (A[g] * w[g, None]).T @ q[g, 2])
    return x


def stereo_offset(depth, f, cam):
    """How much the two cameras squint, from the floor: 1/depth is too large by this (1/m) everywhere. The cameras shift a
    little against each other after they are calibrated, which makes everything look nearer or further, by 5 cm at 2 m in our
    model of it; the floor's distance is known from the camera's height. None if too little floor is in view."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:6, 0:w:6]
    z = depth[::6, ::6]
    x, y = (u - w / 2 + 0.5) / f, (v - h / 2 + 0.5) / f
    down = np.stack([x, y, np.ones_like(x)], -1) @ cam[1][2]
    ok = (z > 0.3) & (z < 3.5) & (down < -0.2) & (np.abs(z * down + cam[0][2]) < 0.12)
    if ok.sum() < 1500:
        return None
    d = 1 / z[ok] + down[ok] / cam[0][2]
    A, g = np.c_[np.ones(len(d)), x[ok], y[ok]], np.ones(len(d), bool)  # the slopes take up the camera's tilt
    for _ in range(6):
        c = np.linalg.lstsq(A[g], d[g], rcond=None)[0]
        r = np.abs(d - A @ c)
        g = r < 2.5 * np.median(r[g]) + 1e-4
    return float(c[0])


def put_right(depth, offset):
    return np.where(depth > 0, 1 / np.maximum(1 / np.maximum(depth, 0.05) - offset, 0.02), 0.0)


def odd_coloured(rgb, depth, f, cam, floor, own):
    """Pixels of things that stand out from the floor by their colour: a fork or a sock is lower than the depth is rough.
    A thing is a small patch with bare floor all round. Rugs, shadows and the pattern of the floor itself aren't things."""
    import cv2

    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    q = np.stack([(u - w / 2 + 0.5) / f * depth, (v - h / 2 + 0.5) / f * depth, depth], -1) @ cam[1].T.astype(np.float32) + cam[0].astype(np.float32)
    hgt = q[..., 2] - floor[0] - q[..., 0] * floor[1] - q[..., 1] * floor[2]
    flat = (depth > 0.2) & (depth < 3.2) & (np.abs(hgt) < 0.02 + 0.02 * depth) & ~own(q)
    box = lambda n: np.ones((n, n), np.uint8)  # noqa: E731
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_CLOSE, box(5))
    clear = cv2.erode(flat, box(13), borderValue=1) > 0
    if clear.sum() < 2000:
        return np.zeros((0, 2)), np.zeros(0)
    c = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32)
    lab = cv2.cvtColor(c / 255, cv2.COLOR_RGB2LAB)

    def mean(x, ok):
        n = cv2.blur(ok.astype(np.float32), (151, 151))
        return cv2.blur(np.where(ok[..., None], x, 0), (151, 151)).reshape(x.shape) / np.maximum(n, 1e-4)[..., None], n

    ok = clear
    for _ in range(3):  # the floor's own colour thereabouts, without what lies on it, and how much it varies
        ref, n = mean(lab, ok)
        far = np.linalg.norm((lab - ref) * [0.6, 1, 1], axis=-1)
        var = mean(np.minimum(far, 30).astype(np.float32)[..., None], ok)[0][..., 0]
        ok = clear & (far < np.maximum(2.5 * var, 5))
    base = mean(c, ok)[0]
    k = (c * base).sum(-1) / np.maximum((base * base).sum(-1), 1)  # a shadow is the floor's colour times a factor
    shadow = (k > 0.38) & (k < 1.3) & (np.linalg.norm(c - k[..., None] * base, axis=-1) < 9 + 0.03 * np.linalg.norm(base, axis=-1) * k)
    odd = (clear & (n > 0.02) & (far > np.maximum(11, 3.5 * var)) & ~shadow).astype(np.uint8)
    lines = cv2.HoughLinesP(odd, 1, np.pi / 360, 50, minLineLength=110, maxLineGap=30)
    if lines is not None:  # the joints between floor boards: long, straight and thin
        seam = np.zeros_like(odd)
        for x0, y0, x1, y1 in lines.reshape(-1, 4):
            cv2.line(seam, (int(x0), int(y0)), (int(x1), int(y1)), 1, 11)
        odd[(seam > 0) & (cv2.morphologyEx(odd, cv2.MORPH_OPEN, box(11)) == 0)] = 0
    cnt, lb, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(odd, box(7)))
    keep = np.zeros(cnt, bool)
    for i in range(1, cnt):
        x, y, a, b = st[i, :4]
        here = (slice(max(y - 8, 0), y + b + 8), slice(max(x - 8, 0), x + a + 8))
        m = lb[here] == i
        px = m & (odd[here] > 0)
        m2 = np.median(depth[here][px]) ** 2 / f**2  # of floor per pixel, seen square on
        size = px.sum() * m2
        (_, _), (e0, e1), _ = cv2.minAreaRect(np.argwhere(px)[:, ::-1].astype(np.float32))
        if max(e0, e1) * np.sqrt(m2) > 0.25 and min(e0, e1) < 0.12 * max(e0, e1):
            continue  # a bit of a joint
        ring = (cv2.dilate(m.astype(np.uint8), box(7)) > 0) & ~m
        keep[i] = 2e-4 < size < 0.25 and flat[here][ring].mean() > 0.85 and max(a, b) * np.sqrt(m2) < 1.3
    on = keep[lb] & (odd > 0)
    return q[on][:, :2], np.maximum(hgt[on], LOW)


def drops(p, z, hgt, rough) -> np.ndarray:
    """Cells of stairs going down, or of the floor below a step: (m, 3) of x, y, weight. The noise of neighbouring points is alike, so that a cell's mean
    is only as good as a sixth of its points."""
    if not len(p):
        return np.zeros((0, 3))
    k = np.floor(p[:, :2] / CELL).astype(int)
    key, inv, n = np.unique(k[:, 0] * 10000 + k[:, 1], return_inverse=True, return_counts=True)
    mean, sd, zz = (np.bincount(inv, v, len(key)) / n for v in (hgt, rough, z))
    low = (n >= 5) & (mean < -np.maximum(DROP, 4 * sd / np.sqrt(np.maximum(n / 6, 1)) + 0.012 * zz))
    cx = np.round(key / 10000).astype(int)
    xy = np.c_[cx, key - cx * 10000] * CELL + CELL / 2
    return np.c_[xy, np.clip(1.5 / zz, 0.25, 1.5)][low]


def view(depth, f, cam, body, fB=66.0, rgb=None) -> View:
    """body: (x0, x1, y) the robot's own outline, whose points are left out. fB: focal length in px times the two
    cameras' distance in m, which sets how rough the depth is."""
    p, z = points(depth, f, cam)
    floor = level(p, z)
    hgt = p[:, 2] - (floor[0] + p[:, :2] @ floor[1:])
    rough = 0.35 * z**2 / fB  # m along the ray, 1 sigma
    down = np.abs(p[:, 2] - cam[0][2]) / np.linalg.norm(p - cam[0], axis=1)
    tol = 0.014 + 3.0 * rough * down
    own = lambda p: (p[..., 0] > body[0] - 0.05) & (p[..., 0] < body[1] + 0.05) & (np.abs(p[..., 1]) < body[2] + 0.05)  # noqa: E731
    mine = own(p)
    below = drops(p[~mine], z[~mine], hgt[~mine], (rough * down)[~mine])
    keep = ~mine & (hgt < TOP) & (hgt > -3 * tol - 0.03)
    p, z, hgt, tol, rough = p[keep], z[keep], hgt[keep], tol[keep], (rough * down)[keep]
    k = np.floor(p[:, :2] / CELL).astype(int)
    key, inv, n = np.unique(k[:, 0] * 10000 + k[:, 1], return_inverse=True, return_counts=True)
    high = hgt > tol
    nh = np.bincount(inv, high, len(key))
    top = np.zeros(len(key))
    np.maximum.at(top, inv, np.where(high, hgt, 0))
    zz = np.bincount(inv, z, len(key)) / n
    cx = np.round(key / 10000).astype(int)
    xy = np.c_[cx, key - cx * 10000] * CELL + CELL / 2
    full = (zz < 1.5) * 4 + 8 * (1.5 / np.maximum(zz, 1.5)) ** 3  # points a cell should have at that distance, roughly
    # a few stray points aren't a thing; a cell where a fifth of them stand up is
    is_thing = (nh >= np.maximum(3, 0.2 * n)) & (nh >= 0.15 * full)
    # low things: their points are each within the noise, but together they aren't (the noise of neighbours is alike: n / 6)
    mean, sd = np.bincount(inv, hgt, len(key)) / n, np.bincount(inv, rough, len(key)) / n
    low = (mean > LOW + 3 * sd / np.sqrt(np.maximum(n / 6, 1))) & (n >= 6) & (n >= 0.4 * full)
    top = np.where(low & ~is_thing, np.maximum(top, mean), top)
    is_thing |= low
    w = np.clip(1.5 / zz, 0.25, 1.5) * np.minimum(n / np.maximum(full, 1), 1)
    odd = np.zeros(len(key), bool)
    if rgb is not None:
        q, hq = odd_coloured(rgb, depth, f, cam, floor, own)
        kq = np.floor(q / CELL).astype(int)
        i = np.searchsorted(key, kq[:, 0] * 10000 + kq[:, 1]).clip(0, len(key) - 1)
        good = key[i] == kq[:, 0] * 10000 + kq[:, 1]
        m = np.bincount(i[good], minlength=len(key))
        odd = m >= np.maximum(3, 0.06 * 9 * n)  # n counts every third pixel each way
        top = np.where(odd & ~is_thing, np.maximum(top, LOW), top)
        is_thing |= odd
    if len(below):  # not bare floor, however flat it looks
        ids = lambda q: np.floor(q[:, 0] / CELL).astype(int) * 10000 + np.floor(q[:, 1] / CELL).astype(int)  # noqa: E731
        w = np.where(np.isin(ids(xy), ids(below)), 0, w)
    return View(xy, np.where(is_thing, 0, w), np.where(is_thing, w, 0), np.where(is_thing, top, 0), odd, zz < 2.6, below)


def squareness(clouds) -> float:
    """The turn (rad, within 45 degrees) of the walls and furniture against the axes of `clouds` [(n, 2) points on upright things]."""
    q = np.concatenate(clouds)
    if len(q) < 500:
        return 0.0
    q = q[:: max(1, len(q) // 20000)]

    def sharp(t):
        c, s = np.cos(t), np.sin(t)
        return sum((np.bincount(np.floor((v + 10) / 0.03).astype(int).clip(0, 700)).astype(float) ** 2).sum()
                   for v in (c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]))

    t = np.radians(np.arange(-45, 45, 1.0))
    return float(t[np.argmax([sharp(a) for a in t])])


def _no_joints(low, tall, share=None):
    """Cells of low things without the long thin straight rows of them, which are joints between floor boards that got past
    odd_coloured. share: how much of what was seen of each cell from close by says that something is there; if given, only what may be
    a cord, a sock or a toy stays: not what most pictures say isn't there, nor the strip under a door, which runs from post to post."""
    import cv2

    cnt, lab, box, _ = cv2.connectedComponentsWithStats((low & ~tall).astype(np.uint8), connectivity=8)
    thin = box[:, 4] / np.maximum(box[:, 2], box[:, 3]) <= 1.5  # a can is two cells by two
    thin[0] = False
    a = thin[lab].astype(np.uint8)
    lines = cv2.HoughLinesP(a, 1, np.pi / 180, 7, minLineLength=int(0.7 / CELL), maxLineGap=12)
    row = np.zeros_like(a)
    for x0, y0, x1, y1 in (lines.reshape(-1, 4) if lines is not None else ()):
        cv2.line(row, (int(x0), int(y0)), (int(x1), int(y1)), 1, 1)
    row = cv2.dilate(row, np.ones((3, 3), np.uint8)) > 0
    bit = thin & (np.bincount(lab.ravel(), row.ravel(), cnt) / box[:, 4] > 0.85)
    # joints run along the walls, and so do the map's axes: two thin bits in the same row or column are one joint
    for at, across in ((1, 3), (0, 2)):
        k = np.flatnonzero(thin & (box[:, across] == 1) & (box[:, 5 - across] >= 2))
        for q in k:
            bit[q] |= (np.abs(box[k, at] - box[q, at]) <= 1).sum() > 1
    if share is not None:
        post = cv2.dilate(tall.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for q in np.flatnonzero(thin & ~bit):
            x, y, w, h = box[q, :4]
            iy, ix = np.nonzero(lab[y: y + h, x: x + w] == q)
            iy, ix = iy + y, ix + x
            if share[iy, ix].max() < SURE_LOW:
                bit[q] = True
            elif max(w, h) * CELL > 0.45 and min(w, h) <= 3:
                on = np.argsort(ix if w > h else iy)
                bit[q] = post[iy[on[:2]], ix[on[:2]]].any() and post[iy[on[-2:]], ix[on[-2:]]].any()
    return low & ~bit[lab]


class FloorMap:
    def __init__(self, size=30.0):
        self.x0 = self.y0 = -size / 2
        self.n = int(size / CELL)
        self.views = {}  # number of the picture -> View
        self.clear = []  # (x, y, r) in the map: taken as bare from the start
        self.felt = []  # (x, y, pictures on the map then): where the robot ran into something it hadn't seen
        self.laid = []  # (x, y, r): where the robot itself has put something down
        self.bold = False  # taken for floor: low things that most near pictures don't show, and the strip under a door. Cords and socks never
        self._done = {}
        self.bare = np.zeros((self.n, self.n), np.float32)
        self.stuff = np.zeros_like(self.bare)
        self.top = np.zeros_like(self.bare)
        # the same once more for low things only, which far pictures can't tell from bare floor
        self.low, self.not_low, self.tall = (np.zeros_like(self.bare) for _ in range(3))
        self.near = np.full_like(self.bare, np.inf)  # m: from how near each cell was seen
        self.drop = np.zeros_like(self.bare)  # stairs going down
        self.drop_seen = np.zeros_like(self.bare)  # in how many pictures

    def cell(self, p):
        return np.floor((np.asarray(p)[..., :2] - [self.x0, self.y0]) / CELL).astype(int)

    def centre(self, ix, iy):
        return self.x0 + (np.asarray(ix) + 0.5) * CELL, self.y0 + (np.asarray(iy) + 0.5) * CELL

    def add(self, k, v: View):
        self.views[k] = v

    def taken_away(self, poses, at, r):
        """The robot has carried off the low thing that lay at `at`: what the pictures so far show of it counts as bare floor."""
        for k, q in poses.items():
            v = self.views.get(k)
            if v is None or np.hypot(q[0] - at[0], q[1] - at[1]) > 5.5:
                continue
            c, s = np.cos(q[2]), np.sin(q[2])
            x, y = q[0] + c * v.xy[:, 0] - s * v.xy[:, 1] - at[0], q[1] + s * v.xy[:, 0] + c * v.xy[:, 1] - at[1]
            it = (np.hypot(x, y) < r) & (v.stuff > 0) & (v.top < 0.4)
            if it.any():
                v.bare, v.stuff, v.top = np.where(it, v.stuff, v.bare), np.where(it, 0, v.stuff), np.where(it, 0, v.top)
        self.felt = [f for f in self.felt if np.hypot(f[0] - at[0], f[1] - at[1]) > r]
        self._done = {-1: np.full(3, 1e9)}  # draw it all again

    def draw(self, poses: dict):
        """The map with every picture at its present place. Redrawn in full only when a picture has moved by over 1 cm or 0.3 degrees."""
        poses = {k: p for k, p in poses.items() if k in self.views}
        moved = any(k not in poses or np.hypot(*(poses[k] - q)[:2]) > 0.01 or abs(poses[k][2] - q[2]) > 0.005 for k, q in self._done.items())
        if moved:
            self.bare[:], self.stuff[:], self.top[:], self.low[:], self.not_low[:], self.tall[:], self.near[:], self.drop[:], self.drop_seen[:] = 0, 0, 0, 0, 0, 0, np.inf, 0, 0
            self._done = {}
        for k, q in poses.items():
            if k in self._done:
                continue
            v, c, s = self.views[k], np.cos(q[2]), np.sin(q[2])
            xy = np.c_[q[0] + c * v.xy[:, 0] - s * v.xy[:, 1], q[1] + s * v.xy[:, 0] + c * v.xy[:, 1]]
            i = self.cell(xy)
            ok = ((i >= 0) & (i < self.n)).all(1)
            i = i[ok]
            np.add.at(self.bare, (i[:, 1], i[:, 0]), v.bare[ok])
            np.add.at(self.stuff, (i[:, 1], i[:, 0]), (v.stuff if v.odd is None else np.where(v.odd, 0, v.stuff))[ok])
            np.maximum.at(self.top, (i[:, 1], i[:, 0]), v.top[ok])
            np.minimum.at(self.near, (i[:, 1], i[:, 0]), np.hypot(*v.xy[ok].T))
            if getattr(v, "drop", None) is not None and len(v.drop):
                e = v.drop
                j = self.cell(np.c_[q[0] + c * e[:, 0] - s * e[:, 1], q[1] + s * e[:, 0] + c * e[:, 1]])
                in_ = ((j >= 0) & (j < self.n)).all(1)
                np.add.at(self.drop, (j[in_, 1], j[in_, 0]), e[in_, 2])
                once = np.unique(j[in_], axis=0)
                self.drop_seen[once[:, 1], once[:, 0]] += 1
            lo = ok & (v.stuff > 0) & (v.top < 0.12)
            no = ok & (v.bare > 0) & v.close
            hi = ok & (v.stuff > 0) & (v.top > TALL) & (True if v.odd is None else ~v.odd)
            for grid, g, x in ((self.low, lo, v.stuff), (self.not_low, no, v.bare), (self.tall, hi, v.stuff)):
                j = self.cell(xy[g])
                np.add.at(grid, (j[:, 1], j[:, 0]), x[g])
            self._done[k] = q.copy()
        return self.state()

    def is_low(self) -> np.ndarray:
        """Cells with nothing taller than TALL on them. One stray reading of depth in hundreds of pictures makes a fork 1.4 m high by `top`, so
        most of what the pictures say of the cell counts."""
        return (self.top < TALL) | (self.tall < 0.2 * (self.tall + self.low + self.not_low))

    def falls(self) -> np.ndarray:
        """Cells of stairs or steps going down. One look at a large one is enough, and two at a small one: on a plain floor without any pattern the two
        cameras' pictures are sometimes matched wrongly, in small patches. It takes several looks at bare floor to outweigh it."""
        import cv2

        a = ((self.drop > 0.3) & (self.drop > 0.25 * self.bare)).astype(np.uint8)
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cnt, lab, box, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
        twice = np.bincount(lab.ravel(), (self.drop_seen >= 2).ravel(), cnt)
        return (a > 0) & ((box[:, 4] >= LARGE) | (twice >= 6))[lab] & (lab > 0)  # fewer are specks of bad depth

    def drop_outlines(self) -> list:
        """An outline [(x, y), ...] round each of them, to show to the person as a zone."""
        import cv2

        a = cv2.morphologyEx(self.falls().astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        out = []
        for c in cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) * CELL**2 >= 0.02:
                box = cv2.boxPoints(cv2.minAreaRect(c[:, 0].astype(np.float32)))
                out.append([tuple(float(v) for v in self.centre(x, y)) for x, y in box])
        return out

    def state(self) -> np.ndarray:
        import cv2

        tot = self.bare + self.stuff
        st = np.zeros(tot.shape, np.uint8)
        st[(self.bare > 0.3)] = FREE
        # drawing turned pictures on a grid leaves pinholes: a cell with bare floor on nearly all sides is bare
        ring = cv2.boxFilter((st == FREE).astype(np.float32), -1, (3, 3), normalize=False)
        st[(st == UNKNOWN) & (ring >= 6) & (self.stuff < 0.2)] = FREE
        st[(self.stuff > 0.4) & (self.stuff > 0.30 * tot)] = TAKEN
        share = self.low / np.maximum(self.low + self.not_low, 1e-6)
        st[_no_joints((self.low > 0.6) & (share > 0.4), st == TAKEN, share if self.bold else None)] = TAKEN
        cnt, lab, box, _ = cv2.connectedComponentsWithStats((st == TAKEN).astype(np.uint8), connectivity=8)
        st[(box[:, 4] == 1)[lab]] = FREE  # a single cell is a speck of bad depth: a fork covers three
        if (self.drop > 0).any():
            r = int(round(DROP_ROOM / CELL))
            st[cv2.dilate(self.falls().astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0] = TAKEN
        gx, gy = self.centre(*np.meshgrid(np.arange(self.n), np.arange(self.n)))
        for x, y, r in self.clear:
            st[(np.hypot(gx - x, gy - y) < r) & (st == UNKNOWN)] = FREE
        for x, y, r in self.laid:
            st[np.hypot(gx - x, gy - y) < r] = TAKEN
        for x, y, when in self.felt:
            if len(self.views) - when > FORGET:
                continue  # it was where it thought by a few cm only: that mustn't shut a doorway for good
            st[np.hypot(gx - x, gy - y) < 0.06] = TAKEN
        return st
