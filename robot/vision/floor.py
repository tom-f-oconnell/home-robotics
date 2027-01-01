"""Loose things on a floor (or a mat, or a table top), none of whose shapes are known beforehand.

    finder = FloorFinder(m, hide=loose_bodies)          # m: the robot's map; what is loose isn't on it
    seen = finder.look(d, frame)                        # [Thing], from one picture
    things = merge([seen, more])                        # several looks made one
    names = tell_apart(things, catalogue)               # {index: (id, how sure)}

How it works:
1. The map is drawn from where the robot believes its camera to be: which pixels should show floor, which the robot itself.
2. Where floor should show, a pixel that isn't the floor's colour thereabouts belongs to something loose, unless it is only
   darker (a shadow). Stereo depth finds what has the floor's own colour, if it is more than 2 cm high.
3. Each patch of such pixels is a thing. Depth says how high each of its pixels is, the outline comes from colour: depth alone is
   smeared by a few cm round every edge and misses a cable.
4. A catalogue of the household's things (sizes, colours) says which is which. What fits nothing in it stays "unknown" and can still be picked up.

Nothing here reads the simulator's labels of loose things. Assumes the robot knows where it stands and where the furniture is.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import mujoco
import numpy as np

CELL = 0.005  # m, grid on which a thing's shape is kept
BASELINE = 0.12  # m between the two pictures the depth comes from
NEAR, FAR = 0.45, 3.6  # m along the view: nearer there is no depth, further a sock is a few pixels


@dataclass
class Thing:
    """Something loose: its upper side as (n, 3) points in the room, on a surface at height `base`."""
    top: np.ndarray
    base: float
    rgb: np.ndarray  # (3,) its usual colour, 0 to 255
    dist: float  # m, from the camera
    cut: bool = False  # part of it may be hidden or out of the picture
    surface: str = "floor"
    looks: int = 1
    deep: bool = True  # depth showed how high it is; if not, it is taken to be flat
    extra: dict = field(default_factory=dict)

    @property
    def center(self):
        lo, hi = np.percentile(self.top[:, :2], [1, 99], axis=0)
        return (lo + hi) / 2

    @property
    def height(self):
        return float(np.percentile(self.top[:, 2], 95) - self.base)

    def outline(self):
        """(length, width, turn of the long side) of the tightest rectangle round it."""
        import cv2

        (_, _), (a, b), t = cv2.minAreaRect((self.top[:, :2] * 1000).astype(np.float32))
        t = np.radians(t)
        return (a / 1000, b / 1000, t) if a >= b else (b / 1000, a / 1000, t + np.pi / 2)

    def solid(self, step=0.012):
        """Points all through it, from its upper side down to what it lies on, for planning grasps and ways round it."""
        out = [self.top]
        h = np.maximum(self.top[:, 2] - self.base, 0)
        for z in np.arange(0, h.max() + step, step):
            k = h > z
            out.append(np.c_[self.top[k, :2], np.full(k.sum(), self.base + z)])
        return np.concatenate(out)


def _lab(rgb):
    import cv2

    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _smooth(x, ok, px):
    """Mean of x over the pixels `ok` within about px."""
    import cv2

    w = cv2.blur(ok.astype(np.float32), (px, px))
    y = cv2.blur(np.where(ok[..., None], x, 0).astype(np.float32), (px, px))
    return y.reshape(x.shape) / np.maximum(w, 1e-4)[..., None], w


class FloorFinder:
    def __init__(self, m, hide=(), camera="head_cam", size=(1080, 1920), own="base_link", surfaces=None):
        """hide: bodies that aren't on the robot's map (what is loose). surfaces: {geom id: (name, height)} of flat tops to look on
        besides the floor; only their upper faces count."""
        self.m, self.cam, self.size = m, camera, size
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, size[1]), max(m.vis.global_.offheight, size[0])
        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.r, self.marks = mujoco.Renderer(m, *size), None
        m.vis.quality.offsamples = smooth
        root = {m.body(n).id for n in hide}
        under = np.array([self._in(int(b), root) for b in m.geom_bodyid])
        self.hidden = np.flatnonzero(under)
        top = m.body(own).id
        self.own = np.r_[np.array([m.body_rootid[b] == m.body_rootid[top] for b in m.geom_bodyid]), False]
        self.flat = {int(g): ("floor", 0.0) for g in np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)} | (surfaces or {})

    def _in(self, b, roots):
        while b > 0 and b not in roots:
            b = int(self.m.body_parentid[b])
        return b in roots

    def close(self):
        self.r.close()
        if self.marks:
            self.marks.close()

    @contextmanager
    def unseen(self, but=()):
        """While open, the map is drawn without the loose things: the robot doesn't know where they are."""
        g = self.m.geom_group
        keep_all = g.copy()
        g[self.hidden] = 5
        if len(but):
            g[but] = keep_all[but]
        try:
            yield
        finally:
            g[:] = keep_all

    def line_up(self, d, frame, base):
        """The frame with its camera put right by the furniture's edges (Landmarks.line_up); as it was if that isn't sure.
        base: where the robot believes it stands (x, y, turn)."""
        from .landmarks import Landmarks

        if self.marks is None:
            loose = set(self.hidden.tolist())
            still = [g for g in range(self.m.ngeom) if self.m.body_weldid[self.m.geom_bodyid[g]] == 0 and g not in loose
                     and self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
            self.marks = Landmarks(self.m, self.cam, still, self.size)
        with self.unseen():
            return self.marks.line_up(d, frame, base)

    def expect(self, d, frame, but=()):
        """(geom id, depth) per pixel of the map seen from the frame's believed camera pose."""
        m, r = self.m, self.r
        c = m.camera(self.cam).id
        keep = d.cam_xpos[c].copy(), d.cam_xmat[c].copy()
        d.cam_xpos[c], d.cam_xmat[c] = frame.pos, (frame.R * [1, -1, -1]).ravel()
        try:
            with self.unseen(but):
                r.update_scene(d, self.cam)
            r.enable_depth_rendering()
            z = r.render().astype(np.float64).copy()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            seg = r.render().copy()
        finally:
            r.disable_depth_rendering()
            r.disable_segmentation_rendering()
            d.cam_xpos[c], d.cam_xmat[c] = keep
        return np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1), z

    def look(self, d, frame, where=None, debug=None, held=()) -> list[Thing]:
        """Everything loose in the picture. where(points (n, 2)) -> bool: the part of the floor that matters, such as the room.
        held: bodies in the robot's hands, as the map has them: not loose, and in the way like the robot itself."""
        import cv2

        h, w = self.size
        root = {self.m.body(n).id for n in held}
        mine = np.flatnonzero([self._in(int(b), root) for b in self.m.geom_bodyid]) if held else np.zeros(0, int)
        geom, z = self.expect(d, frame, mine)
        v, u = np.mgrid[0:h, 0:w]
        rays = frame.rays(np.c_[u.ravel(), v.ravel()]).reshape(h, w, 3)
        P = frame.pos + rays * z[..., None]  # where the map says each pixel lies
        robot = self.own.copy()
        robot[mine] = True
        own = cv2.dilate(robot[geom].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        if held:  # what is in the hand hangs a little differently from what the map has
            own |= cv2.dilate(np.isin(geom, mine).astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
        self.seen_floor = np.zeros((0, 3))
        both = self._both(z, own, frame.f)
        out = []
        Z = frame.pos[2] + rays[..., 2] * frame.depth  # height of what the depth picture shows
        has = frame.depth > 0
        for name, base in sorted(set(self.flat.values()), key=lambda s: -s[1]):
            ids = [g for g, s in self.flat.items() if s == (name, base)]
            on = np.isin(geom, ids) & (np.abs(P[..., 2] - base) < 0.004) & (z > NEAR) & (z < FAR)
            if where is not None:
                on[on] = where(P[on][:, :2])
            if on.sum() < 400:
                continue
            clear = cv2.erode((on & ~own).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # edges of furniture are a pixel or two off
            if base == 0:
                self.seen_floor = P[clear & (z < 2.9)]
            odd, shade = self._odd(frame, clear)
            # depth: average over what is about 2 cm across, against the same over the floor round about
            k = max(3, int(0.02 * frame.f / 2.0)) | 1
            up, n = _smooth((Z - base)[..., None], has & clear, k)
            tilt, _ = _smooth((Z - base)[..., None], has & clear & ~odd, 161)
            rise = np.where(n > 0.5, (up - tilt)[..., 0], 0.0)
            trust = (n > 0.5) & both & (rise < 0.35)
            # Depth gets worse with the square of the distance. On something grey the colour tells little, so there near by even
            # 2 cm counts, and what looks like a shadow is a thing if it sticks up a cm.
            dark, grey = shade
            high = (rise > 0.03 + 0.012 * np.maximum(z - 1.5, 0) ** 2) | grey & (rise > 0.004 + 0.008 * z**2)
            high &= (z < 2.6) & clear
            high &= trust & (cv2.erode(on.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
            high = cv2.morphologyEx(high.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)) > 0
            mask = odd | high
            cnt, lab, st, _ = cv2.connectedComponentsWithStats((dark & grey & (z < 1.8)).astype(np.uint8))
            for i in range(1, cnt):
                x0, y0, a, b, area = st[i]
                if area > 150:
                    here = lab[y0:y0 + b, x0:x0 + a] == i
                    q = rise[y0:y0 + b, x0:x0 + a][here & trust[y0:y0 + b, x0:x0 + a]]
                    if len(q) > 0.5 * area and np.median(q) > 0.010:
                        mask[y0:y0 + b, x0:x0 + a] |= here
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            joined = cv2.dilate(mask, np.ones((9, 9), np.uint8))
            cnt, lab = cv2.connectedComponents(joined)
            if debug is not None:
                debug.setdefault("masks", {})[name] = mask
            for i, (x0, y0, x1, y1) in enumerate(_boxes(lab, cnt)):
                here = (lab[y0:y1, x0:x1] == i + 1) & (mask[y0:y1, x0:x1] > 0)
                t = self._thing(frame, rays[y0:y1, x0:x1], here, np.where(trust, rise, np.nan)[y0:y1, x0:x1], z[y0:y1, x0:x1], base, frame.rgb[y0:y1, x0:x1])
                if t is None:
                    continue
                t.surface = name
                pad = cv2.dilate(here.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                edge = ~clear[y0:y1, x0:x1]
                rim = float((pad & edge).sum() / max(1, (pad & ~here).sum()))  # how much of its outline is where the floor ends
                t.cut = rim > 0.1 or min(x0, y0, w - x1, h - y1) < 4
                thin = t.outline()[1]
                like = np.linalg.norm((_lab(t.rgb[None, None]) - _lab(np.median(frame.rgb[clear & ~odd][::50], axis=0)[None, None]))[..., 1:]) < 15
                if thin < 0.012 or t.cut and thin < 0.035 and like or rim > 0.3 and thin < 0.06 and not t.deep:
                    continue  # the strip between a piece of furniture and where the map has it
                out.append(t)
        return out

    def _both(self, z, own, f, window=12):
        """Pixels whose depth can be believed: both cameras see that spot, and not right beside something nearer (the robot's
        arm, a table), which the matching of the two pictures smears over its surroundings."""
        import cv2

        h, w = z.shape
        x = np.arange(w)[None] - f * BASELINE / np.maximum(z, 0.05)  # column in the right-hand picture
        col = np.clip(np.round(x), 0, w - 1).astype(int)
        near = np.full((h, w), np.inf)
        np.minimum.at(near, (np.repeat(np.arange(h)[:, None], w, 1), col), z)
        box = np.ones((2 * window + 1, 2 * window + 1), np.uint8)
        front = cv2.erode(np.minimum(near, 50).astype(np.float32), box)  # the nearest thing thereabouts
        beside = cv2.erode(z.astype(np.float32), box)
        return (x > 2) & (np.take_along_axis(front, col, 1) > z - 0.12) & (beside > z - 0.12) & ~own

    def _odd(self, frame, clear):
        """Pixels that aren't the colour of the surface round about, shadows left out."""
        import cv2

        rgb = cv2.GaussianBlur(frame.rgb, (3, 3), 0).astype(np.float32) + 1
        lab = _lab(frame.rgb if frame.rgb.dtype == np.uint8 else rgb)
        lab = cv2.GaussianBlur(lab, (3, 3), 0)
        ok = clear.copy()
        for _ in range(3):  # the surface's own colour, without what lies on it
            ref, n = _smooth(lab, ok, 201)
            far = np.linalg.norm((lab - ref) * [0.5, 1, 1], axis=-1)
            ok = clear & (far < np.clip(2.5 * np.median(far[ok]) if ok.any() else 8, 5, 14))
        ref, n = _smooth(lab, ok, 201)
        base, _ = _smooth(rgb, ok, 201)
        # a shadow, or light falling in, is the same colour times one factor. On something grey, though, a
        # lighter patch is as likely a white thing
        k = (rgb * base).sum(-1) / np.maximum((base * base).sum(-1), 1)
        left = np.linalg.norm(rgb - k[..., None] * base, axis=-1)
        shadow = (k > 0.38) & (k < np.where(np.linalg.norm(ref[..., 1:], axis=-1) > 8, 1.6, 1.05)) & (left < 9 + 0.03 * np.linalg.norm(base, axis=-1) * k)
        far = np.linalg.norm((lab - ref) * [0.6, 1, 1], axis=-1)
        other = clear & (n > 0.02) & (far > 11)
        grey = np.linalg.norm(ref[..., 1:], axis=-1) < 8
        return other & ~shadow, (other & shadow, grey)

    def _thing(self, frame, rays, here, rise, z, base, rgb):
        import cv2
        from scipy.ndimage import distance_transform_edt

        if here.sum() < 12:
            return None
        less = cv2.erode(here.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) > 0
        if less.sum() > 0.6 * here.sum():  # smoothing made it a pixel bigger all round; a cable would vanish
            here = less
        cam = frame.pos
        # the height of each pixel: what depth says there, if it says anything worth having
        # Near its rim the depth is a mixture with the floor's: take it from a little further in.
        good = np.isfinite(rise) & here
        inner = good & (cv2.erode(here.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0) > 0)
        good = inner if inner.sum() > 30 else good
        deep = good.sum() >= 5
        if not deep:
            hi = np.zeros(here.shape)
        else:
            near = distance_transform_edt(~good, return_distances=False, return_indices=True)
            hi = np.where(here, np.nan_to_num(rise)[near[0], near[1]], 0.0)
            hi = np.clip(hi, 0, 1.1 * np.percentile(rise[good], 80) + 0.004)
            wide = cv2.distanceTransform(np.pad(here, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
            wide = 2 * cv2.dilate(wide, np.ones((7, 7), np.uint8)) * np.median(z[here]) / frame.f
            hi = np.where(wide < 0.015, np.minimum(hi, wide), hi)  # a cable isn't as high as its plug
        hi = np.where(hi < 0.008, 0.004, hi)
        r, t = rays[here], hi[here]
        p = cam + r * ((base + t - cam[2]) / r[:, 2])[:, None]
        # The side turned to the camera shows too. Taken for a part of the top, it makes the thing reach too far this way; and what is
        # seen just past the top, taken to lie on the floor, too far that way. Its outline is where the two agree.
        q = cam + r * ((base - cam[2]) / r[:, 2])[:, None]
        on_floor = np.unique(np.round(q[:, :2] / CELL).astype(int), axis=0)
        low = on_floor.min(0) - 3
        grid = np.zeros(on_floor.max(0) - low + 4, np.uint8)
        grid[tuple((on_floor - low).T)] = 1
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        c = np.round(p[:, :2] / CELL).astype(int) - low
        k = (c >= 0).all(1) & (c < grid.shape).all(1)
        k[k] = grid[tuple(c[k].T)] > 0
        if k.mean() > 0.2:
            p = p[k]
        key = np.unique(np.round(p[:, :2] / CELL).astype(int), axis=0, return_inverse=True)
        cells, inv = key[0], key[1].ravel()
        top = np.full(len(cells), -1.0)
        np.maximum.at(top, inv, p[:, 2])
        if len(cells) * CELL**2 < 4e-4:  # 4 cm2
            return None
        rgb = _main_colour(rgb[here])
        return Thing(np.c_[cells * CELL, top], base, rgb, float(np.median(z[here])), deep=bool(deep))


def _main_colour(px):
    """The colour most of it has: the middle of the largest of up to three groups."""
    import cv2

    px = px.astype(np.float32)
    if len(px) < 60:
        return np.median(px, axis=0)
    cv2.setRNGSeed(0)
    _, lab, mid = cv2.kmeans(px[:: max(1, len(px) // 2000)], 3, None, (3, 20, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    return mid[np.bincount(lab.ravel(), minlength=3).argmax()]


def _boxes(lab, cnt):
    from scipy.ndimage import find_objects

    for s in find_objects(lab, cnt - 1):
        yield (s[1].start, s[0].start, s[1].stop, s[0].stop) if s else (0, 0, 1, 1)


def merge(looks, near=0.04) -> list[Thing]:
    """One list from several pictures. Of the sightings of one thing the nearest whole one counts, or else the one that
    shows most of it."""
    from scipy.spatial import cKDTree

    all_ = [t for look in looks for t in look]
    trees = [cKDTree(t.top[:, :2]) for t in all_]
    group = list(range(len(all_)))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for i, a in enumerate(all_):
        for j in range(i):
            b = all_[j]
            if abs(a.base - b.base) > 0.05 or np.hypot(*(a.center - b.center)) > 0.6:
                continue
            k, o = (i, j) if len(a.top) < len(b.top) else (j, i)
            if np.mean(trees[o].query(all_[k].top[:, :2], distance_upper_bound=near)[0] < near) > 0.5:
                group[root(i)] = root(j)
    out = []
    for g in sorted({root(i) for i in range(len(all_))}):
        same = [all_[i] for i in range(len(all_)) if root(i) == g]
        whole = [t for t in same if not t.cut]
        best = min(whole, key=lambda t: (not t.deep, t.dist)) if whole else max(same, key=lambda t: len(t.top))
        best.looks = len(same)
        out.append(best)
    return out


def tell_apart(things, catalogue, limit=1.0) -> dict:
    """Which thing of the household each is: {index: (id, cost)}, lower is surer; what is left out fits nothing. catalogue:
    {id: {"size": (length, width, height), "rgb": (r, g, b), "limp": bool}}. Each id is given at most once."""
    from scipy.optimize import linear_sum_assignment

    ids = list(catalogue)
    if not things or not ids:
        return {}
    C = np.full((len(things), len(ids)), 9.0)
    for i, t in enumerate(things):
        a, b, _ = t.outline()
        for j, k in enumerate(ids):
            C[i, j] = mismatch((a, b, t.height), t.rgb, catalogue[k], t.cut, t.deep)
    pairs = list(zip(*linear_sum_assignment(np.minimum(C, 3.0))))
    out = {int(i): (ids[j], float(C[i, j])) for i, j in pairs if C[i, j] < limit}
    for i, j in pairs:  # not quite like anything (in a dark corner, half hidden), but far more like this than like all else still free
        rest = [C[i, k] for k in range(len(ids)) if ids[k] not in {n for n, _ in out.values()} and C[i, k] > C[i, j] + 0.01]
        if limit <= C[i, j] < 1.6 * limit and C[i, j] + 0.4 < min(rest, default=9.0):
            out[int(i)] = ids[j], float(C[i, j])
    return out


def mismatch(size, rgb, entry, cut=False, deep=True) -> float:
    """0: just as in the catalogue. About 1: as far off as the same thing in another light and another fold may be."""
    a, b = _lab(np.array([[rgb]])).ravel(), _lab(np.array([[entry["rgb"]]], float)).ravel()
    # brightness depends on the light, the hue hardly
    colour = np.hypot((a[0] - b[0]) / 45, np.linalg.norm(a[1:] - b[1:]) / 25)
    want = np.r_[sorted(entry["size"][:2], reverse=True), entry["size"][2]]
    got = np.asarray(size, float)
    slack = np.array([0.35, 0.35, 0.6]) if entry.get("limp") else np.array([0.18, 0.22, 0.45])
    off = (got - want) / (slack * want + 0.02)
    if not deep:
        off[2] = 0
    if cut:  # may well be longer than what shows
        off[:2] = np.maximum(off[:2], 0)
    return float(np.hypot(colour, 0.6 * np.linalg.norm(off)))
