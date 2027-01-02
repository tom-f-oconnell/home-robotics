"""The clothes in an open drawer, from one picture with depth and nothing else: no labels from the simulator.

    python sim/clothes_storage/storage_map.py --eyes        scores a whole look round, as for the labelled pictures

The robot knows its dresser (where the drawer is, how deep it is) and how big each kind of clothing is once folded, because it
folds them all the same way. It doesn't know a garment's colour, only that cloth of one piece has one hue.

1. What hasn't the hue of the drawer's wood is cloth, and so is what has that hue but stands out from the floor in depth.
2. Cloth of one hue that hangs together is a piece, or several of the same colour side by side. A light band (collar,
   waistband) goes with the cloth beside it, and says which way the piece faces.
3. Each piece's upper face, as a rectangle seen from above at the height that the depth gives, is compared with the sizes of
   all kinds of clothing, flat and standing. What lies under something else shows too little of itself and doesn't count.
4. Kinds are decided per column of clothes and for the whole dresser at once: one column holds one kind, and each kind has
   one column. Sizes differ by as little as 1 to 4 cm, so that a single piece often isn't enough.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

import dresser as dr
import storage_map as sm

WOOD = np.array([0.30, 0.03, -0.33])  # the hue of the drawers' floors (hue_of), which the robot has seen empty
SD, SD_TOP = 0.007, 0.007  # m, how well sides and height are measured
WORST = 14.0  # misfit from which on a piece says nothing
NONE = 25.0  # misfit of a column that is none of the kinds


@dataclass
class Piece:
    centre: np.ndarray  # drawer frame, x y
    size: np.ndarray  # along x and y, before the turn
    yaw: float
    top: float
    bands: list  # of its light bands: the middle, as shares of the size from the centre, and how long it is along x and y (m)
    mask: np.ndarray  # its pixels
    fits: list  # kinds(...)


def hue_of(rgb):
    """Colour without brightness, so that a shadow doesn't change it."""
    c = np.log(cv2.GaussianBlur(rgb, (0, 0), 1.0).astype(np.float32) + 8)
    light = c.mean(-1)
    return c - light[..., None], np.exp(light) - 8


def rectangle(p):
    """Smallest rectangle around points (n, 2), at up to 12 degrees off square: (middle, size, turn)."""
    best = None
    for a in np.radians(np.arange(-12, 13, 1)):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = p @ R
        lo, hi = np.percentile(q, 0.7, 0), np.percentile(q, 99.3, 0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = area, R @ (lo + hi) / 2, (hi - lo) * 1.014, a
    return best[1:]


def kinds(size, top):
    """{(kind, style): (misfit, how many side by side, turned)} for a block of this size and height."""
    out = {}

    def add(key, e, n, turned):
        if key not in out or e < out[key][0]:
            out[key] = float(e), n, turned

    for kind, (flat, filed, _) in dr.TYPES.items():
        w, l, t = flat
        for turned in (False, True):
            fx, fy = (l, w) if turned else (w, l)
            for n in (1, 2, 3):  # of one colour, one behind the other, 1.2 cm apart
                hy = n * fy + (n - 1) * 0.012
                layers = max(1, round(top / (t + 0.001)))
                if hy < dr.IN_D:
                    add((kind, "flat"), ((size[0] - fx) / SD) ** 2 + ((size[1] - hy) / SD) ** 2
                        + ((top - layers * (t + 0.001)) / SD_TOP) ** 2 + 2 * (n - 1), n, turned)
        w, h, t = filed
        for n in range(1, 13):
            deep = n * t + (n - 1) * 0.006
            if deep < dr.IN_D:
                add((kind, "filed"), ((size[0] - w) / SD) ** 2 + ((size[1] - deep) / SD) ** 2 + ((top - h) / SD_TOP) ** 2 + 0.5 * (n - 1), n, False)
    return out


class Look:
    """One open drawer. f: the Frame; o: where the drawer's frame is, as far as the robot knows; part: (left, top) of the
    piece of the picture that f holds, if it isn't the whole."""

    def __init__(self, f, o, drawer, part=(0, 0), whole=None):
        self.drawer = drawer
        H, W = whole or f.depth.shape
        if whole is None:  # only where the drawer is
            box = f.project(np.array([o + [a, b, z] for a in (-0.4, 0.4) for b in (-0.22, 0.22) for z in (0, 0.17)]))
            lo, hi = (np.clip(v, 0, [W, H]).astype(int) for v in (box.min(0) - 10, box.max(0) + 10))
            part, rgb, z = lo, f.rgb[lo[1]:hi[1], lo[0]:hi[0]], f.depth[lo[1]:hi[1], lo[0]:hi[0]]
        else:
            rgb, z = f.rgb, f.depth
        h, w = z.shape
        v, u = np.mgrid[:h, :w]
        self.rays = np.stack([(u + part[0] + 0.5 - W / 2) / f.f, (v + part[1] + 0.5 - H / 2) / f.f, np.ones((h, w))], -1) @ f.R.T
        self.eye = f.pos - o
        self.rgb = rgb = np.ascontiguousarray(rgb)
        hole = z <= 0
        if hole.any() and not hole.all():  # no depth there: as the nearest place that has some
            near = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
            z = z[tuple(near)]
        z = cv2.medianBlur(z.astype(np.float32), 5)
        self.p = self.eye + self.rays * z[..., None]
        self.hue, self.light = hue_of(rgb)
        self.pieces = []
        self._cut()

    def at(self, height):
        """Where every pixel's ray meets the level at this height: x, y in the drawer's frame."""
        return self.eye[:2] + self.rays[..., :2] * ((height - self.eye[2]) / self.rays[..., 2])[..., None]

    def _cut(self):
        p, hue = self.p, self.hue
        inside = (np.abs(p[..., 0]) < dr.IN_W / 2 - 0.008) & (p[..., 1] > -dr.IN_D / 2 + 0.008) & (p[..., 1] < dr.IN_D / 2 - 0.004) & (p[..., 2] < 0.19)
        # The drawer's own wood first: what has its hue and isn't high. Depth can be out by 2 cm down there, so that
        # it's set right by the floor, which the robot knows the height of.
        woody = np.linalg.norm(hue - WOOD, axis=-1) < 0.2
        floor = inside & woody & (np.abs(p[..., 0]) < dr.IN_W / 2 - 0.03) & (p[..., 1] < dr.IN_D / 2 - 0.04) & (p[..., 2] < 0.035)
        if floor.sum() > 2000:
            q = p[floor][:: max(1, int(floor.sum()) // 5000)]
            A = np.c_[np.ones(len(q)), q[:, :2]]
            keep = np.ones(len(q), bool)
            for _ in range(4):
                fit = np.linalg.lstsq(A[keep], q[keep][:, 2], rcond=None)[0]
                keep = np.abs(A @ fit - q[:, 2]) < 0.008
                if keep.sum() < 500:
                    break
            p[..., 2] -= fit[0] + p[..., 0] * fit[1] + p[..., 1] * fit[2]
        edge = (np.abs(p[..., 0]) > dr.IN_W / 2 - 0.03) | (p[..., 1] > dr.IN_D / 2 - 0.03)
        high = ndimage.binary_opening(inside & woody & ~edge & (p[..., 2] > 0.018), iterations=8)
        cloth = ndimage.binary_opening((inside & ~woody) | high, iterations=2)
        self.cloth = cloth
        band = cloth & (np.linalg.norm(hue, axis=-1) < 0.16) & (self.light > 88)
        plain = cloth & ~band
        if plain.sum() < 200:
            return
        # the hues there are, and the pixels of each that hang together
        x = hue[plain]
        cv2.setRNGSeed(0)
        _, lab, mid = cv2.kmeans(x[:: max(1, len(x) // 20000)].copy(), min(8, len(x)), None, (3, 30, 1e-3), 3, cv2.KMEANS_PP_CENTERS)
        group = list(range(len(mid)))
        for a in range(len(mid)):
            for b in range(a):
                if np.linalg.norm(mid[a] - mid[b]) < 0.22:
                    group = [group[b] if g == group[a] else g for g in group]
        of = np.full(cloth.shape, -1)
        of[plain] = np.array(group)[np.argmin(np.linalg.norm(x[:, None] - mid[None], axis=-1), 1)]
        parts = []  # (mask, group, whether it's only a strip, as the hem beyond a light band is)
        for g in sorted(set(group)):
            lab, n = ndimage.label(ndimage.binary_opening(of == g, iterations=1))
            for i, k in enumerate(np.bincount(lab.ravel())[1:], 1):
                if k > 60:
                    part = lab == i
                    size = rectangle(self.at(max(0.0, float(np.median(self.p[..., 2][part]))))[part])[1]
                    parts.append((part, g, size.min() < 0.03 and size.max() > 3 * size.min()))
        if not any(not strip for _, _, strip in parts):
            return
        # every bit of a light band goes to the cloth that is nearest to it
        owner = np.zeros(cloth.shape, int)
        for i, (m, _, strip) in enumerate(parts, 1):
            if not strip:
                owner[m] = i
        far, at = ndimage.distance_transform_edt(owner == 0, return_indices=True)
        mine = np.where(ndimage.binary_opening(band) & (far < 40), owner[tuple(at)], 0)
        whole = {i: m | (mine == i) for i, (m, _, strip) in enumerate(parts, 1) if not strip}
        for m, g, strip in parts:  # and a strip to the band of its own colour that it borders on
            if strip:
                ring = ndimage.binary_dilation(m, iterations=5)
                touch = {i: int((ring & (mine == i)).sum()) for i in whole if parts[i - 1][1] == g}
                if touch and max(touch.values()) > 20:
                    whole[max(touch, key=touch.get)] |= m
        for i, m in whole.items():
            lab, n = ndimage.label(mine == i)
            bands = [lab == k for k in range(1, n + 1) if (lab == k).sum() > 25]
            if got := self._piece(ndimage.binary_closing(m, iterations=3) & cloth, bands):
                self.pieces.append(got)

    def _piece(self, mask, bands):
        inner = ndimage.binary_erosion(mask, iterations=3)
        h = self.p[..., 2][inner if inner.sum() > 40 else mask]
        top = float(np.percentile(h, 85))
        top = float(np.median(h[h > top - 0.012]))  # its upper face, not its front
        face = mask & (self.p[..., 2] > top - 0.014)
        if face.sum() < 60:
            return None
        xy = self.at(top)
        mid, size, yaw = rectangle(xy[face])
        if size.min() < 0.015:
            return None
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        at = [((np.median(q, 0) - mid) @ R / size, np.ptp(np.percentile(q @ R, (3, 97), 0), 0)) for q in (xy[b] for b in bands)]
        return Piece(mid, size, yaw, top, at, mask, kinds(size, top))

    def columns(self):
        """The pieces, sorted into columns by where they are from left to right."""
        out = []
        for q in sorted(self.pieces, key=lambda q: q.centre[0] - q.size[0] / 2):
            a, b = q.centre[0] - q.size[0] / 2, q.centre[0] + q.size[0] / 2
            if out and a < out[-1][1] - 0.02:
                out[-1][0].append(q)
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([[q], b])
        return [c for c, _ in out]


def misfit(column, kind, style):
    """How badly the pieces of a column fit one kind: the middle of what its better seen pieces say."""
    e = np.array([min(q.fits[kind, style][0], WORST) if (kind, style) in q.fits else WORST for q in column])
    area = np.array([np.prod(q.size) for q in column])
    return float((e * area).sum() / area.sum())


def name(looks):
    """[(Look, column, kind, style)] for all drawers at once."""
    cols = [(k, c) for k in looks for c in k.columns()]
    if not cols:
        return []
    names = list(dr.TYPES)
    cost = np.zeros((len(cols), len(names)))
    how = {}
    for i, (_, c) in enumerate(cols):
        for j, t in enumerate(names):
            cost[i, j], how[i, j] = min((misfit(c, t, s), s) for s in ("flat", "filed"))
    spare = np.full((len(cols), len(cols)), NONE)
    out = []
    for i, j in zip(*linear_sum_assignment(np.hstack([cost, spare]))):
        if j < len(names) and cost[i, j] < WORST - 0.5:
            out.append((*cols[i], names[j], how[i, j]))
    return out


def views(looks):
    """{drawer: storage_map.View}, as storage_map.look gives from labels."""
    found = name(looks)
    out = {}
    for k in looks:
        height, owner = np.full((sm.NX, sm.NY), np.nan), np.full((sm.NX, sm.NY), "", dtype=object)
        p = k.p
        ok = (np.abs(p[..., 0]) < dr.IN_W / 2) & (np.abs(p[..., 1]) < dr.IN_D / 2) & (p[..., 2] > -0.02) & (p[..., 2] < 0.2)
        ij = np.floor((p[ok][:, :2] + [dr.IN_W / 2, dr.IN_D / 2]) / sm.CELL).astype(int)
        cells = ij[:, 0] * sm.NY + ij[:, 1]
        z = p[ok][:, 2]
        order = np.argsort(cells, kind="stable")
        for c in np.split(order, np.flatnonzero(np.diff(cells[order])) + 1):
            if len(c) > 3:
                height[divmod(cells[c[0]], sm.NY)] = max(0.0, np.percentile(z[c], 60))
        # no cloth seen there: the floor
        seen = []
        for look, column, kind, style in found:
            if look is not k:
                continue
            for q in column:
                e, n, turned = q.fits.get((kind, style), (WORST, 1, False))
                R = np.array([[np.cos(q.yaw), -np.sin(q.yaw)], [np.sin(q.yaw), np.cos(q.yaw)]])
                gx, gy = np.meshgrid((np.arange(sm.NX) + 0.5) * sm.CELL - dr.IN_W / 2, (np.arange(sm.NY) + 0.5) * sm.CELL - dr.IN_D / 2, indexing="ij")
                u = np.abs((np.stack([gx, gy], -1) - q.centre) @ R)
                # single readings on dark cloth are up to 3 cm too high: what is of one piece with the rest of it counts as level with it
                mine = np.bincount(cells[q.mask[ok]], minlength=sm.NX * sm.NY) > 0.5 * np.bincount(cells, minlength=sm.NX * sm.NY)
                on = (u < q.size / 2).all(-1) & ~((height > q.top + 0.012) & ~mine.reshape(sm.NX, sm.NY))
                owner[on], height[on] = kind, q.top
                if e >= WORST:
                    continue  # mostly hidden: no telling which way it faces
                step = q.size[1] / n
                for i in range(n):
                    y = (i + 0.5) * step - q.size[1] / 2
                    face = None
                    if style == "flat":
                        best = None
                        for b, long in q.bands:
                            v = np.array([b[0], (b[1] * q.size[1] - y) / step])
                            a = int(long[0] > long[1])  # it runs along one end of the garment, so it's shorter the other way
                            if 0.2 < abs(v[a]) < 0.6 and abs(v[1 - a]) < 0.6 and (best is None or long.max() > best[0]):
                                best = long.max(), (("right", "left"), ("back", "front"))[a][int(v[a] > 0)]
                        face = best and best[1]
                    seen.append(sm.Seen(kind, q.centre + R @ [0, y], (float(q.size[0]), float(step)), q.top, style, face, float(q.yaw), int(q.mask.sum() / n)))
        out[k.drawer] = sm.View(k.drawer, seen, height, owner)
    return out


def look_round(world, seed=0):
    """Looks into every drawer like storage_map.learn, but goes by the camera alone: {drawer: View}, and the Sight's log.
    The drawers are still slid open for it, a little less far than it thinks."""
    from tray_eyes import Sight
    from vision.camera import Camera

    s = Sight(world, seed)
    cam = Camera(s.bm, "head_cam", seed=seed)
    rng = np.random.default_rng([seed, 5])
    try:
        s.since = 9.0  # look for its own place whatever the way driven
        s.eyes(None)
        looks = []
        for i in range(len(dr.FLOORS)):
            world.open_now(i, dr.OPEN - rng.uniform(0, 0.012))
            sm.aim_head(world, s.world.drawer_pose(i)[0] + [0, -dr.OPEN, 0.05])
            s.refresh()
            s.pulled(i, dr.OPEN)
            s.find_drawer(i)
            looks.append(Look(cam.see(s.bd), s.world.drawer_pose(i)[0], i))
            world.open_now(i, 0.0)
            s.opened[i] = 0.0
            s._places()
        return views(looks), s.summary()
    finally:
        cam.close()
        s.close()
