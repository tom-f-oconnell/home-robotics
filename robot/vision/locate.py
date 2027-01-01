"""From the outline of a dish in the picture to its pose on the counter.

The robot is assumed to know its own dishes: a catalogue of sizes per type (measured once
in a real home). For each type and way of resting (upright, upside down, on its side) the
catalogue shape is slid and turned on the surface until its outline in the picture matches
the detected one best. That needs the colour image, the camera's pose and the height of the
surface, not the dish's own depth, so it works for glasses and shiny cutlery too. Depth is
used for the height of the surface, for stacks, and to tell upright from upside down.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# detector word for each catalogue type
WORD = {"dinner_plate": "plate", "side_plate": "plate", "teaspoon": "spoon"}


@dataclass
class Located:
    type: str
    pos: np.ndarray  # world, body origin as in sim/dish_unloading/items.py
    R: np.ndarray
    resting: str  # "up", "down", "side" (hollow) or "flat"
    fit: float  # overlap of the outlines, 0 to 1
    score: float
    ranking: list = field(default_factory=list)  # (score, type, resting) of the alternatives


def _ring(r, z, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


def parts(kind, dims, handle=False, name=""):
    """Convex pieces (point sets, item frame) whose projected hulls make the outline."""
    if kind == "plate":
        r, t = dims
        return [np.r_[_ring(r, -t / 2), _ring(r, t / 2)]]
    if kind == "hollow":
        rb, rt, h, w = dims
        out = [np.r_[_ring(rb, 0), _ring(rt, h)]]
        if handle:
            x0, x1 = rt - 0.004, rt + 0.040
            out.append(np.array([[x, y, z] for x in (x0, x1) for y in (-0.006, 0.006)
                                 for z in (h / 2 - 0.03, h / 2 + 0.03)]))
        return out
    L, wh, wd, lh = dims
    x0, x1, xe = -L / 2, L / 2 - lh, L / 2
    head = np.array([[x, y, 0] for x in (x1, xe) for y in (-wd / 2, wd / 2)])
    if "spoon" in name:
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        head = np.c_[(x1 + xe) / 2 + lh / 2 * np.cos(a), wd / 2 * np.sin(a), 0 * a]
    elif name == "fork":  # the tines count as one piece; the gaps are under a pixel wide
        head[:, 0] = [x1, x1, x1 + 0.88 * lh, x1 + 0.88 * lh]
    return [np.array([[x, y, 0] for x in (x0, x1) for y in (-wh / 2, wh / 2)]), head]


def _cross(a, b):
    """np.cross for two single vectors, 10 times as fast: fitting a cup does it 10,000 times."""
    (a0, a1, a2), (b0, b1, b2) = a, b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def _pose(kind, dims, resting, x, y, yaw, z0, roll=0.0):
    """World pose of an item resting on height z0. roll: of a cup on its side, about its
    axis; 0 is handle up."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if kind == "plate":
        return np.array([x, y, z0 + dims[1] / 2]), Rz
    if kind == "hollow":
        rb, rt, h, _ = dims
        if resting == "up":
            return np.array([x, y, z0]), Rz
        if resting == "down":
            return np.array([x, y, z0 + h]), Rz @ np.diag([1.0, -1.0, -1.0])
        # on its side: axis along yaw; x, y is the middle of the axis
        lean = np.arcsin(np.clip((rt - rb) / h, -1, 1))
        ax = np.array([c * np.cos(lean), s * np.cos(lean), np.sin(lean)])
        side = _cross((0, 0, 1.0), ax)
        side /= np.sqrt(side @ side)
        up = _cross(ax, side)
        up = np.cos(roll) * up + np.sin(roll) * side
        R = np.array([up, _cross(ax, up), ax]).T
        return np.array([x, y, z0 + (rb + rt) / 2]) - ax * h / 2, R
    return np.array([x, y, z0 + 0.004]), Rz


class Locator:
    def __init__(self, catalogue: dict, surface_z: float):
        """catalogue: type -> object with .kind, .dims and .handle (as dish_unloading.items
        ITEM_TYPES). surface_z: the counter's height, known from the map of the kitchen."""
        self.cat, self.z, self.plane = catalogue, surface_z, None
        self.parts = {t: parts(c.kind, c.dims, c.handle, t) for t, c in catalogue.items()}

    def outline(self, frame, t, pos, R, off, scale, shape):
        import cv2

        im = np.zeros(shape, np.uint8)
        for p in self.parts[t]:
            uv = (frame.project(p @ R.T + pos) - off) * scale
            hull = cv2.convexHull(uv.astype(np.float32))
            cv2.fillConvexPoly(im, np.round(hull * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        return im.astype(bool)

    def surface_under(self, frame, mask):
        """Height of whatever the item stands on, from the depth readings beside it, if they
        agree with the map to 3 cm; else the map's."""
        import cv2

        k = np.ones((3, 3), np.uint8)
        near = cv2.dilate(mask.astype(np.uint8), k, iterations=12) - cv2.dilate(mask.astype(np.uint8), k, iterations=5)
        p = frame.points(near > 0)
        p = p[np.abs(p[:, 2] - self.z) < 0.03]
        return self.z if len(p) < 200 else float(0.5 * self.z + 0.5 * np.median(p[:, 2]))

    def fit(self, frame, mask, t, resting, z0, yaw0=None, roll=0.0):
        """Best (overlap, pos, R) of type t resting that way on height z0."""
        from scipy.optimize import minimize

        c = self.cat[t]
        v, u = np.nonzero(mask)
        lo = np.array([u.min(), v.min()], float)
        hi = np.array([u.max(), v.max()], float)
        pad = 0.25 * max(hi - lo) + 6
        off = lo - pad
        scale = min(1.5, 160 / (max(hi - lo) + 2 * pad))
        shape = tuple(int(np.ceil(x)) for x in ((hi - lo + 2 * pad) * scale)[::-1])
        iv, iu = np.indices(shape)
        su = np.clip(np.round(iu / scale + off[0]).astype(int), 0, mask.shape[1] - 1)
        sv = np.clip(np.round(iv / scale + off[1]).astype(int), 0, mask.shape[0] - 1)
        target = mask[sv, su]
        half = 0.004  # height of the item's middle
        if c.kind == "plate":
            half = c.dims[1] / 2
        elif c.kind == "hollow":
            half = c.dims[1] if resting == "side" else c.dims[2] / 2
        ground = frame.on_plane(np.c_[u, v][:: max(1, len(u) // 400)], z0 + half)[:, :2]
        mid = (ground.max(0) + ground.min(0)) / 2 if c.kind != "cutlery" else ground.mean(0)
        if resting == "side":  # nearly as wide as long, so its long axis says little: try all round
            yaws = np.linspace(0, 2 * np.pi, 12, endpoint=False) if yaw0 is None else yaw0 + np.radians([-70, -35, 0, 35, 70])
        elif c.kind == "cutlery":
            _, _, vt = np.linalg.svd(ground - ground.mean(0), full_matrices=False)
            a = np.arctan2(vt[0, 1], vt[0, 0])
            yaws = [a, a + np.pi]
            if yaw0 is not None:  # roughly known, so only the end nearer to it
                yaws = [max(yaws, key=lambda y: np.cos(y - yaw0))]
        elif c.handle:
            yaws = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        else:
            yaws = [0.0]

        size = np.count_nonzero(target)

        def loss(q):
            o = self.outline(frame, t, *_pose(c.kind, c.dims, resting, *q[:2], q[2] / 5 if len(q) > 2 else 0.0, z0, roll),
                             off, scale, shape)
            both = np.count_nonzero(o & target)
            return 1 - both / max(np.count_nonzero(o) + size - both, 1)

        turn = c.kind == "cutlery" or resting == "side" or c.handle
        # the third number is 5 x the angle, so that a step of 0.6 is about 7 degrees
        starts = [np.r_[mid, y * 5] if turn else mid for y in yaws]
        if c.handle and resting != "side":  # the handle is part of the outline: the cup is beside its middle
            starts = [np.r_[mid - 0.02 * np.array([np.cos(y), np.sin(y)]), y * 5] for y in yaws]
        if len(starts) > 2:  # a few steps from each, then finish the best two
            step = [0.01, 0.01, 1.0]
            starts = [minimize(loss, q0, method="Nelder-Mead", options=dict(
                initial_simplex=np.vstack([q0] + [q0 + e for e in np.diag(step)]), maxiter=18)).x for q0 in starts]
        starts = sorted(starts, key=loss)[:2]
        best = None
        for q0 in starts:
            sx = np.vstack([q0] + [q0 + d for d in np.diag([0.012, 0.012, 0.6][:len(q0)])])
            r = minimize(loss, q0, method="Nelder-Mead",
                         options=dict(initial_simplex=sx, xatol=2e-4, fatol=1e-3, maxiter=120))
            if best is None or r.fun < best.fun:
                best = r
        q = best.x
        return 1 - best.fun, *_pose(c.kind, c.dims, resting, *q[:2], q[2] / 5 if turn else 0.0, z0, roll)

    def _opening(self, frame, mask, t, resting, pos, R):
        """How well depth agrees with an open top (sees inside) or a closed one: -1 to 1,
        0 when there are too few readings, as on a glass."""
        c = self.cat[t]
        rb, rt, h, _ = c.dims
        top = pos[2] + (h if resting == "up" else 0)
        r = rt if resting == "up" else rb
        # look in over the near side: there the view goes deepest into an open cup
        near = frame.pos[:2] - pos[:2]
        near = 0.4 * r * near / np.linalg.norm(near)
        g = r * np.linspace(-0.35, 0.35, 7)
        q = np.array([[pos[0] + near[0] + a, pos[1] + near[1] + b, top] for a in g for b in g])
        uv = frame.project(q).round().astype(int)
        hh, w = frame.depth.shape
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < hh)]
        m = np.zeros_like(mask)
        m[uv[:, 1], uv[:, 0]] = True
        p = frame.points(m)
        if len(p) < 6:
            return 0.0
        inside = np.median(p[:, 2]) < top - 0.2 * h
        return 1.0 if inside == (resting == "up") else -1.0

    @staticmethod
    def _heights(frame, x0, y0, x1, y1):
        """World point of each pixel in a window, smoothed over 11 pixels, and which have one."""
        import cv2

        d = frame.depth[y0:y1, x0:x1].astype(np.float32)
        n = cv2.blur((d > 0).astype(np.float32), (11, 11))
        s = cv2.blur(d, (11, 11)) / np.maximum(n, 1e-6)
        # don't smooth across the edge of something
        s = np.where((np.abs(s - d) < 0.015) & (d > 0), s, d)
        v, u = np.indices(d.shape)
        p = frame.pos + frame.rays(np.c_[u.ravel() + x0, v.ravel() + y0]) * s.ravel()[:, None]
        return p.reshape(*d.shape, 3), d > 0

    def measure_surface(self, frame, x_span, y_span):
        """Measure where the empty parts of the surface appear in the depth picture (a plane),
        so that things standing on it are judged from there and not from the map. The camera's
        pose is not corrected with it: over the 0.8 m of counter in view, a depth camera's own
        slow errors tilt the plane by more (about 0.6 degrees) than the mounting is off."""
        self.plane = None
        c = frame.project([[x, y, self.z] for x in x_span for y in y_span])
        m = np.zeros(frame.depth.shape, bool)
        (u0, v0), (u1, v1) = np.maximum(c.min(0), 0).astype(int), np.maximum(c.max(0), 0).astype(int)
        m[v0:v1:4, u0:u1:4] = True
        p = frame.points(m)
        p = p[(p[:, 0] > x_span[0]) & (p[:, 0] < x_span[1]) & (p[:, 1] > y_span[0]) & (p[:, 1] < y_span[1])
              & (np.abs(p[:, 2] - self.z) < 0.04)]
        if len(p) < 500:
            return
        A = np.c_[p[:, :2] - frame.pos[:2], np.ones(len(p))]
        w = np.ones(len(p))
        for _ in range(15):  # things on the surface rise above it: weigh those down
            k = np.linalg.lstsq(A * w[:, None], p[:, 2] * w, rcond=None)[0]
            e = p[:, 2] - A @ k
            w = np.exp(-0.25 * (np.where(e > 0, e / 0.004, e / 0.008)) ** 2)
        self.plane = k, frame.pos[:2].copy()

    def _above(self, p):
        """Height of points above the measured surface, m."""
        if self.plane is None:
            return p[..., 2] - self.z
        k, o = self.plane
        return p[..., 2] - ((p[..., 0] - o[0]) * k[0] + (p[..., 1] - o[1]) * k[1] + k[2])

    def _raised(self, frame, box):
        """Outline of what stands out of the surface in `box`, from depth. The colour outline
        sometimes stops at an edge inside a bowl; this one doesn't."""
        import cv2

        x0, y0 = np.maximum(box[:2] - 4, 0).astype(int)
        x1, y1 = (box[2:] + 5).astype(int)
        x1, y1 = min(x1, frame.depth.shape[1]), min(y1, frame.depth.shape[0])
        p, ok = self._heights(frame, x0, y0, x1, y1)
        h, w = ok.shape
        k = np.ones((5, 5), np.uint8)
        up = cv2.medianBlur((ok & (self._above(p) > 0.009)).astype(np.uint8), 5)
        up = cv2.morphologyEx(up, cv2.MORPH_CLOSE, k, iterations=2)
        cs, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        full = np.zeros(frame.depth.shape, np.uint8)
        if cs:
            big = max(cs, key=cv2.contourArea)
            if cv2.contourArea(big) > 0.3 * h * w:
                cv2.drawContours(full, [big + [x0, y0]], -1, 1, cv2.FILLED)
        return full > 0

    def standing_out(self, frame, x_span, y_span):
        """Boxes around whatever is raised above that part of the surface, from depth alone,
        as Detections without a name. For things the detector doesn't recognise, e.g. a plain
        plate lying by itself. Misses glass, and cutlery (too flat and shiny)."""
        import cv2

        from .detector import PROMPTS, Detection

        c = frame.project([[x, y, self.z + h] for x in x_span for y in y_span for h in (0, 0.13)])
        hh, w = frame.depth.shape
        x0, y0 = np.clip(c.min(0), 0, [w, hh]).astype(int)
        x1, y1 = np.clip(c.max(0), 0, [w, hh]).astype(int)
        p, ok = self._heights(frame, x0, y0, x1, y1)
        up = self._above(p)
        on = ok & (up > 0.009) & (up < 0.3) \
            & (p[..., 0] > x_span[0]) & (p[..., 0] < x_span[1]) & (p[..., 1] > y_span[0]) & (p[..., 1] < y_span[1])
        up = cv2.medianBlur(on.astype(np.uint8), 7)
        up = cv2.morphologyEx(up, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(up)
        out = []
        for a, b, ww, h, area in st[1:]:
            if area > 800:
                box = np.array([a + x0, b + y0, a + x0 + ww, b + y0 + h], float)
                out.append(Detection("?", 0.1, box, [], {k: 0.1 for k in PROMPTS}))
        return out

    def _see_through(self, frame, mask, z0):
        """Share of the outline with no depth reading, or one at or below the surface: high
        for clear glass, which a stereo depth camera looks straight through."""
        import cv2

        m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        if m.sum() < 60:
            return 0.0
        v, u = np.nonzero(m)
        r = frame.rays(np.c_[u, v])
        dz = frame.depth[v, u]
        z = frame.pos[2] + r[:, 2] * dz
        return float(np.mean((dz == 0) | (z < z0 + 0.008)))

    def _box_overlap(self, frame, t, pos, R, box):
        uv = np.concatenate([frame.project(p @ R.T + pos) for p in self.parts[t]])
        a = np.r_[uv.min(0), uv.max(0)]
        i = np.prod(np.clip(np.minimum(a[2:], box[2:]) - np.maximum(a[:2], box[:2]), 0, None))
        return i / (np.prod(a[2:] - a[:2]) + np.prod(box[2:] - box[:2]) - i + 1e-9)

    def locate(self, frame, det, types=None, resting=None, z0=None, yaw0=None) -> Located | None:
        """Type and pose of a Detection. `types` and `resting` limit the possibilities when
        the robot knows them (it has just pushed that cup over)."""
        cands = []
        top_word = max(det.scores.values())
        # A mug that is known to be one: which way its handle points matters more than how well
        # it fills the detector's box, and depth inside it says little (see below).
        mug = bool(types) and len(types) == 1 and bool(self.cat[types[0]].handle)
        masks = [(m, False) for m in (*det.masks, self._raised(frame, det.box))]
        if mug:
            # outlines often stop at a mug's wall and leave the handle out
            for m, _ in list(masks):
                more = self._grown(frame, m, det.box) if m.sum() >= 40 else m
                if not any(g and (more & k).sum() > 0.98 * (more | k).sum() for k, g in masks):
                    masks.append((more, True))
        for mask, grown in masks:
            if mask.sum() < 40:
                continue
            surface = self.surface_under(frame, mask) if z0 is None else z0
            pts = frame.points(mask)
            clear = self._see_through(frame, mask, surface)
            tall = float(np.quantile(self._above(pts), 0.95)) if len(pts) > 100 else None
            for t in types or self.cat:
                c = self.cat[t]
                conf = det.scores.get(WORD.get(t, t), 0.0)
                # The detector mixes up round things (a plate seen at a low angle is a "bowl").
                # Their outlines and depth differ clearly, so all of them stay in the running.
                if c.kind != "cutlery":
                    conf = max(conf, 0.4 * max(det.scores.get(w, 0.0) for w in ("plate", "bowl", "mug", "glass")))
                if types is None and conf < 0.15 * top_word:
                    continue
                for rest in (resting if resting else ("up", "down", "side") if c.kind == "hollow" else ("flat",)):
                    z = surface
                    if c.kind == "plate" and len(pts) > 100 and z0 is None:
                        # a pile: the top one lies as high as the depth readings say
                        top = float(np.quantile(pts[:, 2], 0.8))
                        z = max(surface, top - c.dims[1]) if top - surface > 1.6 * c.dims[1] else surface
                    rolls = (0.0, 0.6, -0.6, 1.2, -1.2, 1.8, -1.8) if c.handle and rest == "side" and resting else (0.0,)
                    fit, pos, R = max((self.fit(frame, mask, t, rest, z, yaw0, r) for r in rolls), key=lambda q: q[0])
                    s = fit + 0.06 * np.log(max(conf, 1e-3) / top_word) + 0.03 * grown
                    # the shape should fill the box the detector drew, not an edge inside it
                    s += (0.05 if mug else 0.15) * self._box_overlap(frame, t, pos, R, det.box)
                    if tall is not None and t != "glass" and z == surface:  # as tall as it should be?
                        high = c.dims[1] if c.kind == "plate" else 0.008 if c.kind == "cutlery" else \
                            2 * max(c.dims[:2]) if rest == "side" else c.dims[2]
                        s -= 3.0 * min(max(abs(tall - high) - 0.008, 0.0), 0.08)
                    if c.kind == "hollow":
                        if not mug:
                            s += 0.10 * (1 if (t == "glass") == (clear > 0.35) else -1)
                        if t != "glass" and rest in ("up", "down") and not mug:
                            s += 0.05 * self._opening(frame, mask, t, rest, pos, R)
                        # Two cameras can't be relied on to see into a plain-coloured mug, and upright or
                        # upside down has the same outline: take it to be upright.
                        s += {"up": 0.12 if mug else 0.01, "side": -0.05}.get(rest, 0.0) if not resting else 0.0
                    cands.append((float(s), t, rest, float(fit), pos, R, self.z - surface if z0 is None and z == surface else 0.0))
        if not cands:
            return None
        cands.sort(key=lambda x: -x[0])
        s, t, rest, fit, pos, R, to_map = cands[0]
        # The depth's height fits this picture best (it shares the camera's error), but the
        # hand goes to heights in the map, which is closer to the truth.
        pos = pos + np.r_[0, 0, to_map]
        return Located(t, pos, R, rest, fit, s, [(round(x[0], 3), x[1], x[2]) for x in cands[:4]])

    @staticmethod
    def _grown(frame, mask, box):
        """The outline redrawn by colour (GrabCut), starting from `mask`, so that it takes in
        parts of the same colour beside it."""
        import cv2

        none = np.zeros_like(mask, bool)
        v, u = np.nonzero(mask)
        x0, y0, x1, y1 = (min(u.min(), box[0]), min(v.min(), box[1]), max(u.max(), box[2]), max(v.max(), box[3]))
        pad = 0.25 * max(x1 - x0, y1 - y0) + 4
        H, W = mask.shape
        x0, y0 = int(max(x0 - pad, 0)), int(max(y0 - pad, 0))
        x1, y1 = int(min(x1 + pad, W)), int(min(y1 + pad, H))
        win = np.ascontiguousarray(frame.rgb[y0:y1, x0:x1, :3]).astype(np.uint8)
        m = mask[y0:y1, x0:x1].astype(np.uint8)
        lab = np.where(m > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        lab[cv2.erode(m, np.ones((3, 3), np.uint8), iterations=3) > 0] = cv2.GC_FGD
        lab[:2], lab[-2:], lab[:, :2], lab[:, -2:] = (cv2.GC_BGD,) * 4
        if not (lab == cv2.GC_FGD).any():
            return none
        cv2.setRNGSeed(0)
        cv2.grabCut(win, lab, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        fg = ((lab == cv2.GC_FGD) | (lab == cv2.GC_PR_FGD)).astype(np.uint8)
        n, parts_, stats, _ = cv2.connectedComponentsWithStats(fg)
        if n < 2:
            return none
        out = none.copy()
        out[y0:y1, x0:x1] = parts_ == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        return out

    def locate_all(self, frame, dets, min_fit=0.6) -> list[Located]:
        """Every dish in the picture, once each: overlapping finds keep the best fit, and
        finds that no known dish fits are dropped."""
        found = [o for o in (self.locate(frame, d) for d in dets) if o is not None and o.fit >= min_fit]
        out: list[Located] = []
        for o in sorted(found, key=lambda o: -o.score):
            if all(self._apart(o, k) for k in out):
                out.append(o)
        return out

    def _apart(self, a, b):
        def line(o):
            c = self.cat[o.type]
            L = c.dims[0] if c.kind == "cutlery" else 0.0
            axis = o.R[:2, 0]
            return o.pos[:2] + np.linspace(-0.45, 0.45, 9)[:, None] * L * axis, \
                {"cutlery": 0.008, "plate": 0.6 * c.dims[0]}.get(c.kind, 0.02)

        (pa, ra), (pb, rb) = line(a), line(b)
        return np.linalg.norm(pa[:, None] - pb[None], axis=-1).min() > ra + rb
