"""Find a garment lying on a table and its six points (shoulders, sleeve ends, hem corners; or
waistband corners, crotch sides, leg ends) in one picture from the head camera.

1. from_above(): the picture as it would look from straight above, using the known height of the table.
2. Table.outline(): the garment's outline, as what differs from a picture of the empty table. Shadows
   are told from cloth by their colour; the robot's own arms are left out.
3. points_in(): a small network marks the six points on it. It sees only the outline, never colour
   or cloth, so simulated and real garments look the same to it. It was trained on outlines of
   1,080 synthetic garments, flat and partly folded (sim/laundry_folding/train_points.py).

Nothing here knows about the simulator. The robot has to know where the table is, needs one
picture of it empty, and has to be told whether it is looking at a top or at trousers. (The dish
detector's outlines, SlimSAM, were tried first: they took in shadows and table and left out sleeves.)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

NET = Path(__file__).with_name("garment_points.onnx")
SIDE = 160  # px, the network's picture
MARGIN = 0.06  # of it left free around the outline
RES = 0.004  # m per pixel seen from above
CLOTH = 0.008  # m, cloth surface above the table, about
SPAN = (0.0, 2.2, -1.3, 1.3)  # m, world x and y seen from above


@dataclass
class Points:
    p: np.ndarray  # (6, 2) m, world x and y, on the garment's outline
    sure: np.ndarray  # (6,) 0..1, how much of the network's belief lies close to the point
    seen: np.ndarray  # the outline from above, uint8


def from_above(frame, im, z, empty=0):
    """A picture `im` taken with `frame`'s camera, as the plane at height z looks from straight above.
    Its pixel (0, 0) is at world SPAN[1], SPAN[3]; x falls with the row, y with the column (so it isn't mirrored)."""
    x0, x1, y0, y1 = SPAN
    q = np.array([[0.45, 0.4], [0.45, -0.4], [1.1, -0.6], [1.1, 0.6]])  # four places surely in front of the camera
    uv = frame.project(np.c_[q, np.full(4, z)]).astype(np.float32)
    px = np.c_[(y1 - q[:, 1]) / RES, (x1 - q[:, 0]) / RES].astype(np.float32)
    H = cv2.getPerspectiveTransform(px, uv)
    return cv2.warpPerspective(im, H, (round((y1 - y0) / RES), round((x1 - x0) / RES)),
                               flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderValue=empty)


def height_map(views, margin=4):
    """Height (world z, m) of what the head camera's depth shows, on the same grid as from_above(); nan where there is no reading.
    views: [(Frame, own)]; the robot's own arms are left out, and `margin` pixels around them."""
    x0, x1, y0, y1 = SPAN
    n = round((x1 - x0) / RES), round((y1 - y0) / RES)
    maps = []
    for frame, own in views:
        see = np.ones(frame.depth.shape, bool) if own is None else cv2.dilate(own.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) == 0
        p = frame.points(see)
        v, u = np.floor((x1 - p[:, 0]) / RES).astype(int), np.floor((y1 - p[:, 1]) / RES).astype(int)
        ok = (v >= 0) & (u >= 0) & (v < n[0]) & (u < n[1])
        k, h = v[ok] * n[1] + u[ok], p[ok, 2]
        o = np.lexsort((h, k))
        k, h = k[o], h[o]
        cell, first, many = np.unique(k, return_index=True, return_counts=True)
        m = np.full(n, np.nan)
        m.ravel()[cell] = h[first + many // 2]  # the middle one
        maps.append(m)
    out = maps[0]
    for m in maps[1:]:
        both = np.isfinite(out) & np.isfinite(m)
        out = np.where(both, 0.5 * (out + m), np.where(np.isfinite(out), out, m))
    return out


def _smooth(h, by):
    """Gaussian mean over the cells that have a reading, `by` cells wide; nan where there is none near."""
    w = cv2.GaussianBlur(np.isfinite(h).astype(np.float32), (0, 0), by)
    return np.where(w > 0.05, cv2.GaussianBlur(np.nan_to_num(h).astype(np.float32), (0, 0), by) / np.maximum(w, 0.05), np.nan)


class Table:
    """The folding table as the robot knows it: where it is, and how it looks with nothing on it."""

    def __init__(self, views, area, z):
        """views: pictures of the empty table, each (Frame, own); area: (x0, x1, y0, y1) in m, z: height (world).
        own (or None): the pixels where the robot sees its own arms; it knows their shape and joint angles. One view is
        enough if it shows the whole table; otherwise the head turns, and what one doesn't show comes from the next."""
        self.area, self.z = area, z
        self.look, out = self._joined(views, z)
        if out.any():
            self.look = cv2.inpaint(self.look, (out * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
        v, u = np.mgrid[:self.look.shape[0], :self.look.shape[1]]
        x, y = SPAN[1] - v * RES, SPAN[3] - u * RES
        e = 0.006  # the very edge isn't sure
        self.bare = _smooth(height_map(views), 4) if any(f.depth.any() for f, _ in views) else None
        self.on = (x > area[0] + e) & (x < area[1] - e) & (y > area[2] + e) & (y < area[3] - e)

    @staticmethod
    def _joined(views, z):
        """(the pictures as one from above, what none of them shows)."""
        im = out = None
        for frame, own in views:
            see = np.full(frame.rgb.shape[:2], 255, np.uint8)
            if own is not None:
                see[cv2.dilate(own.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0] = 0
            a, no = from_above(frame, frame.rgb, z), from_above(frame, see, z) < 250
            if im is None:
                im, out = a, no
            else:
                im[out & ~no] = a[out & ~no]
                out &= no
        return im, out

    def above(self, views, by=1.5, margin=4):
        """How high (m) what lies on the table now is, on the grid of from_above(); nan: not seen. By subtracting the empty table, seen
        the same way, a camera that sits a little askew doesn't matter. A few mm good on a pile; one layer is lost in the noise."""
        return _smooth(height_map(views, margin) - self.bare, by)

    def outline(self, views):
        """The garment lying on the table, from above (uint8, 0 or 255), or None."""
        im, hid = self._joined(views, self.z + CLOTH)
        a, b = (cv2.GaussianBlur(x, (0, 0), 1.0).astype(np.float32) + 4 for x in (im, self.look))
        known = self.on & ~hid
        if known.sum() < 100:
            return None
        # A shadow, or a lamp switched on, scales all three colours alike; another material doesn't.
        r = np.log(a / b)
        light = r.mean(-1)
        hue = np.linalg.norm(r - light[..., None], axis=-1) * np.minimum(b.mean(-1), a.mean(-1)) / 128
        differs = known & (hue > 0.06)
        bright = known & ~differs & ((light > 0.12) | (light < -0.9))  # lighter than the table, or far darker than a shadow
        sure = differs | bright
        if sure.sum() * RES**2 < 0.01:  # m2: a garment of the table's own hue, or none
            sure = known & (np.abs(light) > 0.12)
            if sure.sum() * RES**2 < 0.01:
                return None
        sure = cv2.morphologyEx(sure.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        lab = np.where(sure, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        lab[cv2.erode(sure.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = cv2.GC_FGD
        near = cv2.dilate(sure.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        lab[~near] = cv2.GC_BGD
        lab[~self.on] = cv2.GC_BGD
        v, u = np.nonzero(self.on)
        box = slice(v.min(), v.max() + 1), slice(u.min(), u.max() + 1)
        part, win = lab[box].copy(), np.ascontiguousarray(im[box])
        # hidden places count as neither: they get the colour of the table and are filled in afterwards
        part[hid[box]] = cv2.GC_BGD
        if (part == cv2.GC_FGD).any():
            cv2.setRNGSeed(0)
            cv2.grabCut(win, part, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
        m = np.zeros(lab.shape, np.uint8)
        m[box] = np.isin(part, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if hid.any():  # behind an arm: as the nearest place in view
            to_m = cv2.distanceTransform(1 - (m & ~hid), cv2.DIST_L2, 5)
            to_t = cv2.distanceTransform(1 - ((m == 0) & known).astype(np.uint8), cv2.DIST_L2, 5)
            m[hid & self.on] = (to_m < to_t)[hid & self.on]
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, parts, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None
        # An arm across a sleeve cuts it in two, so keep every piece that isn't a speck and has the garment's hue.
        # Without the second rule the dark shadow of a gripper beside the garment counts as cloth.
        tint = r - light[..., None]
        main = 1 + int(st[1:, 4].argmax())
        of = np.median(tint[parts == main], 0)
        keep = [main]
        for i in range(1, n):
            if i != main and st[i, 4] > 0.02 * st[main, 4]:
                if np.linalg.norm(of) < 0.15 or np.median(tint[parts == i], 0) @ of > 0.5 * of @ of:
                    keep.append(i)
        return np.isin(parts, keep).astype(np.uint8) * 255


def fit_picture(m, side=SIDE, margin=MARGIN):
    """Scale an outline to fill the network's picture. Returns it and the 2x3 map from old pixels to new."""
    x, y, w, h = cv2.boundingRect(m)
    k = side * (1 - 2 * margin) / max(w, h, 1)
    A = np.array([[k, 0, side / 2 - 0.5 - k * (x + w / 2 - 0.5)], [0, k, side / 2 - 0.5 - k * (y + h / 2 - 0.5)]])
    return cv2.warpAffine(m, A, (side, side), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR), A


@lru_cache
def _net():
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("HOMEBOT_VISION_THREADS", 0))
    return ort.InferenceSession(str(NET), so, providers=["CPUExecutionProvider"])


def read_maps(maps, first):
    """(6 points in pixels of the network's picture, how sure) from its heat maps for one outline."""
    pts, sure = [], []
    for a in maps[first:first + 6]:
        q = np.exp(a - a.max())
        q /= q.sum()
        v, u = np.unravel_index(q.argmax(), q.shape)
        r = 3
        v0, u0 = max(v - r, 0), max(u - r, 0)
        win = q[v0:v + r + 1, u0:u + r + 1]
        gv, gu = np.mgrid[v0:v0 + win.shape[0], u0:u0 + win.shape[1]]
        pts.append([(win * gu).sum() / win.sum(), (win * gv).sum() / win.sum()])
        sure.append(win.sum())
    return 2 * (np.array(pts) + 0.5) - 0.5, np.array(sure)


def _keep_ends(maps, first, up):
    """Shoulders or waistband only in the half toward `up` (x, y in the picture), hem or leg ends only in the other."""
    h, w = maps.shape[1:]
    v, u = np.mgrid[:h, :w]
    d = (u - (w - 1) / 2) * up[0] + (v - (h - 1) / 2) * up[1]
    out = maps.copy()
    out[first:first + 2, d < 0] = -1e3
    out[first + 4:first + 6, d > 0] = -1e3
    return out


def points_in(m, trousers: bool, turns=4, up=None):
    """The six points in pixels of the outline `m` (uint8), and how sure. up: the direction (x, y in pixels) the collar or
    waistband points, if known roughly; a skirt or a folded strip looks much the same the other way up. The outline is shown to the
    network at several angles, and each point is the middle one of the answers."""
    h, w = m.shape
    ps, ss = [], []
    ims, back = [], []
    x, y, bw, bh = cv2.boundingRect(m)
    k = 256 / max(bw, bh, 1)
    for t in range(turns):
        A = cv2.getRotationMatrix2D((x + bw / 2, y + bh / 2), 360 * t / turns, k)
        A[:, 2] += 200 - np.array([x + bw / 2, y + bh / 2])
        im = cv2.warpAffine(m, A, (400, 400), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        im, B = fit_picture(im)
        ims.append(im)
        back.append(np.linalg.inv(np.vstack([B, [0, 0, 1]]) @ np.vstack([A, [0, 0, 1]])))
    out = _net().run(None, {"outline": np.array(ims, np.float32)[:, None] / 255})[0]
    for maps, C in zip(out, back):
        if up is not None:
            maps = _keep_ends(maps, 6 if trousers else 0, np.linalg.solve(C[:2, :2], up))
        p, s = read_maps(maps, 6 if trousers else 0)
        ps.append(p @ C[:2, :2].T + C[:2, 2])
        ss.append(s)
    ps, ss = np.array(ps), np.array(ss)
    # per point, the answer the others agree with most, weighted by how sure they are
    d = np.linalg.norm(ps[:, None] - ps[None], axis=-1)
    votes = (np.exp(-(d / (0.04 * max(bw, bh))) ** 2) * ss[None]).sum(1)
    best = votes.argmax(0)
    near = d[best, :, np.arange(6)] < 0.05 * max(bw, bh)
    wt = near * ss.T + 1e-9
    p = (wt[:, :, None] * ps.transpose(1, 0, 2)).sum(1) / wt.sum(1)[:, None]
    # every point lies on the outline: a waistband corner well beside the cloth goes to the nearest place on it
    cloth = np.argwhere(m > 0)[:, ::-1]
    for i in (0, 1) if trousers else ():  # leg ends are marked where the outer edge and the hem would meet, often beside it
        d = np.linalg.norm(cloth - p[i], axis=1)
        if d.min() > 0.05 * max(bw, bh):
            p[i] = cloth[d.argmin()]
    return p, votes.max(0) / turns


def find(views, table: Table, trousers: bool, up=None) -> Points | None:
    """The garment on the table and its six points, or None if there is none to be seen. up: which way its collar or
    waistband points (world x, y), if known roughly."""
    m = table.outline(views)
    if m is None:
        return None
    p, s = points_in(m, trousers, up=None if up is None else (-up[1], -up[0]))
    return Points(np.c_[SPAN[1] - p[:, 1] * RES, SPAN[3] - p[:, 0] * RES], s, m)
