"""Which floor is hard (wood, tiles, stone, vinyl) and which is carpet, a rug or a mat, from the head camera's colour pictures.

    kinds = FloorKind(xy0, (nx, ny), size=0.05)          # a grid of floor cells in the room
    kinds.look(frame, floor)                             # any number of pictures; floor: which of their pixels show floor, by the map
    kinds.hard()                                         # mask of cells that are surely hard. All else, not seen or not sure, may be carpet

How: square pieces of floor, 35 cm wide and 12 cm apart, are cut out of the picture and seen from straight above. A model trained on
photos and their captions (CLIP) turns each into 512 numbers, and a linear rule on those says how likely it is carpet. The rule was
fitted to 175 photographed materials (train_floor_kind.py). By itself it gets one patch in five of a chequered tile floor wrong, mostly
round table legs and in shadow, and takes some rugs for wood. So pieces that look alike are judged together, and the colours of each piece are
compared with those of the room's surest hard floor. Floor that is not clearly hard counts as carpet.

A thin flat rug is found as well as a thick one: height isn't used. From 2 m, stereo depth is off by more than a rug is thick.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from compute import job  # noqa: E402

CLIP = "Xenova/clip-vit-base-patch16"  # OpenAI's CLIP (MIT licence), for onnxruntime
SPAN, STEP = 0.35, 0.12  # m: how wide a piece is, and how far to the next
PX = 224  # what the model takes
COARSE = 4.5  # mm of floor per pixel, the long way: coarser than that says too little
SHOWS = 0.8  # a piece must show this much floor; what stands in front of the rest is painted over
ALIKE = 0.01  # how much (1 - cosine) two pieces may differ and still be judged together
GROUP = 0.085  # how unlike the pieces of one group may be, on average
SLOPE = 20  # floor counts as carpet if its kind (log odds) + SLOPE (other colours - a limit) is above 0, or its colours are TOO_OTHER above
OTHER, TOO_OTHER = (0.10, 0.40), 0.25  # the limit. Where it lies in between goes by how alike the room's own hard floor is: a grey mat on plain
# grey stone differs by 0.3, and so do two places of a patterned tile floor
CLEAR = 2.0  # how surely hard (log odds) the main floor counts, if the map says it is hard
SMALLEST = 0.15  # m2: no mat is smaller, as it would show here with its edges (a 40 x 50 cm one shows as 0.2)
BLUR = 0.10  # m: a cell goes by the pieces over it, the nearest counting most


@lru_cache
def _eyes():
    from .detector import _session

    return _session(CLIP, "onnx/vision_model.onnx")


@job(lane="eyes")
def embed(pieces: np.ndarray, batch: int = 16) -> np.ndarray:
    """(n, 224, 224, 3) pictures of floor from above -> (n, 512) unit vectors."""
    net, out = _eyes(), [np.zeros((0, 512), np.float32)]
    for k in range(0, len(pieces), batch):
        x = (pieces[k:k + batch].astype(np.float32) / 255 - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        e = net.run(None, {net.get_inputs()[0].name: x.transpose(0, 3, 1, 2).astype(np.float32)})[0]
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out)


@lru_cache
def _rule():
    z = np.load(Path(__file__).with_suffix(".npz"))
    return z["w"], float(z["c"])


def softness(vectors) -> np.ndarray:
    """Log odds that each piece is carpet, a rug or a mat, by itself."""
    w, c = _rule()
    return vectors @ w + c


def _colours_apart(small, sure) -> np.ndarray:
    """How much of each picture's colours, as a histogram, differs from the sure ones that are most like it: 0 none, 1 all. Lightness
    counts loosely, for shadows. Patterned tiles are like themselves, and a plain rug in one of their colours isn't."""
    import cv2
    from scipy.ndimage import gaussian_filter1d

    n = len(small)
    if not sure.any():
        return np.ones(n)
    lab = cv2.cvtColor((small.reshape(n, -1, 3) / 255).astype(np.float32), cv2.COLOR_RGB2LAB)
    b = np.floor((lab + [0, 128, 128]) / 8).astype(int).clip(0, [13, 31, 31])
    used, ab = np.unique(b[..., 1] * 32 + b[..., 2], return_inverse=True)
    h = np.zeros((n, 14, len(used)), np.float32)
    np.add.at(h, (np.arange(n)[:, None], b[..., 0], ab.reshape(n, -1)), 1 / lab.shape[1])
    h = gaussian_filter1d(h, 1.0, axis=1).reshape(n, -1)
    d = np.stack([1 - np.minimum(x, h[sure]).sum(1) for x in h])
    return np.sort(d, 1)[:, min(4, d.shape[1] - 1)]


_maps = {}


def bare_floor(world, frame, lying=()):
    """Which pixels of a homebot.eyes picture show bare floor, by the robot's map. lying: rugs the simulator has, which the robot's map does
    not know of, so they are floor like the rest."""
    import cv2
    import mujoco

    m, d = world.m, world.b.bd
    key = id(m), frame.rgb.shape[:2]
    if key not in _maps:
        _maps.clear()
        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0  # some graphics drivers blend the numbers of parts that meet at an edge
        _maps[key] = mujoco.Renderer(m, *key[1], max_geom=20000)
        m.vis.quality.offsamples = smooth
    r, c = _maps[key], m.camera("head_cam").id
    flat = [m.geom("floor").id, *(m.geom(f"cover_{x.name}").id for x in lying)]
    keep = d.cam_xpos[c].copy(), d.cam_xmat[c].copy()
    d.cam_xpos[c], d.cam_xmat[c] = frame.pos, (frame.R * [1, -1, -1]).ravel()
    r.enable_segmentation_rendering()
    try:
        r.update_scene(d, "head_cam")
        g = r.render()
    finally:
        r.disable_segmentation_rendering()
        d.cam_xpos[c], d.cam_xmat[c] = keep
    on = np.isin(np.where(g[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), g[..., 0], -1), flat)
    return cv2.erode(on.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # edges of furniture are a pixel or two off


class FloorKind:
    def __init__(self, xy0, shape, size=0.05, main=None):
        """main: "hard" if the map says that most of this room has a hard floor. Without it a room whose floor looks like cloth is left dry."""
        self.main = main
        self.xy0, self.shape, self.size = np.asarray(xy0, float), tuple(shape), size
        n = np.ceil(np.array(shape) * size / STEP).astype(int) + 1
        self.at = self.xy0 + STEP * np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1).reshape(-1, 2)  # middles of the pieces
        self.sum, self.weight = np.zeros((len(self.at), 512)), np.zeros(len(self.at))
        self.small, self.of = [], []  # the pieces in small, and which ones they are
        g = (np.arange(8) + 0.5) / 8 - 0.5
        self._in = SPAN * np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)

    def cells(self) -> np.ndarray:
        """Middles of the floor cells, (n, 2), in the order of the masks."""
        g = np.stack(np.meshgrid(*map(np.arange, self.shape), indexing="ij"), -1).reshape(-1, 2)
        return self.xy0 + (g + 0.5) * self.size

    def look(self, frame, floor, ask=None, again=0.8) -> int:
        """Judge the pieces of floor in the picture. floor: (h, w) pixels that show bare floor, by the robot's map. ask(points (n, 2)):
        which part of the floor matters. again: pieces that have been seen this well (looks, each at 3 mm a pixel) are left out."""
        import cv2

        h, w = floor.shape
        todo = self.weight < again
        if ask is not None:
            todo &= ask(self.at)
        i = np.flatnonzero(todo)
        i = i[((np.c_[self.at[i], np.zeros(len(i))] - frame.pos) @ frame.R[:, 2]) > 0.3]
        if not len(i):
            return 0
        P = np.concatenate([self.at[i][:, None] + self._in[None], np.zeros((len(i), len(self._in), 1))], -1)
        uv = np.round(frame.project(P.reshape(-1, 3))).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        ok[ok] = floor[uv[ok, 1], uv[ok, 0]]
        ok = ok.reshape(len(i), -1).mean(1) > SHOWS
        # how fine the picture is there: along the view a floor pixel is longer than across it
        ray = np.c_[self.at[i], np.zeros(len(i))] - frame.pos
        far = np.linalg.norm(ray, axis=1)
        mm = 1e3 * far / frame.f * far / max(frame.pos[2], 0.1)
        ok &= mm < COARSE
        i, mm = i[ok], mm[ok]
        if not len(i):
            return 0
        half, pieces = SPAN / 2, []
        for c in self.at[i]:
            q = frame.project(np.c_[c + [(-half, -half), (half, -half), (half, half), (-half, half)], np.zeros(4)]).astype(np.float32)
            H = cv2.getPerspectiveTransform(q, np.array([(0, 0), (PX, 0), (PX, PX), (0, PX)], np.float32))
            piece = cv2.warpPerspective(frame.rgb, H, (PX, PX), flags=cv2.INTER_LINEAR)
            shows = cv2.warpPerspective(floor.astype(np.uint8), H, (PX, PX), flags=cv2.INTER_NEAREST) > 0
            piece[~shows] = np.median(piece[shows], axis=0)
            pieces.append(piece)
        k = np.minimum((3.0 / mm) ** 2, 2.0)
        self.sum[i] += k[:, None] * embed(np.stack(pieces))
        self.weight[i] += k
        self.small.append(np.stack(pieces)[:, ::4, ::4])
        self.of.append(i)
        return len(i)

    def soft_pieces(self) -> tuple[np.ndarray, np.ndarray]:
        """Two scores for each piece seen: how likely it is carpet by its kind (log odds, judged with the others that look like it), and how
        unlike its colours are to those of the room's surest hard floor (0 to 1)."""
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        i = np.flatnonzero(self.weight > 0)
        e = self.sum[i] / np.linalg.norm(self.sum[i], axis=1, keepdims=True)
        z, unlike = np.clip(softness(e), -4, 4), np.clip(1 - e @ e.T, 0, None)
        k = np.exp(-unlike / ALIKE)
        # the room's surest hard floor: of the groups of pieces that lie together and look alike, the largest that is clearly hard
        apart = np.hypot(*np.moveaxis(self.at[i][:, None] - self.at[i][None], -1, 0))
        D = unlike + 0.05 * np.minimum(apart, 1.0)
        np.fill_diagonal(D, 0)
        g = fcluster(linkage(squareform((D + D.T) / 2, checks=False), "average"), GROUP, "distance") - 1
        n = np.bincount(g)
        kind = k @ z / k.sum(1)
        if self.main == "hard":  # the least carpet-like of the larger groups must come out as hard, and the rest is judged against it
            most = g == np.argmin(np.where(n >= 0.15 * len(i), np.bincount(g, z) / n, np.inf)) if (n >= 0.15 * len(i)).any() else g == np.argmax(n)
            kind = kind - max(0.0, float(np.median(kind[most])) + CLEAR)
        else:
            most = g == np.argmax(n * np.maximum(-np.bincount(g, z) / n, 0))
        sure = np.zeros(len(self.at), bool)
        sure[i[most]] = True
        of = np.concatenate(self.of)
        other = _colours_apart(np.concatenate(self.small), sure[of])
        return kind, (np.bincount(of, other, len(self.at)) / np.maximum(np.bincount(of, minlength=len(self.at)), 1))[i]

    def hard(self, edge=None, fill=STEP, floor=None) -> np.ndarray:
        """Cells that are surely hard. edge: cells beside walls and furniture, where no whole piece fits: those count too if all
        floor judged within `fill` of them is hard. floor: cells of open floor. With it, a patch of doubtful floor smaller than any mat
        counts as hard, if all floor around it was seen."""
        i, cells = np.flatnonzero(self.weight > 0), self.cells()
        if len(i) < 3:
            return np.zeros(len(cells), bool)
        off = np.abs(cells[:, None] - self.at[i][None])
        near, d2 = off.max(-1), (off ** 2).sum(-1)
        w = np.exp(-d2 / 2 / BLUR ** 2) * (near <= SPAN / 2 + 1e-9)
        if edge is not None:  # no piece over them: go by the nearest ones
            lone = (w.sum(1) == 0) & edge
            w[lone] = near[lone] <= SPAN / 2 + fill
        total = w.sum(1)
        kind, other = self.soft_pieces()
        own = other[kind < 0]
        most = float(np.clip(2.0 * np.median(own) + 0.04, *OTHER)) if len(own) else OTHER[0]
        kind, other = (w @ x / np.maximum(total, 1e-9) for x in (kind, other))
        out = (total > 0) & (kind + SLOPE * (other - most) <= 0) & (other <= most + TOO_OTHER)
        if floor is not None:
            import cv2

            floor = np.asarray(floor, bool)
            doubt = (floor & ~out).reshape(self.shape).astype(np.uint8)
            unseen = cv2.dilate((floor & (total == 0)).reshape(self.shape).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            n, patch = cv2.connectedComponents(doubt, connectivity=8)
            for k in range(1, n):
                it = patch == k
                if it.sum() * self.size ** 2 < SMALLEST and not (it & unseen).any():
                    out |= it.ravel()
        return out

    def seen(self) -> np.ndarray:
        """Cells that were looked at."""
        off = np.abs(self.cells()[:, None] - self.at[self.weight > 0][None]).max(-1)
        return (off <= SPAN / 2 + 1e-9).any(1)

    def soft(self) -> np.ndarray:
        """Cells that were looked at and may be carpet."""
        return self.seen() & ~self.hard()
