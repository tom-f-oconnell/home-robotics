"""Which floor is hard (wood, tiles, stone, vinyl) and which is carpet, a rug or a mat, from the head camera's colour pictures.

    kinds = FloorKind(xy0, (nx, ny), size=0.05)          # a grid of floor cells in the room
    kinds.look(frame, floor)                             # any number of pictures; floor: which of their pixels show floor, by the map
    kinds.hard()                                         # mask of cells that are surely hard. All else, not seen or not sure, may be carpet

How: square pieces of floor, 35 cm wide and 12 cm apart, are cut out of the picture and seen from straight above. A model trained on
photos and their captions (CLIP) turns each into 512 numbers, and a linear rule on those says how likely it is carpet. The rule was
fitted to 175 photographed materials (train_floor_kind.py). Pieces that look alike are judged together, so one odd tile doesn't matter.
A cell is hard only if every piece that covers it is, so a rug's edge comes out up to 12 cm too far out.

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
UNSURE = -0.5  # log odds of carpet above which a piece counts as carpet
ALIKE = 0.01  # how much (1 - cosine) two pieces may differ and still be judged together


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
        _maps[key] = mujoco.Renderer(m, *key[1], max_geom=20000)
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
    def __init__(self, xy0, shape, size=0.05):
        self.xy0, self.shape, self.size = np.asarray(xy0, float), tuple(shape), size
        n = np.ceil(np.array(shape) * size / STEP).astype(int) + 1
        self.at = self.xy0 + STEP * np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1).reshape(-1, 2)  # middles of the pieces
        self.sum, self.weight = np.zeros((len(self.at), 512)), np.zeros(len(self.at))
        g = (np.arange(8) + 0.5) / 8 - 0.5
        self._in = SPAN * np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)

    def cells(self) -> np.ndarray:
        """Middles of the floor cells, (n, 2), in the order of the masks."""
        g = np.stack(np.meshgrid(*map(np.arange, self.shape), indexing="ij"), -1).reshape(-1, 2)
        return self.xy0 + (g + 0.5) * self.size

    def look(self, frame, floor, ask=None, again=1.5) -> int:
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
        return len(i)

    def soft_pieces(self) -> np.ndarray:
        """Log odds that each piece is carpet, judged with the others that look like it; nan where not seen."""
        out, i = np.full(len(self.at), np.nan), np.flatnonzero(self.weight > 0)
        e = self.sum[i] / np.linalg.norm(self.sum[i], axis=1, keepdims=True)
        k = np.exp((e @ e.T - 1) / ALIKE)
        out[i] = k @ softness(e) / k.sum(1)
        return out

    def _cover(self, pieces, reach):
        """Cells within `reach` (m, both ways) of the middle of any of the pieces."""
        out = np.zeros(self.shape, bool)
        for x, y in (self.at[pieces] - self.xy0) / self.size:
            r = reach / self.size
            a, b = (max(int(np.ceil(v - r - 0.5)), 0) for v in (x, y))
            c, d = (max(int(np.floor(v + r - 0.5)) + 1, 0) for v in (x, y))
            out[a:c, b:d] = True
        return out.ravel()

    def soft(self) -> np.ndarray:
        """Cells that may be carpet, going by what was seen of them."""
        return self._cover(np.flatnonzero(self.soft_pieces() > UNSURE), SPAN / 2)

    def hard(self, edge=None, fill=STEP) -> np.ndarray:
        """Cells that are surely hard. edge: cells beside walls and furniture, where no whole piece fits: those count too if there is hard
        floor within `fill`, and nothing soft."""
        sure, soft = np.flatnonzero(self.soft_pieces() <= UNSURE), self.soft()
        out = self._cover(sure, SPAN / 2)
        if edge is not None:
            out |= self._cover(sure, SPAN / 2 + fill) & edge
        return out & ~soft

    def seen(self) -> np.ndarray:
        """Cells that were looked at."""
        return self._cover(np.flatnonzero(self.weight > 0), SPAN / 2)
