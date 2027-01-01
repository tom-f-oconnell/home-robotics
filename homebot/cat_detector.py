"""The cat as boxes from a trained detector, such as one that runs inside an OAK-D camera (robot/vision/oak_cat.py).

cat_eyes.FloorEyes compares a picture with the map, which takes a Raspberry Pi 4 about 0.2 s. A detector in the camera costs the Pi
next to nothing and can look ten times a second, but it knows only what it was trained on and misses a good share of the looks.
So CatSight uses both: the detector for where the cat is, and the map, less often, for which floor is empty and for things nobody trained it on.

`BoxEyes.look()` gives the same list as FloorEyes.look().
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ANIMALS = ("cat", "dog", "bear", "sheep", "cow", "horse", "teddy bear")  # what COCO detectors call a cat they aren't sure of
NET = (512, 288)  # width, height of the picture the detector gets
F_NET = NET[0] / 2 / np.tan(np.radians(69) / 2)  # px, the OAK-D's colour camera: 69 degrees across, and 42 of its 55 up and down
# Share of cats found in one look, by the cat's size in the detector's picture (root of its area, px), at a score of 0.25. YOLOv6-nano on the
# 202 cats in COCO's 2017 validation photos. There were only 20 below 100 px. See robot/compute/README.md
FOUND = ((15, 45, 80, 130, 230), (0.0, 0.60, 0.85, 0.85, 0.97))


@dataclass
class Box:
    uv: tuple  # left, top, right, bottom, as shares of the picture
    depth: float = 0.0  # m along the view axis, the median over the middle of the box; 0: not known
    score: float = 1.0
    label: str = "cat"


def place(box: Box, pos, R, f, size):
    """Where a box stands on the floor: (xy, width in m), or None. pos, R, f, size: the camera's place, axes (x right, y down, z forward
    as columns), focal length in px and (height, width)."""
    h, w = size
    u0, v0, u1, v1 = np.array(box.uv) * (w, h, w, h)
    ray = lambda u, v: R @ [(u - w / 2) / f, (v - h / 2) / f, 1.0]  # noqa: E731
    if box.depth > 0:
        q = pos + ray((u0 + u1) / 2, (v0 + v1) / 2) * box.depth
        if q[2] > 1.2:  # on a shelf or a cupboard
            return None
        far = box.depth
    else:
        r = ray((u0 + u1) / 2, v1)
        cut = v1 > h - 3
        if r[2] > -1e-3:  # its feet can't be above the horizon: it is on something, or close with its feet hidden
            return None
        q = pos + r * (0.02 - pos[2]) / r[2]
        far = float(np.linalg.norm(q[:2] - pos[:2]))
        if cut and far > 0.7:  # it goes on below the picture, so it can be nearer than it looks
            q = pos + (q - pos) * 0.7 / far
            far = 0.7
    away = q[:2] - pos[:2]
    return q[:2] + 0.08 * away / max(np.linalg.norm(away), 1e-6), float((u1 - u0) * far / f)  # its near side is what shows


class BoxEyes:
    """Looks for the cat with a detector. boxes: a function that gives (list of Box, pos, R, f, size) for the newest picture."""

    def __init__(self, boxes, name="head_cam"):
        self.boxes, self.name = boxes, name

    def look(self):
        found, pos, R, f, size = self.boxes()
        out = []
        for b in found:
            p = place(b, pos, R, f, size) if b.label in ANIMALS else None
            if p is not None:
                out.append((*p, int(1e4 * (b.uv[2] - b.uv[0]) * (b.uv[3] - b.uv[1]))))
        return sorted(out, key=lambda o: -o[1])


class PretendDetector:
    """The boxes a detector would give in simulation. A drawn cat of capsules isn't something to try a real one on. So the box comes from the
    simulator, and is missed as often as YOLOv6-nano missed real cats of that size in photos. Misses come in runs of about a second, as a cat that is
    hard to make out stays so for a while."""

    RUN = 1.0  # s

    def __init__(self, world, body="cat", cam="head_cam", size=(180, 320), seed=0, miss=True):
        from vision.camera import Mounting, _turn
        from vision.oak_cat import ZOOM, Zoom

        self.b, self.name, self.size, self.miss = world.b, cam, size, miss
        m = self.b.m
        self.mine = np.append(np.array([m.body(int(k)).name == body for k in m.geom_bodyid]), False)
        self.cam = m.camera(cam).id
        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.ids, self.z = mujoco.Renderer(m, *size), mujoco.Renderer(m, *size)
        m.vis.quality.offsamples = smooth
        self.ids.enable_segmentation_rendering(), self.z.enable_depth_rendering()
        for r in (self.ids, self.z):
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.rng = np.random.default_rng([seed, len(cam)])
        mt = Mounting()
        self.dp, self.dr = self.b.mount(cam, mt.pos, mt.rot)  # the same mistake as in the camera's other pictures
        self.zoom, self.larger = Zoom(), ZOOM
        self._turn, self.hard, self.t = _turn, self.rng.standard_normal(), None
        self.log = {"looks": 0, "in_view": 0, "found": 0}

    def __call__(self):
        from belief import move

        m, d, (h, w) = self.b.m, self.b.d, self.size
        f = h / 2 / np.tan(np.radians(m.cam_fovy[self.cam]) / 2)
        R = d.cam_xmat[self.cam].reshape(3, 3) * [1, -1, -1]
        pos, Rb = move(self.b.E, d.cam_xpos[self.cam] + R @ self.dp, R @ self._turn(self.dr))
        k = np.exp(-(float(d.time) - self.t) / self.RUN) if self.t is not None else 0.0
        self.t = float(d.time)
        self.hard = k * self.hard + np.sqrt(1 - k * k) * self.rng.standard_normal()
        self.log["looks"] += 1
        self.ids.update_scene(d, self.name)
        g = self.ids.render()
        here = self.mine[np.where(g[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), g[..., 0], -1)]
        head = self.name == "head_cam"
        if head:  # whatever the simulated camera sees beyond the OAK-D's picture doesn't count
            y, x = np.abs(np.mgrid[:h, :w] - np.array([h / 2 - 0.5, w / 2 - 0.5])[:, None, None]) * F_NET / f
            here &= (y < NET[1] / 2) & (x < NET[0] / 2)
        found = []
        tile = self.zoom.next() if head else None
        if here.sum() >= 4:
            self.log["in_view"] += 1
            px = np.sqrt(here.sum()) * (F_NET / f if head else NET[0] / w)
            v, u = np.nonzero(here)
            box = np.array([u.min(), v.min(), u.max() + 1, v.max() + 1], float)
            if head:  # the second picture shows it larger, if it is mostly in there
                a = (box - [w / 2, h / 2] * 2) * (F_NET / f) / (NET * 2) + 0.5  # as shares of the OAK-D's picture
                inside = np.clip(np.minimum(a[2:], tile[2:]) - np.maximum(a[:2], tile[:2]), 0, None).prod() / max((a[2:] - a[:2]).prod(), 1e-9)
                px *= self.larger * np.sqrt(inside) if inside > 0.6 else 1.0
            if not self.miss or _share(self.hard) < np.interp(px, *FOUND):
                if head:
                    self.zoom.saw(a)
                box += self.rng.normal(0, 0.04, 4) * np.tile([box[2] - box[0], box[3] - box[1]], 2)
                box = np.clip(box, 0, [w, h, w, h])
                depth = 0.0
                if head:
                    self.z.update_scene(d, self.name)
                    z = float(np.median(self.z.render()[here]))
                    # half a pixel of an OAK-D's pair at 640 wide, 7.5 cm apart
                    depth = z + self.rng.normal(0, 0.5 * z * z / (440 * 0.075)) if 0.35 < z < 8 else 0.0
                found.append(Box(tuple(box / [w, h, w, h]), depth))
                self.log["found"] += 1
        return found, pos, Rb, f, self.size


def _share(x):
    from math import erf, sqrt

    return 0.5 * (1 + erf(x / sqrt(2)))
