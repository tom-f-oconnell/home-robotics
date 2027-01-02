"""The floor map as the phone gets it: squares of 5 cm, packed by rows.

    g = Grid.of_scene(m, d, start)      # a simulated room, as a mapping run would have left it
    g.save(folder / "map.json"); g = Grid.load(folder / "map.json")
    g.packed()                          # {"cell", "x0", "y0", "w", "h", "runs": [value, how many, value, how many, ...]}

Row 0 is the one with the lowest y, as in robot/mapping/floor_map.py.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CELL = 0.05  # m
UNSEEN, FLOOR, TAKEN, WALL = 0, 1, 2, 3
LOWEST, HIGHEST = 0.03, 1.95  # m: what stands between these heights is in the base's way


def pack(a) -> list:
    """[value, how many, ...] along the rows."""
    a = np.asarray(a).ravel()
    at = np.r_[0, np.flatnonzero(np.diff(a)) + 1, len(a)]
    return np.c_[a[at[:-1]], np.diff(at)].ravel().astype(int).tolist()


def unpack(runs, w, h) -> np.ndarray:
    r = np.asarray(runs, int).reshape(-1, 2)
    return np.repeat(r[:, 0], r[:, 1]).reshape(h, w).astype(np.uint8)


@dataclass
class Grid:
    x0: float
    y0: float
    a: np.ndarray  # (h, w) of UNSEEN ... WALL
    cell: float = CELL

    def packed(self) -> dict:
        h, w = self.a.shape
        return dict(cell=self.cell, x0=round(self.x0, 4), y0=round(self.y0, 4), w=w, h=h, runs=pack(self.a))

    @classmethod
    def of(cls, p: dict):
        return cls(p["x0"], p["y0"], unpack(p["runs"], p["w"], p["h"]), p["cell"])

    def save(self, path):
        new = Path(str(path) + ".new")
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_text(json.dumps(self.packed()))
        os.replace(new, path)

    @classmethod
    def load(cls, path):
        return cls.of(json.loads(Path(path).read_text()))

    def cell_of(self, xy) -> np.ndarray:
        """(..., 2) column and row."""
        return np.floor((np.asarray(xy, float)[..., :2] - [self.x0, self.y0]) / self.cell).astype(int)

    def centres(self):
        h, w = self.a.shape
        return np.meshgrid(self.x0 + (np.arange(w) + 0.5) * self.cell, self.y0 + (np.arange(h) + 0.5) * self.cell)

    @classmethod
    def of_scene(cls, m, d, start, around=1.0):
        """What stands fixed in a simulated scene, and the floor that can be got to from `start`. Stands in for a mapping run. Outside the walls only
        the floor within `around` metres of the start counts as seen."""
        import cv2
        import mujoco

        robot = m.body_rootid[m.body("base_link").id]
        G, shapes = mujoco.mjtGeom, []
        for i in range(m.ngeom):
            b = m.geom_bodyid[i]
            if m.geom_type[i] == G.mjGEOM_PLANE or m.body_rootid[b] == robot or m.body_weldid[b] != 0 or not (m.geom_contype[i] or m.geom_conaffinity[i]):
                continue
            c, half = m.geom_aabb[i][:3], m.geom_aabb[i][3:]
            box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half + c
            p = box @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
            if p[:, 2].max() < LOWEST or p[:, 2].min() > HIGHEST or np.ptp(p[:, :2], 0).max() > 40:
                continue
            name = f"{m.geom(i).name} {m.body(b).name}".lower()
            shapes.append((p[:, :2], "wall" in name and "cabinet" not in name and "cupboard" not in name))
        pts = np.vstack([*(s for s, _ in shapes), [np.asarray(start[:2], float)]])
        lo, hi = pts.min(0) - around - 0.2, pts.max(0) + around + 0.2
        w, h = np.ceil((hi - lo) / CELL).astype(int)
        g = cls(float(lo[0]), float(lo[1]), np.zeros((h, w), np.uint8))
        for walls in (False, True):
            for p, is_wall in shapes:
                if is_wall == walls:
                    hull = cv2.convexHull(((p - lo) / CELL - 0.5).astype(np.float32))
                    cv2.fillConvexPoly(g.a, np.round(hull * 16).astype(np.int32), WALL if walls else TAKEN, shift=4)
        gx, gy = g.centres()
        body = np.vstack([s for s, is_wall in shapes if is_wall] or [pts])
        inside = (gx > body[:, 0].min()) & (gx < body[:, 0].max()) & (gy > body[:, 1].min()) & (gy < body[:, 1].max())
        near = np.hypot(gx - start[0], gy - start[1]) < around
        free = ((g.a == UNSEEN) & (inside | near)).astype(np.uint8)
        _, lab = cv2.connectedComponents(free, connectivity=4)
        cx, cy = g.cell_of(start)
        g.a[(lab == lab[cy, cx]) & (free > 0)] = FLOOR
        g.a[(g.a == UNSEEN) & inside] = TAKEN  # the inside of a hamper, or a corner nobody gets to
        return g
