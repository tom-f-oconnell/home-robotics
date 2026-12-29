"""The places a session moves things between, from a YAML file someone fills in with a tape
measure (or by touching the corners with the hand), and height maps of them from depth
pictures.

    stations:
      bag: {kind: bag, center: [0.44, -0.22], size: [0.44, 0.36], floor: 0.30, rim: 0.48}
      bed: {kind: open, center: [0.44, 0.18], size: [0.40, 0.36], floor: 0.50}

center and size (x, y) and heights in metres, in the robot's base frame where it is parked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

CELL = 0.01


@dataclass
class Station:
    name: str
    kind: str  # "open" (a bed, a counter), "bag" (walls the hand must stay clear of) or "rack"
    center: tuple
    size: tuple
    floor: float
    rim: float | None = None  # top of the walls; None = no walls
    options: dict = field(default_factory=dict)

    @property
    def top(self):
        return self.floor if self.rim is None else self.rim

    def lo(self):
        return np.asarray(self.center, float) - np.asarray(self.size, float) / 2

    def hi(self):
        return np.asarray(self.center, float) + np.asarray(self.size, float) / 2

    def inside(self, xy, margin=0.0):
        xy = np.asarray(xy, float)
        return np.all((xy >= self.lo() + margin) & (xy <= self.hi() - margin), axis=-1)

    # ------------------------------------------------------------ height maps
    def grid(self):
        lo, hi = self.lo(), self.hi()
        n = np.maximum(1, np.round((hi - lo) / CELL).astype(int))
        return lo, n

    def heights(self, *frames, above=0.6):
        """Height of the highest thing in each 1 cm cell, from depth pictures; nan where no
        camera saw anything. Later pictures fill in what earlier ones missed."""
        lo, n = self.grid()
        out = np.full(n, np.nan)
        for fr in frames:
            p = fr.points(np.ones(fr.depth.shape, bool))
            p = p[self.inside(p[:, :2]) & (p[:, 2] > self.floor - 0.03) & (p[:, 2] < self.top + above)]
            ij = np.minimum(((p[:, :2] - lo) / CELL).astype(int), n - 1)
            flat = ij[:, 0] * n[1] + ij[:, 1]
            order = np.argsort(flat, kind="stable")
            flat, z = flat[order], p[order, 2]
            cells, first = np.unique(flat, return_index=True)
            h = np.full(n.prod(), np.nan)
            for c, zz in zip(cells, np.split(z, first[1:])):
                h[c] = np.quantile(zz, 0.8)  # near the top, but not the single highest (noisy) reading
            h = h.reshape(n)
            out = np.where(np.isnan(out), h, out)
        return out

    def cell_xy(self, i, j):
        return self.lo() + (np.array([i, j], float) + 0.5) * CELL

    def index(self, xy):
        lo, n = self.grid()
        return tuple(np.clip(((np.asarray(xy) - lo) / CELL).astype(int), 0, n - 1))


@dataclass
class Home:
    """One set-up: its stations and where the base is parked."""
    name: str
    stations: dict
    base: tuple = (0.0, 0.0, 0.0)
    options: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        raw = yaml.safe_load(Path(path).read_text())
        known = ("kind", "center", "size", "floor", "rim")
        st = {n: Station(n, *(v.get(k) for k in known), options={k: x for k, x in v.items() if k not in known})
              for n, v in raw["stations"].items()}
        return cls(Path(path).stem, st, tuple(raw.get("base", (0, 0, 0))), raw.get("options", {}))
