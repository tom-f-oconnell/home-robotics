"""Things that stand on shelves and furniture, for the dusting scene. Ordinary sizes and weights, not measured.

`kg`, `grip_m` (the width two fingers would have to span), `fragile` and `plugged` are what the household's list
says about a thing, and what the robot decides by whether it may lift it."""

from __future__ import annotations

import math
from dataclasses import dataclass

F = 'condim="4" friction="0.5 0.01 0.001"'


@dataclass
class Decor:
    id: str
    name: str
    half: tuple  # outline
    height: float
    kg: float
    geoms: tuple  # (type, size, pos, rgba, share of the weight)
    grip_m: float
    fragile: bool = False
    plugged: bool = False
    outlines: tuple = ()  # for surfaces.Thing if the outline isn't simple: ((dx, dy), half, height, low)

    def body(self, x, y, z, yaw=0.0) -> str:
        g = "".join(f'<geom name="{self.id}_{k}" type="{t}" size="{" ".join(map(str, s))}" pos="{" ".join(map(str, p))}" rgba="{c}" mass="{self.kg * w:.4f}" {F}/>'
                    for k, (t, s, p, c, w) in enumerate(self.geoms))
        return (f'<body name="{self.id}" pos="{x:.4f} {y:.4f} {z + 0.0005:.4f}" quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}">'
                f'<freejoint name="{self.id}_free"/>{g}</body>')

    def entry(self) -> dict:
        return {"id": self.id, "name": self.name, "kind": "decor", "sim_body": self.id, "uses": [], "size_m": [2 * self.half[0], 2 * self.half[1], self.height],
                "kg": self.kg, "grip_m": self.grip_m, "fragile": self.fragile, "plugged": self.plugged, "height_m": self.height, "half_size_m": list(self.half), "round": all(t == "cylinder" for t, *_ in self.geoms),
                "look": {"size": [1080, 1920], "foot": True, "any_turn": all(t == "cylinder" for t, *_ in self.geoms), "twice": self.id == "photo_frame"},  # small, seen from 1 to 2 m away
                **({"outlines": [list(o) for o in self.outlines]} if self.outlines else {})}


def _box(hx, hy, h, rgba):
    return (("box", (hx, hy, h / 2), (0, 0, h / 2), rgba, 1.0),)


def _cyl(r, h, rgba):
    return (("cylinder", (r, h / 2), (0, 0, h / 2), rgba, 1.0),)


DECOR = {d.id: d for d in (
    Decor("photo_frame", "photo frame", (0.065, 0.035), 0.18, 0.30,
          (("box", (0.065, 0.008, 0.088), (0, 0, 0.092), "0.3 0.2 0.15 1", 0.45), ("box", (0.052, 0.0085, 0.070), (0, 0, 0.097), "0.85 0.82 0.75 1", 0.05), ("box", (0.065, 0.035, 0.004), (0, 0, 0.004), "0.3 0.2 0.15 1", 0.5)), 0.016),
    Decor("candle", "candle", (0.035, 0.035), 0.10, 0.35, _cyl(0.035, 0.10, "0.95 0.9 0.75 1"), 0.07),
    Decor("small_box", "small wooden box", (0.065, 0.045), 0.07, 0.20, _box(0.065, 0.045, 0.07, "0.6 0.4 0.25 1"), 0.09),
    Decor("remote", "TV remote", (0.085, 0.022), 0.02, 0.10, _box(0.085, 0.022, 0.02, "0.1 0.1 0.12 1"), 0.044),
    Decor("figurine", "figurine", (0.025, 0.025), 0.11, 0.12, _box(0.025, 0.025, 0.11, "0.8 0.5 0.4 1"), 0.05),
    Decor("clock", "small clock", (0.05, 0.025), 0.10, 0.25, _box(0.05, 0.025, 0.10, "0.2 0.4 0.45 1"), 0.05),
    Decor("vase", "glass vase", (0.05, 0.05), 0.26, 0.60, _cyl(0.05, 0.26, "0.4 0.7 0.75 0.8"), 0.10, fragile=True),
    Decor("plant", "potted plant", (0.08, 0.08), 0.27, 1.8, (("cylinder", (0.08, 0.075), (0, 0, 0.075), "0.75 0.4 0.25 1", 0.95), ("sphere", (0.08,), (0, 0, 0.19), "0.25 0.55 0.25 1", 0.05)), 0.16, ),
    Decor("lamp", "table lamp", (0.08, 0.08), 0.48, 1.6,
          (("cylinder", (0.08, 0.012), (0, 0, 0.012), "0.5 0.5 0.5 1", 0.85), ("cylinder", (0.010, 0.13), (0, 0, 0.15), "0.5 0.5 0.5 1", 0.1),
           ("cylinder", (0.13, 0.09), (0, 0, 0.37), "0.95 0.92 0.8 1", 0.05)), 0.02, plugged=True,
          outlines=(((0, 0), (0.08, 0.08), 0.026, 0.0), ((0, 0), (0.012, 0.012), 0.28, 0.0), ((0, 0), (0.13, 0.13), 0.48, 0.27))),
    Decor("tv", "television", (0.55, 0.11), 0.72, 11.0,
          (("box", (0.20, 0.11, 0.008), (0, 0, 0.008), "0.1 0.1 0.1 1", 0.4), ("box", (0.03, 0.015, 0.05), (0, 0.02, 0.06), "0.1 0.1 0.1 1", 0.1),
           ("box", (0.55, 0.02, 0.31), (0, 0.02, 0.41), "0.05 0.05 0.07 1", 0.5)), 1.1, fragile=True, plugged=True,
          outlines=(((0, 0), (0.20, 0.11), 0.016, 0.0), ((0, 0.02), (0.03, 0.015), 0.10, 0.0), ((0, 0.02), (0.55, 0.02), 0.72, 0.10))),
    Decor("console", "game console", (0.14, 0.12), 0.06, 3.0, _box(0.14, 0.12, 0.06, "0.12 0.12 0.14 1"), 0.24, plugged=True),
    Decor("router", "internet router", (0.10, 0.07), 0.04, 0.4, _box(0.10, 0.07, 0.04, "0.15 0.15 0.16 1"), 0.14, plugged=True),
    Decor("books_a", "row of books", (0.17, 0.09), 0.23, 6.0, _box(0.17, 0.09, 0.23, "0.45 0.25 0.25 1"), 0.18),
    Decor("books_b", "row of books", (0.11, 0.08), 0.21, 3.5, _box(0.11, 0.08, 0.21, "0.25 0.3 0.5 1"), 0.16),
    Decor("books_c", "row of books", (0.20, 0.09), 0.24, 7.0, _box(0.20, 0.09, 0.24, "0.3 0.4 0.3 1"), 0.18),
)}
