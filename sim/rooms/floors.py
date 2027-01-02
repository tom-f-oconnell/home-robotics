"""What lies on a room's floor: photographed wood, tiles and marble, and carpets, rugs and mats on top of it.

    lay_floor(room, seed)            # gives the room a hard floor and two to four soft coverings, before room.mjcf()
    room.soft(points)                # which points (n, 2) lie on carpet, for scoring (the robot has to see it)

The pictures in materials/ are shrunk colour maps from ambientCG, TextureCan, cgbookcase and ShareTextures, all CC0, taken from
MatSynth (huggingface.co/datasets/gvecchio/MatSynth). How large each pattern is in the room is a guess.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PHOTOS = Path(__file__).parent / "materials"


@dataclass
class Covering:
    """A carpet, rug or mat: a flat box, `height` thick. It only shows: nothing in the simulation bumps into it or sinks in."""

    name: str
    xy: tuple
    half: tuple
    yaw: float
    photo: str  # a file in materials/, without .jpg
    tile: float = 1.2  # m of floor that one picture covers
    height: float = 0.006

    def holds(self, pts, more=0.0) -> np.ndarray:
        d = np.asarray(pts, float)[:, :2] - self.xy
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (np.abs(c * d[:, 0] + s * d[:, 1]) <= self.half[0] + more) & (np.abs(-s * d[:, 0] + c * d[:, 1]) <= self.half[1] + more)


def photos(kind: str) -> list[str]:
    return sorted(p.stem for p in PHOTOS.glob(f"{kind}_*.jpg"))


def png(photo: str) -> Path:
    """MuJoCo reads PNG only."""
    out = Path(tempfile.gettempdir()) / "home_robotics_floors" / f"{photo}.png"
    if not out.exists():
        import os

        from PIL import Image

        out.parent.mkdir(exist_ok=True)
        part = out.with_suffix(f".{os.getpid()}.png")
        Image.open(PHOTOS / f"{photo}.jpg").convert("RGB").save(part)
        part.replace(out)
    return out


def lay_floor(room, seed: int, hard: str | None = None, soft: str | None = None, kinds=("rug", "mat", "runner", "hall")) -> None:
    """A hard floor and soft coverings, drawn at random. hard, soft: photos to use instead. kinds: a large rug under the coffee table, a
    bath mat and a runner on open floor, and wall-to-wall carpet in the hall with its edge in the doorway."""
    r = np.random.default_rng([seed, 41])
    pick = lambda k: str(r.choice(photos(k)))  # noqa: E731
    room.floor_photo = hard or pick(str(r.choice(["wood", "tile", "marble"])))
    room.floor_tile = float(r.uniform(1.3, 2.0))
    L, W = room.length / 2, room.width / 2
    fur = {f.name: f for f in room.furniture}
    for k in kinds:
        photo, tile = soft or pick("carpet"), float(r.uniform(0.9, 1.4))
        if k == "rug":
            f = fur["coffee_table"]
            c = Covering(k, (f.xy[0] + r.uniform(-0.1, 0.1), f.xy[1] - 0.05), (r.uniform(0.7, 0.85), r.uniform(0.42, 0.5)), f.yaw, photo, tile, r.uniform(0.004, 0.012))
        elif k == "hall":
            c = Covering(k, (-L - 1.5, 0.0), (1.5 - 0.02, W + 1.0), 0.0, photo, tile, 0.010)
        else:
            half = (r.uniform(0.35, 0.42), r.uniform(0.23, 0.28)) if k == "mat" else (r.uniform(0.6, 0.8), r.uniform(0.28, 0.33))
            for _ in range(200):
                at, yaw = (r.uniform(-L + 0.9, L - 0.4), r.uniform(-W + 0.35, W - 0.35)), float(r.choice([0, math.pi / 2])) + r.uniform(-0.2, 0.2)
                c = Covering(k, at, half, yaw, photo, tile, r.uniform(0.003, 0.010))
                edge = np.array([(a * half[0], b * half[1]) for a in np.linspace(-1, 1, 7) for b in np.linspace(-1, 1, 5)])
                R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
                if room.free_cells(edge @ R.T + at, 0.02, legs=False).all() and not any(o.holds(edge @ R.T + at, 0.1).any() for o in room.coverings):
                    break
            else:
                continue
        room.coverings.append(c)


def mjcf(room) -> tuple[str, str]:
    """(assets, geoms) for Room.mjcf."""
    use = {c.photo: c.tile for c in room.coverings}
    if room.floor_photo:
        use[room.floor_photo] = room.floor_tile
    a = "".join(f'<texture name="photo_{p}" type="2d" file="{png(p)}"/><material name="{p}" texture="photo_{p}" texuniform="true" '
                f'texrepeat="{1 / t:.4f} {1 / t:.4f}" reflectance="{0.04 if p == room.floor_photo else 0}" specular="{0.3 if p == room.floor_photo else 0}"/>' for p, t in use.items())
    g = "".join(f'<geom name="cover_{c.name}" type="box" pos="{c.xy[0]:.4f} {c.xy[1]:.4f} {c.height / 2:.4f}" size="{c.half[0]:.4f} {c.half[1]:.4f} {c.height / 2:.4f}" '
                f'euler="0 0 {math.degrees(c.yaw):.3f}" material="{c.photo}" contype="0" conaffinity="0"/>' for c in room.coverings)
    return a, g
