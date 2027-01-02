"""Puts the map that the robot has just made (robot/mapping) into the home that the app shows.

    python -m homebot.app.new_map MAPPED_FOLDER HOME_FOLDER      # MAPPED_FOLDER: from sim/houses/map_house.py

Rooms, zones and things keep their places when the home is mapped again: the new map is laid on the old one by its walls (align.py). If that doesn't clearly
work, the robot won't start a chore until the person has looked at the zones. Stairs that the camera has seen become zones at once. The last KEEP maps stay in maps/.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np

from .align import _turn, match, moved
from .files import read, write
from .maps import CELL, FLOOR, TAKEN, WALL, Grid
from .rooms import Rooms
from .zones import Zones

TALL = 1.6  # m: what reaches this high is a wall, as far as rooms go
KEEP = 5


def grid(state, top, x0, y0=None) -> Grid:
    """From FloorMap.state() and .top: 0 not seen, 1 bare, 2 taken."""
    a = np.zeros(state.shape, np.uint8)
    a[state == 1] = FLOOR
    a[state == 2] = TAKEN
    a[(state == 2) & (top > TALL)] = WALL
    iy, ix = np.nonzero(a)
    if not len(iy):
        raise ValueError("There is nothing on this map")
    y, x = max(iy.min() - 4, 0), max(ix.min() - 4, 0)
    return Grid(float(x0 + x * CELL), float((x0 if y0 is None else y0) + y * CELL), a[y: iy.max() + 5, x: ix.max() + 5].copy())


def take(folder, g: Grid, drops=()) -> dict:
    """g: the new map, in its own frame. drops: outlines in that frame. Returns {"frame": (x, y, turn) from the new map's frame to the home's, or None, ...}."""
    folder = Path(folder)
    old, q = read(folder / "map.json"), (0.0, 0.0, 0.0)
    rooms, zones = Rooms.open(folder), Zones.open(folder)
    if old is not None:
        keep = folder / "maps" / time.strftime("%Y%m%d-%H%M%S")
        keep.mkdir(parents=True, exist_ok=True)
        for f in ("map.json", "rooms.json", "zones.json", "dock.json"):
            if (folder / f).exists():
                shutil.copy(folder / f, keep / f)
        for f in sorted((folder / "maps").iterdir())[:-KEEP]:
            shutil.rmtree(f)
        was = Grid.of(old)
        q = match(was, g)
        if q is None:  # its rooms and zones are of another frame, as far as anybody can tell
            rooms = Rooms(folder)
            (folder / "dock.json").unlink(missing_ok=True)
            write(folder / "check.json", {"why": "The new map doesn't fit the old one" + (", so the zones may be in the wrong place" if zones.list else ""), "since": time.time()})
        else:
            g = moved(g, q, was)
    g.save(folder / "map.json")
    changed = rooms.fit(g)
    found = []
    for shape in drops:
        p = np.asarray(shape, float)
        z = zones.suggest(p if q is None else _turn(p, q[2]) + q[:2])
        if z:
            found.append(z["id"])
    return {"frame": q, "rooms_changed": changed, "drops": found}


def main():
    import pickle

    mapped, folder = Path(sys.argv[1]), sys.argv[2]
    z = np.load(mapped / "map.npz")
    drops = []
    if (mapped / "floor.pkl").exists():
        from . import rooms as _  # noqa: F401  (puts robot/mapping on the path)
        from floor_map import FloorMap

        kept = pickle.loads((mapped / "floor.pkl").read_bytes())
        f = FloorMap()
        f.views = kept["views"]
        f.draw(kept["poses"])
        drops = f.drop_outlines()
    print(take(folder, grid(z["state"], z["top"], float(z["x0"])), drops))


if __name__ == "__main__":
    main()
