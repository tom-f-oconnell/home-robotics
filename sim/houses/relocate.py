"""The robot is switched on somewhere in a house it has mapped before, not knowing where: does it work it out?

    python sim/houses/relocate.py outputs/houses/5_tall_onepost_0 [--times 8]

It looks round, turning on the spot, until RTAB-Map recognises a place in the saved map. Then it is scored against where it
really is. The wheels and the camera have other errors than while mapping.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping")) if p not in sys.path]
import house as hs  # noqa: E402
from floor_map import put_right, stereo_offset  # noqa: E402
from sim_base import SimBase, free_start  # noqa: E402
from slam import Slam, compose, inverse, wrap  # noqa: E402

PANS = (0.0, math.radians(52), math.radians(-52))


def find_itself(base, slam, turns=6, sure=2):
    """Pose on the map, and how many pictures it took; None if it recognised nothing. It wants `sure` recognitions that agree."""
    said, squint = [], []
    for t in range(turns):
        for a in PANS:
            rgb, depth, f, cam = base.look(a)
            c = stereo_offset(depth, f, cam)
            squint += [c] if c is not None else []
            depth = put_right(depth, float(np.median(squint)) if squint else 0.0)
            x = slam.add(rgb, depth, f, cam, base.odom, (0.01, 0.02))
            if x.seen:
                said.append(compose(x.pose, inverse(base.odom)))  # where the wheels' zero is on the map: should stay put
                near = [s for s in said if math.hypot(*(s - said[-1])[:2]) < 0.15 + 0.1 * t and abs(wrap(s[2] - said[-1][2])) < 0.1]
                if len(near) >= sure:
                    base.squint = float(np.median(squint)) if squint else 0.0
                    return x.pose, base.pictures
        if base.turn(math.radians(60)):
            base.turn(math.radians(-60))
            base.turn(math.radians(-60))
    return (x.pose if said else None), base.pictures


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--times", type=int, default=8)
    a = a.parse_args()
    run = json.loads((a.folder / "run.json").read_text())
    start = np.load(a.folder / "map.npz")["start"]
    h = hs.make_house(run["house"], run["robot"], run["seed"], run.get("junk_n", 12))
    rng = np.random.default_rng(77)
    b, rows = None, []
    for k in range(a.times):
        at = free_start(h, None, rng, clear=0.70)
        b = b or SimBase(h, at, seed=500 + run["seed"])
        b.true, b.odom, b.pictures = at.copy(), np.zeros(3), 0
        b._place(at)
        db = a.folder / "locate.db"
        shutil.copy(a.folder / "home.db", db)
        s = Slam(db, "locate")
        got, n = find_itself(b, s)
        s.close()
        db.unlink()
        row = dict(room=h.truth.room_of(*at[:2]), pictures=n)
        if got is not None:
            t = compose(inverse(start), b.true)
            row |= dict(off_cm=round(100 * math.hypot(*(got - t)[:2]), 1), off_deg=round(abs(math.degrees(wrap(got[2] - t[2]))), 2))
        rows.append(row)
        print(row, flush=True)
    (a.folder / "relocate.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r.get("off_cm", 1e9) < 20]
    print(f"{len(ok)} of {len(rows)} within 20 cm")


if __name__ == "__main__":
    main()
