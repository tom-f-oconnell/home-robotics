"""The robot is switched on somewhere in a house it has mapped before, not knowing where: does it work it out?

    python sim/houses/relocate.py outputs/houses/5_tall_onepost_0 [--times 6]

It looks round until two pictures agree on where it is (robot/mapping/places.py). Then it is scored against where it really is.
The wheels and the camera's noise are others than while mapping.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping"), str(HERE.parents[1] / "robot")) if p not in sys.path]
import house as hs  # noqa: E402
from find_things import load  # noqa: E402
from places import Places  # noqa: E402
from sim_base import SimBase, free_start  # noqa: E402
from slam import compose, inverse, wrap  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--times", type=int, default=6)
    a = a.parse_args()
    run = json.loads((a.folder / "run.json").read_text())
    z, poses, shots = load(a.folder)
    places = Places(shots, poses)
    shots.clear()
    h = hs.make_house(run["house"], run["robot"], run["seed"], run["junk_n"])
    rng = np.random.default_rng(77)
    b, rows = None, []
    for k in range(a.times):
        at = free_start(h, None, rng, clear=0.70)
        b = b or SimBase(h, at, seed=500 + run["seed"])
        b.true, b.odom = at.copy(), np.zeros(3)
        b._place(at)
        got, n = places.find_itself(b)
        row = dict(room=h.truth.room_of(*at[:2]), pictures=n)
        if got is not None:
            t = compose(inverse(z["start"]), b.true)
            row |= dict(off_cm=round(100 * math.hypot(*(got - t)[:2]), 1), off_deg=round(abs(math.degrees(wrap(got[2] - t[2]))), 2))
        rows.append(row)
        print(row, flush=True)
    (a.folder / "relocate.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r.get("off_cm", 1e9) < 20]
    print(f"{len(ok)} of {len(rows)} within 20 cm")


if __name__ == "__main__":
    main()
