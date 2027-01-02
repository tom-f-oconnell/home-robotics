"""The robot is switched on in a house it has mapped and searched, and drives up to the things it isn't sure of.

    python sim/houses/look_again.py outputs/houses/5_tall_onepost_0

Needs map_house.py and find_things.py first. Corrects house_things.yaml and writes look_again.json with the score before and after.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping"), str(HERE.parents[1] / "robot")) if p not in sys.path]
import things as th  # noqa: E402
from closer import look_again  # noqa: E402
from find_things import ITEMS, check  # noqa: E402
from go_to import switch_on  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--seed", type=int, default=3)
    a = a.parse_args()
    words = th.WANTED | th.OTHERS
    found = th.gather(pickle.loads((a.folder / "sightings.pkl").read_bytes()), words, list(words), th.WANTED)
    real = json.loads((a.folder / "real.json").read_text())
    on = switch_on(a.folder, a.seed)
    if on is None:
        return
    e, b, h, at, start = on
    was = check(found, real, start)
    better = look_again(e, found, ITEMS, log=lambda s: print(s, flush=True))
    after = [f for f in found if f.name not in better] + list(better.values())
    now = check(after, real, start)
    for k in now:
        if k in better:
            print(f"{k:15} {was[k]['right']} -> {now[k]['right']}")
    print(f"{sum(v['right'] for v in was.values())} -> {sum(v['right'] for v in now.values())} of {len(now)}; {e.total:.0f} m, {len(e.map.views)} pictures, "
          f"bumped into {b.touched or 'nothing'}, ran over {sorted(b.ran_over) or 'nothing'}")
    (a.folder / "look_again.json").write_text(json.dumps(dict(before=was, after=now, looked_into=sorted(better), driven_m=round(e.total, 1),
                                                              bumped=b.touched, ran_over=sorted(b.ran_over)), indent=1))
    f = a.folder / "house_things.yaml"
    items = [t for t in yaml.safe_load(f.read_text())["items"] if t["name"] not in better]
    f.write_text(yaml.safe_dump({"items": items + [g.entry(1) | dict(closer=True) for g in better.values()]}, sort_keys=False))


if __name__ == "__main__":
    main()
