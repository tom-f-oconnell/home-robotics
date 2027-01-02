"""Search a mapped house (map_house.py's output) for what the chores need, and score the answers.

    python sim/houses/find_things.py outputs/houses/5_tall_onepost_0 [--pictures 70]

Writes things.json, things.png and, for the robot, house_things.yaml (entries like homebot/data/house_tools.yaml).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping"), str(HERE.parents[1] / "robot")) if p not in sys.path]
from slam import compose  # noqa: E402
from things import SURE  # noqa: E402

ITEMS = ("dishwasher", "knife block", "litter box", "cat bowls", "laundry basket", "folding table", "dresser", "bed", "sink", "toilet")


@lru_cache(24)
def _read(path, flags):
    return cv2.imread(path, flags)


class Stored:
    """A picture on disk, read when it is looked at: 500 of them together are 2 GB."""

    def __init__(self, name, f, cam):
        self.name, self.f, self.cam = name, f, cam

    @property
    def rgb(self):
        return _read(self.name + ".jpg", cv2.IMREAD_COLOR)[..., ::-1]

    @property
    def depth(self):
        return _read(self.name + ".png", cv2.IMREAD_UNCHANGED)


def load(folder):
    z = np.load(folder / "map.npz")
    ids = [int(i) for i in z["ids"]]
    poses = {k: p for k, p in zip(ids, z["poses"]) if np.isfinite(p).all()}
    shots = {k: Stored(str(folder / f"shots/{k:04d}"), float(f), (p, R)) for k, f, p, R in zip(ids, z["f"], z["cam_p"], z["cam_R"])}
    return z, poses, shots


def check(found, things, start):
    """For each item: is the robot's first answer the thing? How far off is its middle?"""
    out = {}
    for name in ITEMS:
        real = [t for t in things if t["name"] == name]
        if not real:
            continue
        mine = [f for f in found if f.name == name and f.score >= SURE]
        row = dict(real=len(real), right=False)
        for rank, f in enumerate(mine[:5], 1):
            p = compose(start, (*f.pos[:2], 0))[:2]
            off = [np.maximum(np.abs(p - np.array(t["pos"][:2])) - t["half"][:2], 0) for t in real]
            i = int(np.argmin([np.hypot(*o) for o in off]))
            hit = np.hypot(*off[i]) < 0.25 and abs(f.pos[2] - real[i]["pos"][2]) < real[i]["half"][2] + 0.35
            if rank == 1:
                row |= dict(score=round(f.score, 2), answer=[round(float(v), 2) for v in p], also=f.also)
            if hit:
                row |= dict(right=rank == 1, rank=rank, off_cm=round(100 * float(np.hypot(*(p - real[i]["pos"][:2])))))
                break
        out[name] = row
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--pictures", type=int, default=70)
    a.add_argument("--again", action="store_true", help="use the sightings saved by the last run")
    a = a.parse_args()
    import things as th

    z, poses, shots = load(a.folder)
    save = a.folder / "sightings.pkl"
    if a.again:
        words = th.WANTED | th.OTHERS
        found = th.gather(pickle.loads(save.read_bytes()), words, list(words), th.WANTED)
    else:
        keep, old = [], th.gather
        th.gather = lambda hits, *r: (keep.extend(hits), old(hits, *r))[1]
        found = th.find(shots, poses, pictures=a.pictures, log=lambda s: print(s, flush=True))
        save.write_bytes(pickle.dumps(keep))
    real = json.loads((a.folder / "real.json").read_text())
    res = check(found, real, z["start"])
    (a.folder / "things.json").write_text(json.dumps(res, indent=1))
    n, rows = {}, []
    for f in found:
        if n.get(f.name, 0) < (1 if f.score < 0.25 else 4):  # the best one for each name, however unsure
            n[f.name] = n.get(f.name, 0) + 1
            rows.append(f.entry(n[f.name]))
    import yaml

    (a.folder / "house_things.yaml").write_text(yaml.safe_dump({"items": rows}, sort_keys=False))
    sheet(found, shots, a.folder / "things.png")
    for k, v in res.items():
        print(f"{k:15} {'RIGHT' if v['right'] else 'wrong' if 'answer' in v else 'not found':9} {v}")
    print(f"{sum(v['right'] for v in res.values())} of {len(res)}")


def sheet(found, shots, path):
    """The best look at each item."""
    tiles = []
    for name in ITEMS:
        f = next((f for f in found if f.name == name), None)
        if f is None:
            continue
        s, k, b = f.seen[0]
        im = shots[k].rgb[..., ::-1].copy()
        x0, y0, x1, y1 = b.astype(int)
        cv2.rectangle(im, (x0, y0), (x1, y1), (40, 90, 240), 4)
        im = cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (480, 30), (30, 30, 30), -1)
        cv2.putText(im, f"{name}  {f.score:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % 5:
        tiles.append(np.full((360, 480, 3), 255, np.uint8))
    if tiles:
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i: i + 5]) for i in range(0, len(tiles), 5)]))


if __name__ == "__main__":
    main()
