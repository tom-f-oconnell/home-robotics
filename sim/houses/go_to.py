"""The robot is switched on in a house it has mapped and searched, and sent to one thing after another by name.

    python sim/houses/go_to.py outputs/houses/5_tall_onepost_0 [dishwasher "litter box" ...]

Needs map_house.py and find_things.py first. It finds itself on the map, drives up to each thing and turns to face it. Right is:
the front of its base stops within 1 m of the real thing, with the real thing's middle less than 45 degrees off straight ahead (the head
turns further than that; in a narrow place the base can't always turn).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping"), str(HERE.parents[1] / "robot")) if p not in sys.path]
import house as hs  # noqa: E402
from map_house import CELL, reachable  # noqa: E402
import yaml  # noqa: E402
from explore import Explorer  # noqa: E402
from find_things import ITEMS, load  # noqa: E402
from places import Follow, Places  # noqa: E402
from route import HEAD, STEP, Routes  # noqa: E402
from sim_base import SimBase, free_start  # noqa: E402
from slam import compose, inverse, wrap  # noqa: E402


def stand_before(r, e, st, thing, gap=(0.30, 1.0)):
    """The reachable place nearest by from which the robot faces the thing, close up, with nothing between."""
    c, half = np.array(thing["location"]["pos"][:2]), np.array(thing["size_m"][:2]) / 2
    xs, ys = r.f.centre(np.arange(r.N) * STEP, np.arange(r.N) * STEP)
    X, Y = np.meshgrid(xs, ys)
    off = np.hypot(np.maximum(np.abs(X - c[0]) - half[0], 0), np.maximum(np.abs(Y - c[1]) - half[1], 0))
    best = None
    for h in range(16):
        turn = np.abs(wrap(np.arctan2(c[1] - Y, c[0] - X) - HEAD[h]))
        ok = (off > gap[0]) & (off < gap[1]) & (turn < 0.45) & np.isfinite(r.dist3[h])
        cost = np.where(ok, r.dist3[h] + 2.0 * off + 3.0 * turn, np.inf)
        k = int(cost.argmin())
        if np.isfinite(cost.flat[k]) and (best is None or cost.flat[k] < best[0]):
            best = (cost.flat[k], np.ravel_multi_index((h, *np.unravel_index(k, cost.shape)), r.dist3.shape))
    return best and best[1]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("names", nargs="*")
    a.add_argument("--seed", type=int, default=3)
    a = a.parse_args()
    run = json.loads((a.folder / "run.json").read_text())
    real = json.loads((a.folder / "real.json").read_text())
    z, poses, shots = load(a.folder)
    start, places = z["start"], Places(shots, poses)
    shots.clear()
    known = {}
    for t in yaml.safe_load((a.folder / "house_things.yaml").read_text())["items"]:
        if t["location"]["known"]:
            known.setdefault(t["name"], t)
    h = hs.make_house(run["house"], run["robot"], run["seed"], run["junk_n"])
    at = free_start(h, None, np.random.default_rng(a.seed), clear=0.72)
    b = SimBase(h, at, seed=700 + a.seed)
    got, n = places.find_itself(b)
    if got is None:
        print("does not know where it is")
        return
    print(f"knows where it is after {n} pictures", flush=True)
    e = Explorer(b, Follow(places, got, got), log=print, keep=False)
    e.off = compose(got, inverse(b.odom))  # from here on the wheels count in the map's frame
    e.fix, e.at_fix, e.squint = got, e.odom, places.squint
    f = pickle.loads((a.folder / "floor.pkl").read_bytes())
    e.map.views, e.map.clear, e.map.felt, e.poses = f["views"], f["clear"], f["felt"], f["poses"]
    e.fix, e.at_fix = got, np.array(b.odom, float)
    e.map.bold = f.get("bold", True)
    # what the base can really get within 1.2 m of: the rest can't be asked of it
    iy, ix = np.nonzero(reachable(h, at, b.body))
    floor = np.c_[h.truth.x0 + (ix + 0.5) * CELL, h.truth.y0 + (iy + 0.5) * CELL]
    near = {t["name"]: False for t in real}
    for t in real:
        near[t["name"]] |= bool((np.hypot(*np.maximum(np.abs(floor - t["pos"][:2]) - t["half"][:2], 0).T) < 1.2).any())
    rows = []
    for name in a.names or ITEMS:
        if name not in known or not any(t["name"] == name for t in real):
            rows.append(dict(name=name, within_reach=near.get(name, False), right=False, why="not found on the map" if name not in known else "not in this house"))
            print(rows[-1], flush=True)
            continue
        for again in range(2):
            ok = e.go(lambda r: stand_before(r, e, None, known[name]), name, most=70)
            if ok or e.last == "took too long":
                break
            e.map.felt.clear()  # what it bumped into on the last trip may shut it in
            for pan in (0.0, 0.9, -0.9):  # its place may be some cm off, which puts it inside the furniture on the map
                e.see(pan, -0.45, add=False)
        c = np.array(known[name]["location"]["pos"][:2])
        for _ in range(2):  # face it
            d = c - e.pose[:2]
            turn = wrap(math.atan2(d[1], d[0]) - e.pose[2])
            st = e.redraw()
            after = Routes(st, e.map, compose(e.pose, (0, 0, turn)), b.body, 0.02)  # it must be able to drive off again
            if e._fits(st, e.pose, turn, 0.0) and after.s0 is not None and np.isfinite(after.dist).sum() > 2000:
                e.turn(turn)
            e.see(add=False)
        best = None
        for t in real:
            if t["name"] != name:
                continue
            p, half = np.array(t["pos"][:2]), np.array(t["half"][:2])
            nose = compose(b.true, (b.body[1], 0, 0))[:2]
            gap = float(np.hypot(*np.maximum(np.abs(nose - p) - half, 0)))
            turn = abs(math.degrees(wrap(math.atan2(*(p - b.true[:2])[::-1]) - b.true[2])))
            if best is None or gap < best[0]:
                best = (gap, turn)
        q = compose(inverse(start), b.true)
        rows.append(dict(name=name, within_reach=near[name], right=bool(best[0] < 1.0 and best[1] < 45), arrived=ok or e.last, gap_cm=round(100 * best[0]), off_deg=round(best[1], 1),
                         knows_its_place_cm=round(100 * math.hypot(*(e.pose - q)[:2]), 1), driven_m=round(e.total, 1)))
        print(rows[-1], flush=True)
    (a.folder / "go_to.json").write_text(json.dumps(dict(started_in=h.truth.room_of(*at[:2]), bumped=b.touched, ran_over=sorted(b.ran_over), trips=rows), indent=1))
    print(f"{sum(r['right'] for r in rows)} of {len(rows)}; bumped into {b.touched or 'nothing'}, ran over {sorted(b.ran_over) or 'nothing'}")


if __name__ == "__main__":
    main()
