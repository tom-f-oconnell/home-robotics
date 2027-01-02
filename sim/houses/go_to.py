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
from arrive import before, line_up  # noqa: E402
from explore import Explorer  # noqa: E402
from find_things import ITEMS, load  # noqa: E402
from places import Follow, Places  # noqa: E402
from route import Routes  # noqa: E402
from sim_base import SimBase, free_start  # noqa: E402
from shape import Shape  # noqa: E402
from slam import compose, inverse, wrap  # noqa: E402
from things import look_closer  # noqa: E402


def approach(e, thing, label, gap=(0.30, 1.0)):
    """Drives to where the robot faces a thing of the house list. gap: how far off it may stop, m."""
    for _ in range(2):
        if e.carefully(lambda: e.go(lambda r: before(r, thing["location"]["pos"], np.array(thing["size_m"]) / 2, gap), label, most=70)):
            return True
        if e.last == "took too long":
            break
        e.map.felt.clear()  # what it bumped into on the last trip may shut it in
        for pan in (0.0, 0.9, -0.9):  # its place may be some cm off, which puts it inside the furniture on the map
            e.see(pan, -0.45, add=False)
    return False


def switch_on(folder, seed, log=print):
    """(explorer, base, house, where it was put down, start of the map), or None if it doesn't find itself."""
    run = json.loads((folder / "run.json").read_text())
    z, poses, shots = load(folder)
    places = Places(shots, poses)
    shots.clear()
    h = hs.again(run)
    at = free_start(h, None, np.random.default_rng(seed), clear=0.72)
    b = SimBase(h, at, seed=700 + seed)
    got, n = places.find_itself(b)
    if got is None:
        print("does not know where it is")
        return None
    print(f"knows where it is after {n} pictures", flush=True)
    e = Explorer(b, Follow(places, got, got), log=print, keep=False)
    e.off = compose(got, inverse(b.odom))  # from here on the wheels count in the map's frame
    e.fix, e.at_fix, e.squint = got, e.odom, places.squint
    f = pickle.loads((folder / "floor.pkl").read_bytes())
    e.map.views, e.map.clear, e.map.felt, e.poses = f["views"], f["clear"], f["felt"], f["poses"]
    e.map.bold, e.map.laid = f.get("bold", True), f.get("laid", [])
    return e, b, h, at, z["start"]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("names", nargs="*")
    a.add_argument("--seed", type=int, default=3)
    a = a.parse_args()
    real = json.loads((a.folder / "real.json").read_text())
    known, guess = {}, {}
    for t in yaml.safe_load((a.folder / "house_things.yaml").read_text())["items"]:
        (known if t["location"]["known"] else guess).setdefault(t["name"], t)
    on = switch_on(a.folder, a.seed)
    if on is None:
        return
    e, b, h, at, start = on
    # what the base can really get within 1.2 m of: the rest can't be asked of it
    iy, ix = np.nonzero(reachable(h, at, b.body))
    floor = np.c_[h.truth.x0 + (ix + 0.5) * CELL, h.truth.y0 + (iy + 0.5) * CELL]
    near = {t["name"]: False for t in real}
    for t in real:
        near[t["name"]] |= bool((np.hypot(*np.maximum(np.abs(floor - t["pos"][:2]) - t["half"][:2], 0).T) < 1.2).any())
    rows = []
    for name in a.names or ITEMS:
        if name not in known and name in guess:  # it has an idea, but isn't sure: go there and look from close by
            p = guess[name]["location"]["pos"]
            if not approach(e, guess[name], f"perhaps {name}", (0.30, 1.8)):
                print(f"  can't get near what may be the {name}: {e.last}", flush=True)
            else:
                f = look_closer(b, e.pose, p, name)
                print(f"  {name}: {'it is' if f else 'still not sure'}", f and f.also, flush=True)
                if f:
                    known[name] = f.entry(1) | dict(closer=True)
        if name not in known or not any(t["name"] == name for t in real):
            rows.append(dict(name=name, within_reach=near.get(name, False), right=False, why="not found on the map" if name not in known else "not in this house"))
            print(rows[-1], flush=True)
            continue
        ok = approach(e, known[name], name)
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
        rows.append(dict(name=name, looked_closer="closer" in known[name], within_reach=near[name], right=bool(best[0] < 1.0 and best[1] < 45), arrived=ok or e.last, gap_cm=round(100 * best[0]), off_deg=round(best[1], 1),
                         knows_its_place_cm=round(100 * math.hypot(*(e.pose - q)[:2]), 1), driven_m=round(e.total, 1)))
        print(rows[-1], flush=True)
        if name == "litter box" and ok:  # cleaning it needs its place to 3 cm and 8 degrees
            t = next(t for t in h.things if t.name == name)
            k = h.m.body(t.body).id
            fit = line_up(e, Shape.of_bodies(h.m, [t.body], front=(0, -1), opening=(0.11, 0.125, 0.32)), c)
            R, p = h.d.xmat[k].reshape(3, 3), h.d.xpos[k]
            q = compose(inverse(b.true), (p[0], p[1], math.atan2(R[1, 0], R[0, 0])))
            rows[-1]["lined_up"] = dict(sure=fit.sure, off_cm=round(100 * math.hypot(*(fit.pose - q)[:2]), 1), off_deg=round(abs(math.degrees(wrap(fit.pose[2] - q[2]))), 1))
            print("  lined up:", rows[-1]["lined_up"], f"score {fit.score:.2f}, next best {fit.rival:.2f}", flush=True)
    (a.folder / "go_to.json").write_text(json.dumps(dict(started_in=h.truth.room_of(*at[:2]), bumped=b.touched, ran_over=sorted(b.ran_over), trips=rows), indent=1))
    print(f"{sum(r['right'] for r in rows)} of {len(rows)}; bumped into {b.touched or 'nothing'}, ran over {sorted(b.ran_over) or 'nothing'}")


if __name__ == "__main__":
    main()
