"""How dark may it be for driving: does the robot still see what stands in its way, and does it still find its place on its map?

    python sim/lighting/getting_about.py see --house 5 --lux 100 10 1 0.1 --lamps 0 300      # needs the houses of sim/houses, no map
    python sim/lighting/getting_about.py find outputs/houses/5_tall_onepost_0 --lux 100 1    # a house mapped by sim/houses/map_house.py

see: from places all over the house, one look ahead and down. For each of 20 strips of the picture: how far is the nearest thing 5 cm to 1.5 m high,
up to 2.5 m away, by the robot's depth and really? "missed" is a strip where the robot sees nothing within 20 cm behind it, "ghost" one where it sees
something over 30 cm before anything stands there.
find: switched on in the dark somewhere in a house it mapped with good, even light, not knowing where it is: does it work it out?
Every room has its own ceiling light, scaled so that --lux falls on the floor or table before the robot; --lamps is the robot's own lamp, in lumens.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / p) for p in ("sim/houses", "robot/mapping", "robot", "robot/aharobot")]
import house as hs  # noqa: E402
from sim_base import SimBase, free_start  # noqa: E402

from vision import lighting  # noqa: E402

STRIPS, FAR = 20, 2.5


def light_up(h, b, lux, lamp, kind="plain"):
    """A light in the room the robot is in, or the simulator's even light for lux=None."""
    if lux is None:
        b.cam.lit = False
        return
    at = h.truth.room_of(*b.true[:2])
    poly = np.array(next((p for n, p in h.truth.rooms if n == at), h.truth.rooms[0][1]))
    lighting.ROOM = ((*poly.min(0), 0.0), (*poly.max(0), 2.5))
    os.environ |= {"HOMEBOT_LIGHT": kind, "HOMEBOT_LUX": str(lux), "HOMEBOT_LAMP": str(lamp)}
    b.cam.lit, b.cam.light = True, None


def nearest(depth, f, cam):
    """Distance over the floor to the nearest thing in each strip, inf for none within FAR."""
    hgt, w = depth.shape
    v, u = np.nonzero(depth[::3, ::3] > 0)
    z = depth[::3, ::3][v, u]
    P = cam[0] + np.c_[(3 * u + 0.5 - w / 2) / f, (3 * v + 0.5 - hgt / 2) / f, np.ones(len(u))] * z[:, None] @ cam[1].T
    r = np.hypot(*P[:, :2].T)
    ok = (P[:, 2] > 0.05) & (P[:, 2] < 1.5) & (r > 0.45)
    out = np.full(STRIPS, np.inf)
    for k in range(STRIPS):
        q = np.sort(r[ok & (3 * u * STRIPS // w == k)])
        if len(q) > 12:
            out[k] = q[12]
    return out


def see(a):
    h = hs.make_house(a.house, "tall_onepost", 0, 12)
    rng = np.random.default_rng(a.seed)
    places = [free_start(h, None, rng, clear=0.55) for _ in range(a.places)]
    os.environ["HOMEBOT_LIGHT"] = "plain"  # the camera is built with its light; turned off below where not wanted
    b = SimBase(h, places[0], a.seed)
    import mujoco

    for lamp in a.lamps:
        for lux in a.lux:
            lux = None if lux < 0 else lux
            n = missed = ghost = 0
            share = []
            for p in places:
                b.true = np.array(p, float)
                b._place(b.true)
                light_up(h, b, lux, lamp, a.light)
                _, depth, f, cam = b.look(0.0, 0.0)
                true = b.cam._render(b.d, "depth").astype(float)
                seg = b.cam._render(b.d, "seg")
                own = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & b.own[seg[..., 0]]
                true[own], depth = 0, np.where(own, 0, depth)
                t, g = nearest(true, f, cam), nearest(depth, f, cam)
                near = t < FAR
                n += int(near.sum())
                missed += int((near & (g > t + 0.2)).sum())
                ghost += int((g < np.minimum(t, FAR) - 0.3).sum())
                share.append(float(((depth > 0) & (true > 0)).sum() / max((true > 0).sum(), 1)))
            row = dict(test="see", house=a.house, light=a.light, lux=lux, lamp=lamp, exposure=a.exposure, frames=a.frames, things=n, missed=missed, ghost=ghost,
                       strips=STRIPS * len(places), depth_share=round(float(np.mean(share)), 2))
            save(a, row)


def find(a):
    from find_things import load
    from places import Places
    from slam import compose, inverse, wrap

    run = json.loads((a.folder / "run.json").read_text())
    z, poses, shots = load(a.folder)
    places = Places(shots, poses)
    shots.clear()
    h = hs.again(run)
    os.environ["HOMEBOT_LIGHT"] = "plain"
    b = None
    for lamp in a.lamps:
        for lux in a.lux:
            lux = None if lux < 0 else lux
            rng = np.random.default_rng(77 + a.seed)
            for _ in range(a.places):
                at = free_start(h, None, rng, clear=0.70)
                b = b or SimBase(h, at, seed=500 + a.seed)
                b.true, b.odom = at.copy(), np.zeros(3)
                b._place(at)
                light_up(h, b, lux, lamp, a.light)
                got, n = places.find_itself(b, moves=1)
                row = dict(test="find", house=run["house"], light=a.light, lux=lux, lamp=lamp, exposure=a.exposure, frames=a.frames,
                           room=h.truth.room_of(*at[:2]), pictures=n)
                if got is not None:
                    t = compose(inverse(z["start"]), b.true)
                    row |= dict(off_cm=round(100 * math.hypot(*(got - t)[:2]), 1), off_deg=round(abs(math.degrees(wrap(got[2] - t[2]))), 2))
                save(a, row)


def save(a, row):
    print(json.dumps(row), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / f"{row['test']}.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("test", choices=("see", "find"))
    a.add_argument("folder", nargs="?", type=Path)
    a.add_argument("--house", type=int, default=5)
    a.add_argument("--lux", type=float, nargs="+", default=[100, 10, 1, 0.1], help="-1: the simulator's own even light")
    a.add_argument("--lamps", type=float, nargs="+", default=[0])
    a.add_argument("--light", default="plain")
    a.add_argument("--exposure", type=float, default=0.033)
    a.add_argument("--frames", type=int, default=1)
    a.add_argument("--places", type=int, default=6)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=Path, default=Path("outputs/lighting"))
    a = a.parse_args()
    os.environ |= {"HOMEBOT_EXPOSURE": str(a.exposure), "HOMEBOT_FRAMES": str(a.frames)}
    {"see": see, "find": find}[a.test](a)


if __name__ == "__main__":
    main()
