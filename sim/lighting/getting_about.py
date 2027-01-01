"""How dark may it be for driving: does the robot still see what stands in its way, and does it still find its place on its map?

    python sim/lighting/getting_about.py see --house 5 --lux 100 10 1 0.1 --lamps 0 300      # needs the houses of sim/houses, no map
    python sim/lighting/getting_about.py find outputs/houses/5_tall_onepost_0 --lux 100 1    # a house mapped by sim/houses/map_house.py

see: from places all over the house, one look ahead and down, made into blocked and free floor as the mapping does (robot/mapping/floor_map.py), up to
2.5 m away. Against the same done with perfect depth: "missed" is the share of blocked 5 cm squares with no blocked one seen within 10 cm,
"ghost" the share of squares seen as blocked with nothing within 15 cm, "known" how much of the floor it can say anything about.
find: put down somewhere in a house it mapped with good, even light, not knowing where: how many single pictures tell it where it is ("right": within 25 cm
and 6 degrees), and how many mislead it? The robot itself goes by two that agree (robot/mapping/places.py).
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

NEAR = (0.5, 2.5)  # m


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


def spots(v, things):
    """Places (n, 2) within NEAR of the robot where it takes the floor to be blocked, or else free, by one picture."""
    r = np.hypot(*v.xy.T)
    return v.xy[(r > NEAR[0]) & (r < NEAR[1]) & ((v.stuff > 0) == things)]


def far_from(p, q, most):
    """Which of p have none of q within `most`."""
    from scipy.spatial import cKDTree

    return cKDTree(q).query(p)[0] > most if len(q) and len(p) else np.ones(len(p), bool)


def see(a):
    h = hs.make_house(a.house, "tall_onepost", 0, 12)
    rng = np.random.default_rng(a.seed)
    places = [free_start(h, None, rng, clear=0.55) for _ in range(a.places)]
    os.environ["HOMEBOT_LIGHT"] = "plain"  # the camera is built with its light; turned off below where not wanted
    b = SimBase(h, places[0], a.seed)
    import mujoco
    from floor_map import put_right, stereo_offset, view

    off = 0.0
    for lamp in a.lamps:
        for lux in a.lux:
            lux = None if lux < 0 else lux
            n = missed = seen = ghost = known = there = 0
            for p in places:
                b.true = np.array(p, float)
                b._place(b.true)
                light_up(h, b, lux, lamp, a.light)
                _, depth, f, cam = b.look(0.0, 0.0)
                true = b.cam._render(b.d, "depth").astype(float)
                seg = b.cam._render(b.d, "seg")
                own = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & b.own[seg[..., 0]]
                true = np.where(own | (true > 6), 0, true)
                want = view(true, f, cam, b.body)
                try:
                    c = stereo_offset(depth, f, cam)
                    off = off if c is None else c
                    got = view(put_right(depth, off), f, cam, b.body)
                    t, g, free = spots(want, True), spots(got, True), spots(got, False)
                except (ValueError, IndexError, np.linalg.LinAlgError):  # no depth to speak of
                    t, g, free = spots(want, True), np.zeros((0, 2)), np.zeros((0, 2))
                n, seen = n + len(t), seen + len(g)
                missed += int(far_from(t, g, 0.10).sum())
                ghost += int(far_from(g, t, 0.15).sum())
                known += len(g) + len(free)
                there += len(t) + len(spots(want, False))
            row = dict(test="see", house=a.house, light=a.light, lux=lux, lamp=lamp, exposure=a.exposure, frames=a.frames, things=n,
                       missed=round(missed / max(n, 1), 3), ghost=round(ghost / max(seen, 1), 3), known=round(known / max(there, 1), 2))
            save(a, row)


def find(a):
    from find_things import load
    from floor_map import put_right, stereo_offset
    from places import PANS, UP, Places
    from slam import compose, inverse, wrap

    run = json.loads((a.folder / "run.json").read_text())
    z, poses, shots = load(a.folder)
    places = Places(shots, poses)
    places.squint = 0.0
    shots.clear()
    h = hs.again(run)
    os.environ["HOMEBOT_LIGHT"] = "plain"
    b = None
    for lamp in a.lamps:
        for lux in a.lux:
            lux = None if lux < 0 else lux
            rng = np.random.default_rng(77 + a.seed)
            right = wrong = n = 0
            off = []
            for _ in range(a.places):
                at = free_start(h, None, rng, clear=0.70)
                b = b or SimBase(h, at, seed=500 + a.seed)
                b.true, b.odom = at.copy(), np.zeros(3)
                b._place(at)
                light_up(h, b, lux, lamp, a.light)
                true = compose(inverse(z["start"]), b.true)
                for pan in PANS:
                    rgb, depth, f, cam = b.look(pan, UP)
                    n += 1
                    try:
                        c = stereo_offset(depth, f, cam)
                        places.squint = places.squint if c is None else c
                        got = places.look(rgb, put_right(depth, places.squint), f, cam)[:1]
                    except (ValueError, IndexError, np.linalg.LinAlgError):  # no depth to speak of
                        got = []
                    for pose, _ in got:
                        e = math.hypot(*(pose - true)[:2])
                        ok = e < 0.25 and abs(wrap(pose[2] - true[2])) < 0.1
                        right, wrong = right + ok, wrong + (not ok)
                        off += [round(100 * e, 1)] if ok else []
            save(a, dict(test="find", house=run["house"], light=a.light, lux=lux, lamp=lamp, exposure=a.exposure, frames=a.frames, pictures=n, right=int(right),
                         wrong=int(wrong), cm=float(np.median(off)) if off else None))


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
