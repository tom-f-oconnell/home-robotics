"""Can the left fingertips hold the garment on the tray all the way from above the drawer until it lies in it? (tray_bench.py --hold,
against layers that slide down the slope.) Uses tray_put.py's own search for the right arm and the base and, for every place where that works,
looks for a left arm motion that follows the tray. Only a search, nothing is moved in physics.

    python sim/clothes_storage/tray_hold_reach.py --homes 60,61 --types tshirt,trousers

`press`: a way was found as tray_put.py does it now. `hold`: also with the left hand following from before the tray tilts.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import tray_put as tp

pa, dr, g, al = tp.pa, tp.dr, tp.g, tp.al
X, Y, Z, P, S = *np.eye(3), tp.P, tp.S
IN = 0.03  # m from the tray's far end


def follow(w, d2, c2, base, qs, way, down, put, why):
    """Left arm targets for steps 0 to `down`, or None."""
    top = dr.TYPES[w.kind][0][2] + pa.TIP + 0.008
    for tip in np.radians((0, 20, 40, 55)):
        for turn in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
            for dx in (0, 0.04, -0.04, 0.08, -0.08):
                R0 = g.tcp_frame(np.array([0, np.sin(tip), -np.cos(tip)]), np.cos(turn) * X + np.sin(turn) * Y)
                for turns in (True, False):  # the hand tilts with the tray, or keeps its direction
                    g._set_base(w.m, d2, *base)
                    last, out = None, {}
                    for k in range(down, -1, -1):
                        p, a = way[k]
                        at, R = p + tp.rx(a) @ np.array([dx, -IN, top]), tp.rx(a) @ R0 if turns else R0
                        d2.qpos[c2.qadr[S]] = qs[k]
                        if last is None:
                            q, e = c2._ik_search(P, at, R, 100, 0.004)
                        else:
                            d2.qpos[c2.qadr[P]] = last
                            q, e = c2._ik_once(P, at, False, 100, None, R)
                        if e > 0.008 or (last is not None and np.abs(q[1:] - last[1:]).max() > 0.6):
                            why["out of reach in the drawer" if last is None else "can't follow"] += 1
                            break
                        d2.qpos[c2.qadr[P]] = q
                        if h := put(qs[k], k):
                            why[h] += 1
                            break
                        out[k] = last = q
                    if len(out) == down + 1:
                        return out
    return None


def job(a):
    robot, seed, kind, tries = a
    warnings.filterwarnings("ignore")
    t0, r = time.time(), dict(robot=robot, home=seed, type=kind)
    home = dr.random_home(seed)
    look = dr.World(seed, robot, home=home)
    look.reset(base=pa.sm.LOOK_BASE)
    pa.sm.arms_aside(look)
    spot, _ = pa.sm.choose_spot(pa.sm.learn(look), kind)
    if spot is None or spot.style != "flat":
        return r | dict(why="stands on its edge or no spot")
    w = dr.World(seed, robot, kind, home, tray=spot.facing, lies=(0.0, 0.0, 0.0))
    w.reset(base=(0.0, pa.CLEAR_Y, np.pi / 2))
    ctrl = al.Controller(w.m, w.d)
    g.close_gripper(ctrl, P)
    w.open_now(spot.drawer)
    way = tp.tray_path(w, spot)[0]
    why, seen, plain = Counter(), Counter(), tp.press_with

    def both(w, d2, c2, base, qs, press, put, down, why0):
        got = plain(w, d2, c2, base, qs, press, put, down, why0)
        if not got:
            return None
        seen["press"] += 1
        if follow(w, d2, c2, base, qs, way, down, put, why):
            seen["hold"] += 1
            return got
        return None if seen["press"] < 12 else got

    tp.press_with = both
    tp.plan(w, ctrl, spot, tries)
    return r | dict(drawer=spot.drawer, press=seen["press"] > 0, hold=seen["hold"] > 0, places=seen["press"], s=round(time.time() - t0),
                    why=None if seen["hold"] else dict(why.most_common(4)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost")
    ap.add_argument("--homes", default="60,61,62,63")
    ap.add_argument("--types", default="tshirt,trousers,sweater")
    ap.add_argument("--tries", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [(r, int(h), k, a.tries) for h in a.homes.split(",") for k in a.types.split(",") for r in a.robot.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
