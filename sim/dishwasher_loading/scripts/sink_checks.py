"""Checks behind the README's "Bowls in a sink" section (AhaRobot, stock 12 cm gripper).

    # an upright bowl on the sink floor: rim pick from above, turn-over at the counter edge
    # with the left hand holding, two-hand carry into the rack
    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/sink_checks.py bowl --at -1.325 0.30 --depth 0.20

    # the deepest sink whose floor the right hand's fingertips reach at the sink's centre,
    # for each hand tilt and approach side (fingers opening up and down)
    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/sink_checks.py reach --tilts 0 30 45 60 90

    # on a flat counter: how low the grasp point gets with the fingers opening up and down
    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/sink_checks.py low --tilts 0 15 30 45
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dishwasher_loading import aharobot_loading as al  # noqa: E402
from dishwasher_loading.aharobot_loading import g, scene  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])
SIDES = {"from the front": np.array([0.0, 1.0, 0.0]),
         "pointing right": np.array([1.0, 0.0, 0.0]),
         "pointing left": np.array([-1.0, 0.0, 0.0])}
DEPTHS = (0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25)
HEIGHTS = (0.015, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.14)


def hand_frame(tilt, dirv):
    """TCP frame for a hand pointing along dirv, tilted `tilt` below level, with its fingers
    opening up and down (what picking under an upside-down bowl's rim needs)."""
    return g.tcp_frame(np.cos(tilt) * dirv - np.sin(tilt) * Z, np.sin(tilt) * dirv + np.cos(tilt) * Z)


def reachable(env, it, p, R):
    """Does any base pose put the right hand at (p, R) with the robot touching nothing?
    Returns (yes or no, the three things it hit most often)."""
    st: dict = {}
    plan = g.plan_base(env.model, env.data, "r", [(p, R)], near=p, ignore=[it.name], radii=(0.34, 0.46, 0.58),
                       n_dirs=16, yaw_offsets=(0.0, 0.5, -0.5, 1.0, -1.0), keep_out=al.chassis_blocked,
                       self_collide=True, stats=st)
    return plan is not None, sorted(st.get("hits", {}).items(), key=lambda kv: -kv[1])[:3]


def bowl(args):
    al.set_sink_depth(args.depth)
    al.SINK, al.WIRE_RACK = True, not args.solid_rack
    al.BOWL_AT = (args.at[0], args.at[1], scene.SINK_FLOOR_Z + 0.002)
    t0 = time.time()
    tr = al.run_trial(args.seed, "bowl", regrasp="held_two_hands")
    print(f"sink {args.depth * 100:.0f} cm deep, upright bowl on its floor at ({args.at[0]}, {args.at[1]}):",
          "PASS" if tr.success else f"FAIL at '{tr.stage}'", f"({time.time() - t0:.0f} s)")
    for n in tr.notes:
        print("   ", n)
    return tr.success


def reach(args):
    al.SINK = True
    for tilt_deg in args.tilts:
        for name, dirv in SIDES.items():
            best, why = None, None
            for depth in DEPTHS:
                al.set_sink_depth(depth)
                env, it = al.build(0, "bowl")
                ok, hits = reachable(env, it, scene.DRAIN_C + np.array([0, 0, args.height]),
                                     hand_frame(np.radians(tilt_deg), dirv))
                if not ok:
                    why = (depth, hits)
                    break
                best = depth
            print(f"hand {tilt_deg:.0f} deg below level, {name}: deepest sink reached "
                  f"{'none' if best is None else f'{best * 100:.0f} cm'}; first failure {why}", flush=True)


def low(args):
    env, it = al.build(0, "bowl")
    for tilt_deg in args.tilts:
        for name, dirv in SIDES.items():
            R = hand_frame(np.radians(tilt_deg), dirv)
            lowest, why = None, None
            for h in HEIGHTS:
                ok, hits = reachable(env, it, np.array([al.STAGE[0], args.back, scene.COUNTER_Z + h]), R)
                if ok:
                    lowest = h
                    break
                why = hits[:2]
            print(f"{args.back * 100:.0f} cm behind the counter edge, hand {tilt_deg:.0f} deg below level, {name}: "
                  f"lowest grasp point {'none' if lowest is None else f'{lowest * 100:.1f} cm'} above the counter; "
                  f"below that it hits {why}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="check", required=True)
    b = sub.add_parser("bowl", help="upright bowl on the sink floor, whole route into the rack")
    b.add_argument("--at", type=float, nargs=2, default=(-1.325, 0.30), metavar=("X", "Y"),
                   help="bowl centre; the sink spans x -1.55..-1.10, y 0.10..0.50")
    b.add_argument("--depth", type=float, default=0.20, help="sink depth in metres")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--solid-rack", action="store_true", help="solid rack base instead of the wire rack")
    b.set_defaults(fn=bowl)
    r = sub.add_parser("reach", help="deepest sink floor the fingertips reach, by hand tilt")
    r.add_argument("--tilts", type=float, nargs="+", default=[0, 15, 30, 45, 60, 75, 90])
    r.add_argument("--height", type=float, default=0.015, help="grasp point above the sink floor (m)")
    r.set_defaults(fn=reach)
    lo = sub.add_parser("low", help="lowest grasp point above a flat counter, by hand tilt")
    lo.add_argument("--tilts", type=float, nargs="+", default=[0, 15, 30, 45])
    lo.add_argument("--back", type=float, default=0.25, help="distance behind the counter's front edge (m)")
    lo.set_defaults(fn=low)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
