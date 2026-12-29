"""Dishwasher unloading (cutlery via the basket) for the stock AhaRobot or the
HYPOTHETICAL pitch-arm variant, using sim/dish_unloading's scripted expert unchanged:
lift the cutlery basket out, empty it onto the counter, then put each piece in its
organiser slot.

    MUJOCO_GL=egl python sim/design_study/unload_trials.py --variant pitch --seeds 0 1
    MUJOCO_GL=egl python sim/design_study/unload_trials.py --variant pitch --method pour
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim" / "dish_unloading"))

from dish_unloading import scene  # noqa: E402
from dish_unloading.aharobot_unload import AhaRobotUnloader, AhaRobotUnloadEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", "--robot", default="pitch", help="a robot from robot/aharobot/variants.py")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--method", default="tip", choices=("tip", "pour"), help="how to empty the basket")
    ap.add_argument("--basket-only", action="store_true")
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple",
                    help="simple boxes (default), or real: a traced RoboCasa model with solid wires and tines")
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    for seed in args.seeds:
        t0 = time.time()
        env = AhaRobotUnloadEnv(variant=args.variant)
        env.reset(seed=seed)
        u = AhaRobotUnloader(env)
        if args.basket_only:
            a = u.dump_basket(method=args.method)
            on_counter = [n for n in u._cutlery() if not u._in_basket(n)]
            print(json.dumps(dict(seed=seed, basket=[a.stage, a.ok, a.note], pieces_out=len(on_counter),
                                  pieces=len(u._cutlery()), wall_s=round(time.time() - t0, 1))), flush=True)
            continue
        rep = u.run_cutlery()
        print(json.dumps(dict(seed=seed, summary=rep.summary,
                              attempts=[[a.item, a.stage, a.ok, a.note] for a in rep.attempts],
                              wall_s=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
