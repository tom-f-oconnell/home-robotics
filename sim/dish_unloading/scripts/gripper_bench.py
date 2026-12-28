"""Can AhaRobot's gripper handle each kind of dishwasher item?

For each item it plans a base pose, grasps it where it sits in the dishwasher with
real contact (no welds), lifts it 25 cm, stows it, drives to the bare left counter
and sets it down. Cutlery hanging from the fingers falls flat when let go, so the
set-down doubles as "tipping it out"; the bench then tries to pick it up again
flat off the counter.

    MUJOCO_GL=egl python scripts/gripper_bench.py --seed 2 --types fork spoon
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading.aharobot_unload import AhaRobotUnloadEnv, AhaRobotUnloader  # noqa: E402
from dish_unloading.items import CUTLERY  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--types", nargs="+", default=None)
    ap.add_argument("--max-per-type", type=int, default=2)
    ap.add_argument("--upper", action="store_true", help="upper rack pulled out (cups, bowls, chef knife)")
    args = ap.parse_args()
    env = AhaRobotUnloadEnv()
    env.reset(seed=args.seed, options={"upper_rack_out": args.upper})
    rack = "dishwasher_upper" if args.upper else "dishwasher_lower"
    names, per = [], {}
    for it in env.layout.to_unload:
        if it.where != rack or (args.types and it.type not in args.types):
            continue
        if per.get(it.type, 0) < args.max_per_type:
            names.append(it.name)
            per[it.type] = per.get(it.type, 0) + 1
    u = AhaRobotUnloader(env)
    rows = []
    for k, n in enumerate(names):
        row = {"item": n, "type": env._item_type[n]}
        a = u.pick(n)
        row["pick"] = [a.stage, a.ok, a.note]
        if a.ok:
            b = u.place_on_counter(n, xy=(-0.85 + 0.12 * (k % 4), 0.25 + 0.15 * (k // 4 % 2)))
            row["set_down"] = [b.stage, b.ok, b.note]
            if b.ok and env._item_type[n] in CUTLERY:
                c = u.pick(n)  # pick it again, now lying flat
                row["repick_flat"] = [c.stage, c.ok, c.note]
                if c.ok:
                    u.place_on_counter(n, xy=(-0.85 + 0.12 * (k % 4), 0.25 + 0.15 * (k // 4 % 2)))
        print(json.dumps(row), flush=True)
        rows.append(row)


if __name__ == "__main__":
    main()
