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
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading import scene  # noqa: E402
from dish_unloading.aharobot_unload import AhaRobotUnloadEnv, AhaRobotUnloader  # noqa: E402
from dish_unloading.items import CUTLERY  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--alone", action="store_true", help="a fresh scene per item, with only the dishes around it "
                    "(plates, cutlery or the upper rack): faster, and one failure can't disturb the next")
    ap.add_argument("--gone", nargs="+", default=[], help="item types taken out before the robot starts, as if it "
                    "had unloaded them earlier (moved by the simulator, not lifted)")
    ap.add_argument("--pick-only", action="store_true", help="stop once the item is lifted out")
    ap.add_argument("--gripper", default=None, help="overrides the robot's gripper: stock, flat_pads or wide_flat_pads (hypothetical)")
    ap.add_argument("--types", nargs="+", default=None)
    ap.add_argument("--max-per-type", type=int, default=2)
    ap.add_argument("--upper", action="store_true", help="upper rack pulled out (cups, bowls, chef knife)")
    ap.add_argument("--flat", action="store_true",
                    help="first move the chosen cutlery out of the dishwasher to lie flat on the counter")
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple",
                    help="simple boxes (default), or real: a traced RoboCasa model with solid wires and tines")
    ap.add_argument("--robot", "--variant", default="stock", help="a robot from robot/aharobot/variants.py")
    ap.add_argument("--noslip", type=int, default=10, help="friction pass that stops held dishes creeping; "
                    "0 is several times faster and matches results before 2026-12-29 evening")
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    env = AhaRobotUnloadEnv(gripper=args.gripper, variant=args.robot, noslip=args.noslip)
    env.reset(seed=args.seed, options={"upper_rack_out": args.upper})
    rack = "dishwasher_upper" if args.upper else "dishwasher_lower"
    if args.flat:
        rack = None
    names, per = [], {}
    for it in env.layout.to_unload:
        if (rack and it.where != rack) or (args.types and it.type not in args.types):
            continue
        if per.get(it.type, 0) < args.max_per_type:
            names.append(it.name)
            per[it.type] = per.get(it.type, 0) + 1
    if args.flat:
        import mujoco

        from dish_unloading.scene import COUNTER_Z, quat_from_axes

        m, d = env.model, env.data
        for k, n in enumerate(names):
            adr = m.joint(f"{n}_free").qposadr[0]
            d.qpos[adr:adr + 3] = [-0.85 + 0.12 * (k % 4), 0.20 + 0.18 * (k // 4 % 2), COUNTER_Z + 0.01]
            d.qpos[adr + 3:adr + 7] = quat_from_axes(x=[0, 1.0, 0], z=[0, 0, 1.0])
            d.qvel[m.joint(f"{n}_free").dofadr[0]:][:6] = 0
        mujoco.mj_forward(m, d)
        env.settle(500)
    u = AhaRobotUnloader(env, storage="not needed for the counter" if args.alone else None)
    rows, types = [], dict(env._item_type)
    for k, n in enumerate(names):
        t = types[n]
        row = {"item": n, "type": t}
        t0 = time.time()
        if args.alone:
            only = "upper" if args.upper else "plates" if "plate" in t else "cutlery"
            env.reset(seed=args.seed, options={"upper_rack_out": args.upper, "only": only})
            u = AhaRobotUnloader(env, storage=u.storage)
        if args.gone:
            for i, it in enumerate(env.layout.items):
                if it.type in args.gone and it.name != n:
                    env.data.qpos[env.model.joint(f"{it.name}_free").qposadr[0]:][:3] = [-4 - 0.4 * i, -4, 0.1]
            env.settle(300)
        a = u.pick(n)
        row["pick"] = [a.stage, a.ok, a.note]
        if args.pick_only:
            pass
        elif a.ok and args.flat:
            b = u.place_on_counter(n, xy=(-0.85 + 0.12 * (k % 4), 0.45))
            row["set_down"] = [b.stage, b.ok, b.note]
        elif a.ok:
            xy = (-0.85 + 0.12 * (k % 4), 0.25 + 0.15 * (k // 4 % 2))
            if "plate" in env._item_type[n]:
                xy = (-0.70, 0.32)
            b = u.place_on_counter(n, xy=xy, flat="plate" in t)
            row["set_down"] = [b.stage, b.ok, b.note]
            if b.ok and env._item_type[n] in CUTLERY:
                c = u.pick(n)  # pick it again, now lying flat
                row["repick_flat"] = [c.stage, c.ok, c.note]
                if c.ok:
                    u.place_on_counter(n, xy=(-0.85 + 0.12 * (k % 4), 0.25 + 0.15 * (k // 4 % 2)))
        row["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        rows.append(row)


if __name__ == "__main__":
    main()
