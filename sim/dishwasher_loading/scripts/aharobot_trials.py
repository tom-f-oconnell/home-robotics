"""AhaRobot loading trials with real finger contact, one item type at a time.

    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/aharobot_trials.py --types fork mug
    python sim/dishwasher_loading/scripts/aharobot_trials.py --gif   # all types, with GIFs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dishwasher_loading.aharobot_loading import run_trial  # noqa: E402

TYPES = ["fork", "table_knife", "spoon", "teaspoon", "chef_knife", "dinner_plate", "side_plate",
         "bowl", "mug", "glass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", help="several layouts in one run (overrides --seed)")
    ap.add_argument("--bowl-mode", default=None,
                    help="how bowls are handled (run_trial's regrasp= for bowls), e.g. slide_two_hands: the bowl "
                         "starts upside down, is slid to the counter edge and carried to the rack with both hands; "
                         "held_two_hands: an upright bowl is turned over at the counter edge first, with the "
                         "left hand holding its foot while the right lets go; two_hands: the same with a "
                         "one-handed turn-over (unreliable); held_flip: only the held turn-over")
    ap.add_argument("--bowl-jitter", type=float, default=0.0,
                    help="move the bowl's start by up to this many metres in x and y (differs per seed)")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--wide-wrist", action="store_true", help="last wrist joint +-180 deg instead of +-90")
    ap.add_argument("--controller-wrist", action="store_true",
                    help="last wrist joint +-157.5 deg, as AhaRobot's own arm controller allows")
    ap.add_argument("--start-lying", action="store_true", help="stage cups on their side (tests re-picking alone)")
    ap.add_argument("--no-regrasp", action="store_true", help="don't lay cups down and re-pick them")
    ap.add_argument("--wire-rack", action="store_true", help="open wire rack bases instead of solid plates")
    ap.add_argument("--variant", "--robot", default="stock", help="a robot from robot/aharobot/variants.py: "
                    "stock, tall, tall_stock_gripper, tall_riser, pitch, pitch_riser, pitch_noyaw")
    ap.add_argument("--riser", type=float, default=None, help="post between lift carriage and arm (m)")
    ap.add_argument("--riser-arms", default=None, choices=["r", "l", "rl"], help="which arms have that post")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from dishwasher_loading import aharobot_loading

    aharobot_loading.VARIANT = args.variant
    aharobot_loading.RISER = args.riser
    aharobot_loading.RISER_ARMS = args.riser_arms
    if args.out is None:
        args.out = "outputs/aharobot_loading" + ("" if args.variant == "stock" else f"_{args.variant}")
    from dishwasher_loading.aharobot_loading import WRIST_CONTROLLER
    aharobot_loading.WIRE_RACK = args.wire_rack
    aharobot_loading.BOWL_JITTER = args.bowl_jitter
    wrist = True if args.wide_wrist else WRIST_CONTROLLER if args.controller_wrist else False
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for seed, t in [(sd, t) for sd in (args.seeds or [args.seed]) for t in args.types]:
        frames, renderer = [], [None]
        k = [0]

        def on_step(m, d):
            k[0] += 1
            if k[0] % 100:
                return
            import mujoco

            if renderer[0] is None:
                renderer[0] = mujoco.Renderer(m, 360, 480)
            renderer[0].update_scene(d, "overview")
            frames.append(renderer[0].render())

        t0 = time.time()
        try:
            regrasp = args.bowl_mode if t == "bowl" and args.bowl_mode else False if args.no_regrasp else None
            tr = run_trial(seed, t, on_step=on_step if args.gif else None, wide_wrist=wrist, regrasp=regrasp,
                           start_lying=args.start_lying)
            row = dict(type=t, success=bool(tr.success), grasped=bool(tr.grasped), stage=tr.stage, notes=tr.notes)
        except ValueError as e:
            row = dict(type=t, success=None, notes=[str(e)])
        row["seed"] = seed
        row["wire_rack"] = args.wire_rack
        row["wrist"] = "full" if args.wide_wrist else "controller" if args.controller_wrist else "urdf"
        row["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        rows.append(row)
        if frames:
            import imageio

            name = f"{t}_{seed}.gif" if args.seeds else f"{t}.gif"
            imageio.mimsave(os.path.join(args.out, name), frames, duration=0.05, loop=0)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(rows, f, indent=1)
    done = [r for r in rows if r["success"] is not None]
    print(f"loaded {sum(r['success'] for r in done)} of {len(done)}")


if __name__ == "__main__":
    main()
