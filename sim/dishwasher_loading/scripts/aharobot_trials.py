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
                    "stock, tall, tall_stock_gripper, tall_riser, tall_onepost, pitch, pitch_riser, pitch_onepost, pitch_noyaw")
    ap.add_argument("--riser", type=float, default=None, help="post between lift carriage and arm (m)")
    ap.add_argument("--riser-arms", default=None, choices=["r", "l", "rl"], help="which arms have that post")
    ap.add_argument("--planner", action=argparse.BooleanOptionalAction, default=True, help="plan big arm moves around obstacles "
                    "(robot/aharobot/planning.py; needs pip install ompl)")
    ap.add_argument("--item-jitter", type=float, default=0.0,
                    help="move the item's start by up to this many metres, and turn cutlery up to 25 degrees")
    ap.add_argument("--turn-mugs", action="store_true", help="with --item-jitter: mugs' handles may point anywhere "
                    "(from the camera, only --cup-mode roll_over uses where the handle is)")
    ap.add_argument("--vision", action="store_true", help="find items with the head camera (robot/vision) instead of "
                    "reading their positions from the simulator; bowls only with --bowl-mode roll_over")
    ap.add_argument("--mounting-error", type=float, default=1.0, help="with --vision: scale of the error in the "
                    "camera's believed place (1 = 3 mm and 0.3 degrees per axis, 1 sigma)")
    ap.add_argument("--perfect-camera", action="store_true", help="with --vision: no depth faults or position errors")
    ap.add_argument("--hand", help="other fingers (variants.GRIPPERS), e.g. wide_flat_pads, which --bowl-mode roll_over needs")
    ap.add_argument("--cup-mode", default="tip_over", choices=("tip_over", "roll_over"),
                    help="push cups over and re-pick them, or grip them across and roll the wrist (use --controller-wrist)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple",
                    help="simple boxes (default), or real: a traced RoboCasa model with solid wires and tines")
    ap.add_argument("--noslip", type=int, default=None, help="friction passes that stop held items creeping "
                    "(default: aharobot_loading.NOSLIP; 0 = off)")
    args = ap.parse_args()
    if args.vision and "bowl" in args.types and args.bowl_mode != "roll_over":
        ap.error("with --vision, bowls need --bowl-mode roll_over --hand wide_flat_pads --controller-wrist")
    from dishwasher_loading import aharobot_loading

    aharobot_loading.VARIANT, aharobot_loading.GRIPPER = args.variant, args.hand
    if args.noslip is not None:
        aharobot_loading.NOSLIP = args.noslip
    aharobot_loading.scene.use_dishwasher(args.dishwasher)
    aharobot_loading.RISER = args.riser
    aharobot_loading.RISER_ARMS = args.riser_arms
    aharobot_loading.PLANNER = args.planner
    if args.out is None:
        args.out = "outputs/aharobot_loading" + ("" if args.variant == "stock" else f"_{args.variant}")
        args.out += "" if args.dishwasher == "simple" else f"_{args.dishwasher}_dishwasher"
    from dishwasher_loading.aharobot_loading import WRIST_CONTROLLER
    from planning import Bumps  # noqa: E402  (aharobot_loading puts robot/aharobot on the path)
    from self_check import judge
    aharobot_loading.WIRE_RACK = args.wire_rack
    aharobot_loading.BOWL_JITTER = args.bowl_jitter
    aharobot_loading.ITEM_JITTER = args.item_jitter
    aharobot_loading.TURN_MUGS = args.turn_mugs
    wrist = True if args.wide_wrist else WRIST_CONTROLLER if args.controller_wrist else False
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for seed, t in [(sd, t) for sd in (args.seeds or [args.seed]) for t in args.types]:
        frames, renderer = [], [None]
        k = [0]
        bumps = [None]

        def on_step(m, d):
            if bumps[0] is None:
                item = [m.body(b).name for b in range(m.nbody) if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == 0]
                bumps[0] = Bumps(m, aharobot_loading.SIDE, ignore=item, fingers=False)
            bumps[0](m, d)
            k[0] += 1
            if k[0] % 100 or not args.gif:
                return
            import mujoco

            if renderer[0] is None:
                renderer[0] = mujoco.Renderer(m, 360, 480)
            renderer[0].update_scene(d, "overview")
            frames.append(renderer[0].render())

        t0 = time.time()
        eyes = None
        if args.vision:
            from dishwasher_loading.seeing import Eyes, Mounting

            eyes = aharobot_loading.EYES = Eyes(seed=seed, perfect=args.perfect_camera, mounting=Mounting(
                0.003 * args.mounting_error, 0.3 * 3.14159 / 180 * args.mounting_error))
        try:
            regrasp = args.bowl_mode if t == "bowl" and args.bowl_mode else False if args.no_regrasp else None
            if t in ("mug", "glass") and args.cup_mode == "roll_over":
                regrasp = "roll_over"
            tr = run_trial(seed, t, on_step=on_step, wide_wrist=wrist, regrasp=regrasp,
                           start_lying=args.start_lying)
            row = dict(type=t, success=bool(tr.success), grasped=bool(tr.grasped), stage=tr.stage, notes=tr.notes)
            row["arm_bumps"] = bumps[0].pairs  # what the arm (not its fingers) pressed on, and the peak force in N
            row["sim_s"] = round(k[0] * 0.002, 1)
            if tr.planner:
                row["plans"] = [{x: p[x] for x in ("how", "why", "held", "seconds")} for p in tr.planner.log]
        except ValueError as e:
            row = dict(type=t, success=None, notes=[str(e)])
        except RuntimeError as e:  # seeing.NotSeen
            row = dict(type=t, success=False, grasped=False, stage="look", notes=[str(e)])
        if eyes is not None:
            row["looks"] = eyes.log
        row["seed"] = seed
        row["dishwasher"] = args.dishwasher
        row["wire_rack"] = args.wire_rack
        row["wrist"] = "full" if args.wide_wrist else "controller" if args.controller_wrist else "urdf"
        row["wall_s"] = round(time.time() - t0, 1)
        if row["success"] is not None:
            judge(row, "success", parts=[t])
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
