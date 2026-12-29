"""Run the scripted loading expert on some seeds and report how many items it loaded.

    MUJOCO_GL=egl python sim/dishwasher_loading/scripts/run_oracle.py --seeds 0 1 2 --gif
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dishwasher_loading.env import DishLoadingEnv, scene  # noqa: E402
from dishwasher_loading.oracle import LoadingOracle  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--fill", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/loading_oracle")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple",
                    help="simple boxes (default), or real: a traced RoboCasa model with solid wires and tines")
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    os.makedirs(args.out, exist_ok=True)
    env = DishLoadingEnv(fill=args.fill)
    for seed in args.seeds:
        t0 = time.time()
        env.reset(seed=seed)
        frames = []
        if args.gif:
            frames.append(env.render("overview", 360, 480))
        cb = (lambda e: frames.append(e.render("dishwasher_cam", 360, 480))) if args.gif else None
        summary = LoadingOracle(env, on_frame=cb, frame_every=250).run()
        summary["seed"] = seed
        summary["wall_time_s"] = round(time.time() - t0, 1)
        print(json.dumps(summary))
        with open(os.path.join(args.out, f"seed{seed}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        if frames:
            import imageio

            frames.append(env.render("overview", 360, 480))
            imageio.mimsave(os.path.join(args.out, f"seed{seed}.gif"), frames, duration=0.08, loop=0)


if __name__ == "__main__":
    main()
