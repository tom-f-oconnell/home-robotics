"""Run the scripted expert on one or more seeds and report how many items it put away.

    MUJOCO_GL=egl python scripts/run_oracle.py --seeds 0 1 2 --out outputs/oracle
    python scripts/run_oracle.py --seeds 0 --gif     # also save an animation
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading import scene  # noqa: E402
from dish_unloading.env import DishUnloadingEnv  # noqa: E402
from dish_unloading.oracle import Oracle  # noqa: E402
from dish_unloading.perception import (  # noqa: E402
    infer_storage_map_privileged,
    infer_storage_map_vision,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--fill", type=float, default=1.0)
    ap.add_argument("--perception", choices=["vision", "privileged"], default="vision")
    ap.add_argument("--out", default="outputs/oracle")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple",
                    help="simple boxes (default), or real: a traced RoboCasa model with solid wires and tines")
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    os.makedirs(args.out, exist_ok=True)
    env = DishUnloadingEnv(fill=args.fill)
    for seed in args.seeds:
        t0 = time.time()
        env.reset(seed=seed)
        infer = infer_storage_map_vision if args.perception == "vision" else infer_storage_map_privileged
        storage = infer(env)
        frames = []
        cb = (lambda e: frames.append(e.render("overview", 360, 480))) if args.gif else None
        summary = Oracle(env, storage, on_frame=cb, frame_every=250).run()
        summary["seed"] = seed
        summary["storage_map_accuracy"] = storage.accuracy(env.layout)
        summary["wall_time_s"] = round(time.time() - t0, 1)
        print(json.dumps(summary))
        with open(os.path.join(args.out, f"seed{seed}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        if frames:
            import imageio

            imageio.mimsave(os.path.join(args.out, f"seed{seed}.gif"), frames, duration=0.08, loop=0)


if __name__ == "__main__":
    main()
