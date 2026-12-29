"""Another task, then this one, in the same simulation: load an item, then start the dishwasher.

    MUJOCO_GL=egl python sim/dishwasher_cycle/load_then_start.py --robot tall_onepost --type dinner_plate
"""

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import cycle  # noqa: E402  (first: it puts the shared folders on the path)
from motions import Controller, scene  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dishwasher_loading"))
from dishwasher_loading import aharobot_loading as loading  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--type", default="dinner_plate")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple")
    args = ap.parse_args()
    scene.use_dishwasher(args.dishwasher)
    scene.WORKING = True  # before the scene is built
    loading.VARIANT, loading.PLANNER, state = args.robot, True, {}

    def on_step(m, d):
        if not state:
            state.update(m=m, d=d)
            cycle.let_sleep(m)

    trial = loading.run_trial(args.seed, args.type, on_step=on_step)
    print("loaded" if trial.success else f"not loaded: {trial.notes}", flush=True)
    c = cycle.for_robot(Controller(state["m"], state["d"]), args.robot)
    ok = c.start()
    print("started" if ok else "not started", c.machine.log)
    return trial.success and ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
