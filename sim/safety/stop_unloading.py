"""The same as stop_loading.py for putting dishes away: rack, counter, shelf (sim/design_study/unload_onepost.py).

    python sim/safety/stop_unloading.py --types glass dinner_plate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "sim" / "design_study"), str(ROOT / "sim" / "safety")]

import numpy as np  # noqa: E402
import unload_onepost as uo  # noqa: E402
from stop_loading import EVENTS, Story  # noqa: E402

scene = uo.scene
MOMENTS = ("lifted", "driving", "to_shelf", "at_shelf")


def moment_unloading(env, moment):
    def reached(S, t):
        if not S.holding() or S.picked is None:
            return False
        p, p0, left = uo.g.tcp_pose(env.model, env.data, S.held[3])[0], S.picked[0], S.held[3] == "l"
        if moment == "lifted":  # half out of the rack
            return not left and p[2] > p0[2] + 0.12
        if moment == "driving":
            return not left and np.hypot(*(p - p0)[:2]) > 0.25
        if moment == "to_shelf":
            return left and np.hypot(*(p - p0)[:2]) > 0.25
        return left and p[2] > scene.make_zones()["shelf_0_0"].lo[2] - 0.05 and p[1] > -0.25

    return reached


def trial(robot, t, seed, moment, event):
    story, envs = [None], [None]

    def safety(ctrl, env):
        envs[0] = env
        story[0] = Story(ctrl, moment_unloading(env, moment) if event != "none" else lambda S, t: False, event, (-0.2, -0.9))
        return story[0].safety

    t0 = time.time()
    r = uo.run(robot, seed, t, safety=safety)
    S, m, d = story[0].safety, envs[0].model, envs[0].data
    for _ in range(500):  # let it settle; ctrl.run would wait for whoever is still there
        S._advance(0.0)
    p = d.xpos[m.body(r["item"]).id]
    zone = scene.make_zones()["shelf_0_0"]
    where = ("hand" if S.holding() else "shelf" if p[2] > zone.lo[2] - 0.02 and zone.lo[1] - 0.02 < p[1] else
             "counter" if p[1] > -0.05 and abs(p[2] - scene.COUNTER_Z) < 0.15 and not scene.DW_X[0] < p[0] < scene.DW_X[1] else "elsewhere")
    begun = story[0].t0
    return dict(type=t, seed=seed, moment=moment, event=event, happened=begun is not None, ended_in=where, stage=r["stage"],
                safe=where in ("shelf", "counter") or event == "last_resort" and where == "hand",
                s_after=None if begun is None else round(d.time - begun), still_s=round(S.wait_s),
                alarm=any(level == "alarm" for _, level in S.alerts), nearest_moving={k: [near, round(t - begun, 1)] for k, (near, t) in S.nearest.items()}, wh=round(S.wh),
                notes=r["notes"][-5:], wall_s=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--types", nargs="+", default=["glass", "mug", "bowl", "dinner_plate", "side_plate"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--moments", nargs="+", default=MOMENTS, choices=MOMENTS)
    ap.add_argument("--events", nargs="+", default=EVENTS, choices=(*EVENTS, "last_resort", "none"))
    args = ap.parse_args()
    scene.set_cupboard_height(1.55, 0.28)
    rows = []
    for t in args.types:
        for seed in args.seeds:
            for moment in args.moments:
                for event in args.events:
                    rows.append(trial(args.robot, t, seed, moment, event))
                    print(json.dumps(rows[-1]), flush=True)
    real = [r for r in rows if r["happened"] or r["event"] == "none"]
    print(f"ended safely {sum(r['safe'] for r in real)} of {len(real)}")


if __name__ == "__main__":
    main()
