"""Stop dishwasher loading at the worst moments and see whether the robot ends it safely.

Somebody turns up or the battery runs low just after the pick, on the way, above the rack, or while the dish goes in.
People and the cat are points that the robot is told about late and with an error; nothing bumps into them.

    python sim/safety/stop_loading.py --types chef_knife glass --seeds 2      # all moments and events, one line each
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
sys.path[:0] = [str(ROOT / "sim" / "dishwasher_loading"), str(ROOT / "sim")]

import numpy as np  # noqa: E402
from dishwasher_loading import aharobot_loading as al  # noqa: E402
from safe_stop import Seen, SafeStop  # noqa: E402

g, scene = al.g, al.scene
MOMENTS = ("lifted", "driving", "above", "going_in")
EVENTS = ("battery", "visitor", "cat_stays", "crowd")


class Story:
    """Waits until reached(safety, t), then lets `event` happen."""

    def __init__(self, ctrl, reached, event, cat_at=(0.45, -0.75)):
        self.ctrl, self.reached, self.event, self.cat_at = ctrl, reached, event, cat_at
        self.t0 = None
        self.safety = SafeStop(ctrl, self.beings, wh_left=800.0)

    def beings(self, t):
        if self.t0 is None:
            if not self.reached(self.safety, t):
                return []
            self.t0 = t
            hand = g.tcp_pose(self.ctrl.m, self.ctrl.d, self.safety.held[3])[0][:2]
            self.hand = hand.copy()
            if self.event == "battery":
                self.safety.wh = 60.0
            if self.event == "last_resort":  # somebody stays close by until the battery is nearly empty
                self.safety.wh = 11.2
        if self.event == "battery":
            return []
        s, h = t - self.t0, self.hand

        def walk(start, to, speed, stay):
            """In from `start`, stays, and leaves the same way."""
            a, b = np.array(start, float), np.array(to, float)
            n = np.hypot(*(b - a)) / speed
            k = np.clip(min(s / n, (n + stay + n - s) / n), 0, 1)
            return tuple(a + k * (b - a))

        if self.event == "last_resort":
            return [Seen("person", tuple(h + [0, -0.5]))]
        if self.event == "visitor":  # walks up to the hand and leaves after 10 s
            return [Seen("person", walk(h + [0, -3.0], h + [0, -0.5], 1.2, 10))]
        if self.event == "cat_stays":  # sits down by the open dishwasher for 90 s
            return [Seen("cat", walk((1.5, -3.0), self.cat_at, 2.0, 90))]
        return [Seen("person", walk(h + [-3, -0.5], h + [-0.7, -0.5], 1.2, 45)),  # both sides, and the cat
                Seen("person", walk(h + [3, -0.5], h + [0.7, -0.5], 1.2, 60)), Seen("cat", walk(h + [0, -3], h + [0.1, -0.8], 2.0, 50))]


def moment_loading(env, item, moment):
    since = [None]

    def reached(S, t):
        d, m = env.data, env.model
        if not S.holding() or S.picked is None:
            since[0] = None
            return False
        since[0] = t if since[0] is None else since[0]
        p = d.xpos[m.body(item).id]
        tgt = env.layout.rack_targets[item]
        o, R = env.frame_pose("lower_rack" if tgt.where == "dishwasher_lower" else "upper_rack")
        goal = o + R @ tgt.pos
        over = np.hypot(*(p - goal)[:2])
        if moment == "lifted":
            return t - since[0] > 1.0
        if moment == "driving":
            return np.hypot(*(p[:2] - S.picked[0][:2])) > 0.35
        if moment == "above":
            return over < 0.10 and p[2] > goal[2] + 0.08
        return over < 0.10 and p[2] < goal[2] + 0.07

    return reached


def trial(t, seed, moment, event):
    story = [None]
    envs = [None]

    def safety(ctrl, env, item):
        envs[0] = env
        story[0] = Story(ctrl, moment_loading(env, item, moment) if event != "none" else lambda S, t: False, event)
        return story[0].safety

    al.SAFETY = safety
    t0 = time.time()
    tr = al.run_trial(seed, t)
    S, env = story[0].safety, envs[0]
    m, d = env.model, env.data
    for _ in range(500):  # let it settle; ctrl.run would wait for whoever is still there
        S._advance(0.0)
    p = d.xpos[m.body(tr.item).id]
    where = ("rack" if al.result(env, tr.item).success else "hand" if S.holding() else
             "counter" if p[1] > -0.05 and p[2] > scene.COUNTER_Z - 0.02 and p[0] < scene.DW_X[0] else "elsewhere")
    begun = story[0].t0
    alarm = [a for a, level in S.alerts if level == "alarm"]
    return dict(type=t, seed=seed, moment=moment, event=event, happened=begun is not None, ended_in=where, stage=tr.stage,
                safe=where in ("rack", "counter") or event == "last_resort" and where == "hand", s_after=None if begun is None else round(d.time - begun), still_s=round(S.wait_s),
                alarm=bool(alarm), nearest_moving={k: [near, round(t - begun, 1)] for k, (near, t) in S.nearest.items()}, wh=round(S.wh), notes=tr.notes[-4:], wall_s=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--types", nargs="+", default=["chef_knife", "glass", "mug", "dinner_plate", "fork"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[2])
    ap.add_argument("--moments", nargs="+", default=MOMENTS, choices=MOMENTS)
    ap.add_argument("--events", nargs="+", default=EVENTS, choices=(*EVENTS, "last_resort", "none"))
    args = ap.parse_args()
    al.VARIANT, al.PLANNER, al.NOSLIP = args.robot, True, 10
    rows = []
    for t in args.types:
        for seed in args.seeds:
            for moment in args.moments:
                for event in args.events:
                    rows.append(trial(t, seed, moment, event))
                    print(json.dumps(rows[-1]), flush=True)
    real = [r for r in rows if r["happened"] or r["event"] == "none"]
    print(f"ended safely {sum(r['safe'] for r in real)} of {len(real)}")


if __name__ == "__main__":
    main()
