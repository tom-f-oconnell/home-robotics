"""How well the robot keeps track of a cat with each computer and camera it may have, and how much the cat slows it down.

    MUJOCO_GL=egl python sim/cat_play/watch_kinds.py --kind pi oakd "" --seeds 0 1 2 --seconds 60

The robot drives round a room with a table and boxes, from place to place, and stops to move an arm, while the made-up cat walks about and comes up to it.
The kinds are those of HOMEBOT_CAT_WATCH (homebot/cat_eyes.py). With "oakd" the detector's hits and misses are made up too: as often as a real
one misses a real cat of that size in photos. One line of JSON for each run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "household"), str(REPO / "robot")]
warnings.filterwarnings("ignore")

BOX = '<body name="{0}" pos="{1} {2} {5}"><geom type="box" size="{3} {4} {5}" rgba="{6} 1"/></body>'
ROOM = ('<light pos="0 0 3" diffuse="0.7 0.7 0.7"/><light pos="2 1 3" diffuse="0.5 0.5 0.5"/><geom name="floor" type="plane" size="5 5 0.1" rgba="0.6 0.5 0.4 1"/>'
        + "".join(BOX.format(*b) for b in (
            ("wall_n", 0, 2.6, 3.0, 0.05, 1.0, "0.8 0.8 0.8"), ("wall_s", 0, -2.6, 3.0, 0.05, 1.0, "0.8 0.8 0.8"), ("wall_e", 3.0, 0, 0.05, 2.6, 1.0, "0.75 0.8 0.8"),
            ("wall_w", -3.0, 0, 0.05, 2.6, 1.0, "0.8 0.8 0.75"), ("sofa", 2.5, 1.2, 0.4, 0.9, 0.35, "0.3 0.35 0.5"), ("chest", -2.6, -1.0, 0.25, 0.5, 0.4, "0.5 0.3 0.2"))))
STOPS = [(1.2, 0.0, 0.0), (1.0, -1.3, -1.57), (-0.8, -1.2, 3.14), (-1.0, 0.9, 1.57), (0.6, 1.0, 0.0)]


def run(kind, seed, seconds, mood="bold"):
    os.environ["HOMEBOT_CAT_WATCH"] = kind
    from cat import Cat

    from homebot.animals import CatGuard
    from homebot.cat_eyes import cat_sight
    from homebot.robot import g
    from homebot.simple_env import OPTION, SimpleEnv, make_context

    rng = np.random.default_rng(seed)
    start = (2.0 * rng.uniform(-0.5, 0.5), 1.8 * rng.choice([-1, 1]))
    os.environ["HOMEBOT_REAR_CAM"] = "1"
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{ROOM}{Cat.mjcf(start)}</worldbody></mujoco>", robot="tall_onepost", eyes=True, seed=seed, start=(0.0, 0.0, 0.0))
    os.environ.pop("HOMEBOT_REAR_CAM")
    m, d, r = env.model, env.data, env.robot
    cat = Cat(m, d, seed=seed, mood=mood, roam=lambda x, y: abs(x) < 2.4 and abs(y) < 2.2 and not (x > 1.8 and 0 < y) and not (x < -2.0 and y < -0.2))
    ctx = make_context(env)
    ctx.world.believe_joint("cat_z", -5.0)
    watch = cat_sight(ctx.world, r, ("cat",), seed=seed)
    r.guard = CatGuard(watch, r)
    body = m.geom_bodyid
    mine, its = np.isin(body, list(g.robot_bodies(m))), body == cat.bid
    far, place, known, wrong, ages, force, peak, worst, moving = [], [], 0, [], [], 0.0, 0.0, 0.0, 0
    f6, k, last = np.zeros(6), 0, r.base_pose()

    def step(*_):
        nonlocal k, known, force, peak, last, worst, moving
        k += 1
        cat.step(m, d)
        now = 0.0
        for i in range(d.ncon):
            a, b = d.contact.geom1[i], d.contact.geom2[i]
            if (mine[a] and its[b]) or (mine[b] and its[a]):
                mujoco.mj_contactForce(m, d, i, f6)
                now += abs(f6[0])
        a = m.opt.timestep / 0.1
        force += a * (now - force)  # smoothed over 0.1 s
        speed = np.hypot(*d.ctrl[[m.actuator("base_x").id, m.actuator("base_y").id]])
        peak = max(peak, force)
        if speed > 0.02:
            moving += 1
            worst = max(worst, force)
        if k % 50 == 0 and d.time > 3:
            age = watch.age
            far.append(float(r.base_gap(cat.pos[:2])))
            ages.append(min(age, 99.0))
            place.append(watch.xy is not None and float(np.linalg.norm(watch.xy - cat.pos[:2])) < 0.5)
            if age < r.guard.stale:
                known += 1
                wrong.append(float(np.linalg.norm(watch.xy - cat.pos[:2])))

    env.hooks.append(step)
    env.hooks.append(lambda m, d: env.belief.bd.qfrc_applied.__setitem__(cat.v, d.qfrc_applied[cat.v]))  # as in cat_play.py
    done = n = 0
    while d.time < seconds:
        done += bool(r.drive_to(*STOPS[n % len(STOPS)]))
        n += 1
        r.wait(1.0)
    near = np.array(far) < 1.0
    ages = np.array(ages)
    lost = ages > r.guard.stale
    runs = np.diff(np.flatnonzero(np.diff(np.r_[False, lost, False].astype(int))))[::2] * 50 * m.opt.timestep
    out = dict(kind=kind or "map", seed=seed, sim_s=round(float(d.time)), stops_reached=done, stops_tried=n, right_place=round(float(np.mean(place)), 2), seen_lately=round(known / max(len(far), 1), 2),
               right_place_within_1m=round(float(np.array(place)[near].mean()), 2) if near.any() else None, error_m_median=round(float(np.median(wrong)), 2) if wrong else None,
               error_m_p95=round(float(np.percentile(wrong, 95)), 2) if wrong else None, longest_lost_s=round(float(runs.max()), 1) if len(runs) else 0.0,
               moving_robot_on_cat_n=round(worst, 1), robot_on_cat_n=round(peak, 1), log=r.guard.log | watch.log)
    if watch.fast:
        out["detector"] = [e.boxes.log for e in watch.fast]
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", nargs="+", default=["pi", "oakd", ""])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--mood", default="bold")
    a = ap.parse_args()
    for kind in a.kind:
        for s in a.seeds:
            run(kind, s, a.seconds, a.mood)
