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


def run(kind, seed, seconds, mood="bold", trace=None, late=None):
    os.environ["HOMEBOT_CAT_WATCH"] = kind
    from cat import Cat

    from homebot.animals import CatGuard, SkirtSwitches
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
    if late is not None:  # s: pictures take this long, though the robot's speeds are worked out for the usual delay
        watch.delay = late
    switches = SkirtSwitches(m, d)
    r.guard.pressed = switches if switches.fitted else None  # with HOMEBOT_COVER=1
    rows, shots, touched = [], [], []
    gname = lambda i: m.geom(i).name or m.body(int(body[i])).name  # noqa: E731
    base_dofs = [m.joint(j).dofadr[0] for j in ("base_x", "base_y")]
    body = m.geom_bodyid
    mine, its = np.isin(body, list(g.robot_bodies(m))), body == cat.bid
    far, place, known, wrong, ages, force, peak, worst, moving, pushed = [], [], 0, [], [], 0.0, 0.0, 0.0, 0, 0.0
    f6, k, last = np.zeros(6), 0, r.base_pose()

    def step(*_):
        nonlocal k, known, force, peak, last, worst, moving, pushed
        k += 1
        cat.step(m, d)
        now, push, wall = 0.0, np.zeros(3), np.zeros(3)  # on the cat, by the robot and by what stands fixed
        for i in range(d.ncon):
            a, b = d.contact.geom1[i], d.contact.geom2[i]
            if (mine[a] and its[b]) or (mine[b] and its[a]):
                mujoco.mj_contactForce(m, d, i, f6)
                now += abs(f6[0])
                push += d.contact.frame[i][:3] * (f6[0] if its[b] else -f6[0])
                touched.append((float(d.time), gname(a if mine[a] else b), gname(b if mine[a] else a), abs(float(f6[0])), d.contact.pos[i].round(3).tolist()))
            elif trace and its[a] != its[b] and m.body_weldid[body[b if its[a] else a]] == 0 and m.geom_type[b if its[a] else a] != mujoco.mjtGeom.mjGEOM_PLANE:
                mujoco.mj_contactForce(m, d, i, f6)
                wall += d.contact.frame[i][:3] * (f6[0] if its[b] else -f6[0])
        a = m.opt.timestep / 0.1
        force += a * (now - force)  # smoothed over 0.1 s
        speed = np.hypot(*d.ctrl[[m.actuator("base_x").id, m.actuator("base_y").id]])
        peak = max(peak, force)
        if speed > 0.02:
            moving += 1
            worst = max(worst, force)
        n = np.linalg.norm(push[:2])
        if n > 0:  # the robot's doing: it comes at the cat, and faster than the cat comes at it
            u = push[:2] / n
            mine_, its_ = float(u @ d.qvel[base_dofs]), float(-u @ d.qvel[cat.v[:2]])
            if speed > 0.02 and mine_ > 0.01 and mine_ > its_:  # and not a robot that stands still and is knocked
                pushed = max(pushed, force)
        if trace:
            base = m.body("base_link").id
            dofs = [m.joint(j).dofadr[0] for j in ("base_x", "base_y", "base_yaw")]
            if now:
                rows.append((d.time, now, force, *push, *wall, *d.qvel[dofs], speed, *d.qvel[cat.v[:3]], *d.qfrc_applied[cat.v[:3]], *cat.pos, *d.xpos[base][:2]))
            if k % 20 == 0:
                shots.append((d.time, force, d.qpos.copy()))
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
               robot_pushing_cat_n=round(pushed, 1), moving_robot_on_cat_n=round(worst, 1), robot_on_cat_n=round(peak, 1), log=r.guard.log | watch.log)
    if watch.fast:
        out["detector"] = [e.boxes.log for e in watch.fast]
    print(json.dumps(out), flush=True)
    if trace:  # every step with contact, and the whole scene 25 times a second
        import pickle

        mujoco.mj_saveModel(m, f"{trace}.mjb")
        Path(f"{trace}.pkl").write_bytes(pickle.dumps(dict(out=out, rows=np.array(rows), touched=touched, t=[s[0] for s in shots], f=[s[1] for s in shots], q=[s[2] for s in shots], cat=cat.log)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", nargs="+", default=["pi", "oakd", ""])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--mood", default="bold")
    ap.add_argument("--trace", help="file name without ending: also keep every contact and the whole motion there, for touches.py")
    ap.add_argument("--late", type=float, help="s from picture to answer, instead of the usual for that kind of watch")
    a = ap.parse_args()
    for kind in a.kind:
        for s in a.seeds:
            run(kind, s, a.seconds, a.mood, a.trace and f"{a.trace}_{kind or 'map'}_{s}", a.late)
