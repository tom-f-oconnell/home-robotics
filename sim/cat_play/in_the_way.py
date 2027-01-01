"""A cat is suddenly sitting in front of the driving base: does the robot stop in time, by looking or by the switches behind its skirt?

    HOMEBOT_COVER=1 python sim/cat_play/in_the_way.py --kind oakd --late 0.25 --gaps 0.3 0.5 0.8

Only the robot moves, so every newton is its own doing. kind, late: as in watch_kinds.py. gaps: m from the base's edge to the cat's middle, broadside on.
"""
import argparse
import json
import os

import numpy as np
import watch_kinds as w  # noqa: F401  puts everything on the path


def run(kind, gaps, late, seed, watching=True):
    os.environ["HOMEBOT_CAT_WATCH"] = kind
    import mujoco
    from cat import Cat

    from homebot.animals import CatGuard, SkirtSwitches
    from homebot.cat_eyes import cat_sight
    from homebot.robot import g
    from homebot.simple_env import OPTION, SimpleEnv, make_context

    os.environ["HOMEBOT_REAR_CAM"] = "1"
    away = (-2.2, 1.9)
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{w.ROOM}{Cat.mjcf(away)}</worldbody></mujoco>", robot="tall_onepost", eyes=True, seed=seed, start=(0.0, 0.0, 0.0))
    os.environ.pop("HOMEBOT_REAR_CAM")
    m, d, r = env.model, env.data, env.robot
    cat = Cat(m, d, seed=seed, mood="still")
    ctx = make_context(env)
    ctx.world.believe_joint("cat_z", -5.0)
    watch = cat_sight(ctx.world, r, ("cat",), seed=seed)
    guard = r.guard = CatGuard(watch, r)
    if late is not None:
        watch.delay = late
    switches = SkirtSwitches(m, d)
    guard.pressed = switches if switches.fitted else None
    if not watching:  # the switches alone
        guard.base_speed = lambda v=None: 0.0 if guard.feels(v) else w_speed
    w_speed = 0.2
    dofs = [m.joint(j).dofadr[0] for j in ("base_x", "base_y")]
    body, mine = m.geom_bodyid, np.isin(m.geom_bodyid, list(g.robot_bodies(m)))
    f6, todo, tests, now = np.zeros(6), list(gaps), [], None
    force = since = 0.0
    free_at = 6.0

    def put(xy, yaw=0.0):
        d.qpos[cat.q[:2]] = np.asarray(xy) - cat.origin
        d.qpos[cat.q[2]], d.qpos[cat.q[3]] = 0.0, yaw
        d.qvel[cat.v] = 0.0

    def step(*_):
        nonlocal force, since, now, free_at
        cat.step(m, d)
        v = d.qvel[dofs]
        fast = float(np.hypot(*v))
        hit = 0.0
        for i in range(d.ncon):
            a, b = d.contact.geom1[i], d.contact.geom2[i]
            if (mine[a] and body[b] == cat.bid) or (mine[b] and body[a] == cat.bid):
                mujoco.mj_contactForce(m, d, i, f6)
                hit += abs(f6[0])
        force += m.opt.timestep / 0.1 * (hit - force)
        if now is None:
            since = since + m.opt.timestep if fast > 0.08 else 0.0
            if todo and since > 0.4 and d.time > free_at:
                u, gap = v / fast, todo[0]
                spot = np.array(r.base_pose()[:2])
                while r.base_gap(spot) < gap:
                    spot = spot + 0.01 * u
                if abs(spot[0]) < 2.2 and abs(spot[1]) < 2.1:  # not in a wall
                    todo.pop(0)
                    put(spot, np.arctan2(u[1], u[0]) + np.pi / 2)
                    now = dict(gap=gap, speed=round(fast, 2), t=float(d.time), u=u, at=np.array(r.base_pose()[:2]), push=0.0, touched=False)
            return
        t = d.time - now["t"]
        now["push"] = max(now["push"], force)
        now["touched"] = now["touched"] or bool(hit > 0)
        at = float((np.array(r.base_pose()[:2]) - now["at"]) @ now["u"])
        now["went_m"] = round(max(now.get("went_m", 0.0), at), 3)
        if float(v @ now["u"]) > 0.02:
            now["stopped_s"] = round(t, 2)  # the last moment it still came nearer
        if t > 8.0:  # the cat goes away again
            put(away)
            tests.append({k: round(float(x), 1) if k == "push" else x for k, x in now.items() if k not in ("t", "u", "at")})
            now, since, free_at = None, 0.0, d.time + 4.0

    env.hooks.append(step)
    n = 0
    while (todo or now) and d.time < 40 + 25 * len(gaps):
        r.drive_to(*w.STOPS[n % len(w.STOPS)])
        n += 1
        r.wait(0.5)
    print(json.dumps(dict(kind=(kind or "map") if watching else "switches alone", late=watch.delay, seed=seed, tests=tests)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="oakd")
    ap.add_argument("--late", type=float)
    ap.add_argument("--gaps", nargs="+", type=float, default=[0.3, 0.5, 0.8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-watch", action="store_true", help="the switches alone, at 0.2 m/s")
    a = ap.parse_args()
    run(a.kind, a.gaps, a.late, a.seed, not a.no_watch)
