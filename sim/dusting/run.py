"""Dust a room.

    python sim/dusting/run.py SEED OUT_DIR [--tops dresser tv_stand ...] [--leave]

Writes dust_seedN.json (every check) and dust_seedN.npz (the motion; film.py makes a video or a picture of it)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HOMEBOT_ROBOT", "tall_onepost")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(a):
    import mujoco
    import numpy as np

    from homebot import skills
    from homebot.core import plain, run_skill
    from homebot.home_objects import Home
    from homebot.scenes import SCENES

    import failures  # on the path once the robot is loaded

    skills.load_candidates()
    spec = SCENES["dust_room"]
    ctx, env, _ = spec.setup(a.seed, None)
    m, d, dust = env.model, env.data, ctx.memory["dust"]
    ctx.note = lambda msg, **k: print(f"  {d.time:7.1f}", msg, str(k)[:400], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    frames, nxt = [], [0.0]  # pictures are made later (film.py): drawing them here would take most of the time

    def keep(_m, _d):
        if d.time >= nxt[0]:
            nxt[0] = d.time + a.every
            frames.append((d.time, d.qpos.astype(np.float32).copy(), np.packbits(np.concatenate([c.done for c in dust.covers.values()]))))

    env.hooks.append(keep)
    used, bumps, f6 = set(env.props["used"]), {}, np.zeros(6)
    body = [m.body(b).name for b in m.geom_bodyid]

    def bumped(_m, _d):  # what touched the things, and how hard
        for i in range(d.ncon):
            c = d.contact[i]
            x, y = body[c.geom1], body[c.geom2]
            k, by = (x, y) if x in used else (y, x)
            if k in used and by not in used and (by.startswith(("link", "duster", "base", "gripper")) or "_" in by and by not in tops):
                if by in pieces:
                    continue
                mujoco.mj_contactForce(m, d, i, f6)
                b = bumps.setdefault((k, by), [round(d.time, 2), 0.0])
                if b[1] == 0.0:
                    print(f"  {d.time:7.1f} touch", k, by, m.geom(c.geom1).name or c.geom1, m.geom(c.geom2).name or c.geom2, "at", np.round(c.pos, 3).tolist(), flush=True)
                b[1] = max(b[1], round(float(np.linalg.norm(f6[:3])), 2), 0.01)

    tops, pieces = set(env.props["tops"]), {f.name for f in env.props["room"].furniture}
    env.hooks.append(bumped)
    ctx.memory["home"] = Home.open(a.out / f"home_{a.seed}")
    if ctx.world is not ctx.truth:  # by camera: how far off each look leaves it, for the log only
        find = ctx.world.look

        def look(items, **k):
            n = len(ctx.world.log)
            out = find(items, **k)
            for q in ctx.world.log[n:]:
                print(f"  {d.time:7.1f} look", q["item"], "found" if q["found"] else "NOT FOUND", "off before", q["before_mm"], "after", q["after_mm"], flush=True)
            return out

        ctx.world.look = look
    steps = [("pick_tool", dict(item="duster", hand="left", point="handle", lift=0.24, from_above=True)),
             ("dust_tops" if a.leave else "dust_and_tidy", dict(tops=a.tops, hand="left")),
             ("put_back_tool", dict(item="duster", hand="left", rise=0.24))]
    rows = []
    for name, args in steps:
        t, t0 = time.time(), d.time
        failures.step(name)
        r = run_skill(ctx, name, args)
        rows.append({"skill": name, "ok": r.ok, "failure": r.failure, "sim_s": round(d.time - t0, 1), "outputs": plain({k: v for k, v in r.outputs.items()}),
                     "checks": {c.name: [c.passed, plain(c.value)] for c in r.checks}})
        print(name, r.ok, r.failure, round(d.time - t0, 1), "s simulated,", round(time.time() - t), "s to run", r.outputs.get("traceback", ""), flush=True)
        if not r.ok and name == "pick_tool":
            failures.note(r.failure, name, ["duster"])
            break
    final = {n: f(ctx) for n, f in spec.final_checks.items()} if hasattr(spec, "final_checks") else {n: f(ctx) for n, f in spec.checks.items()}
    for n, c in final.items():
        print(" ", n, c.passed, str(plain(c.value))[:600])
    bad = [n for n, c in final.items() if not c.passed]
    if bad and rows[0]["ok"]:
        why = next((r["failure"] for r in rows if not r["ok"]), None)
        failures.note(bad[0], "at the end", [], failed=bad, why=why)
    f = np.array(dust.forces or [0])
    press = {"median_n": round(float(np.median(f)), 2), "p95_n": round(float(np.percentile(f, 95)), 2), "peak_n": round(float(f.max()), 2)}
    print("  touched (first time s, most N):", {f"{k} by {b}": v for (k, b), v in bumps.items()})
    print("  press", press, "time", round(d.time, 1))
    (a.out / f"dust_seed{a.seed}.json").write_text(json.dumps({"seed": a.seed, "robot_s": round(d.time, 1), "press": press, "steps": rows, "touched": {f"{k} by {b}": v for (k, b), v in bumps.items()},
                                                              "checks": {n: [c.passed, plain(c.value)] for n, c in final.items()}}, indent=1))
    np.savez_compressed(a.out / f"dust_seed{a.seed}.npz", seed=a.seed, t=[f[0] for f in frames], qpos=np.array([f[1] for f in frames]), done=np.array([f[2] for f in frames]))
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tops", nargs="*", default=["dresser", "tv_stand", "coffee_table", "bookcase_2", "bookcase_3", "bookcase_4", "bookcase_5", "bookcase_6"])
    ap.add_argument("--leave", action="store_true", help="move nothing: dust round everything")
    ap.add_argument("--every", type=float, default=0.25)
    sys.exit(main(ap.parse_args()))
