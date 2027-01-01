"""Run the whole litter box chore, then film it. Much faster than homebot.run, which draws every
frame as it goes: only joint positions are kept during the run and the film is drawn afterwards.

    python sim/litter_box/film.py tall_onepost 0 --out /tmp/litter        # robot, layout
    HOMEBOT_EYES=1 python sim/litter_box/film.py tall_onepost 1           # finding everything by camera

Writes <robot>_<seed>.json (every step and final check), .npz (positions) and .mp4 (8x speed)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HZ, SPEED, EVERY = 5, 8, 2  # pictures kept per simulated second, playback speed, draw every n-th


def run(robot, seed, out):
    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES
    from homebot.tasks import load_task

    skills.load_candidates()
    os.environ["HOMEBOT_ROBOT"] = robot
    task = load_task("clean_litter_box")
    ctx, env, _ = SCENES["litter_box"].setup(seed, None, robot=robot)
    film = []

    def keep(m, d):
        if d.time >= len(film) / HZ:
            film.append(d.qpos.astype(np.float32).copy())

    env.hooks.append(keep)
    ctx.note = lambda msg, **k: print("  ", msg, k.get("result"), k.get("combed"), f"{env.data.time:.0f} s", flush=True) if msg == "scoop" else None
    t0, steps, why = time.time(), [], None
    for st in task["steps"]:
        again = st.get("on_fail")
        for _ in range(1 + (again.get("retry", 0) if isinstance(again, dict) else 0)):
            s0 = env.data.time
            res = run_skill(ctx, st["skill"], st["args"])
            steps.append({"step": st["id"], "ok": bool(res.ok), "failure": res.failure, "sim_s": round(env.data.time - s0, 1),
                          "failed_checks": [[c.name, c.value, c.detail] for c in res.checks if c.passed is False], "outputs": res.outputs})
            print(robot, seed, st["id"], "ok" if res.ok else f"FAILED {res.failure}", f"{env.data.time:.0f} s", flush=True)
            if res.ok:
                break
        if not res.ok and again != "continue":
            why = st["id"]
            break
    bed = env.props["bed"]
    checks = [{"name": c.name, "passed": None if c.passed is None else bool(c.passed), "value": c.value} for c in SCENES["litter_box"].final_checks_run(ctx, task["success"])]
    rep = {"robot": robot, "seed": seed, "sim_s": round(env.data.time, 1), "wall_s": round(time.time() - t0), "stopped_at": why, "final_checks": checks,
           "peak_plough_n": round(bed.peak_force, 1), "peak_load_kg": round(bed.peak_load, 3), "steps": steps, "eyes": hasattr(ctx.world, "log"), "looks": getattr(ctx.world, "log", [])}
    (out / f"{robot}_{seed}.json").write_text(json.dumps(rep, indent=1, default=str))
    np.savez_compressed(out / f"{robot}_{seed}.npz", qpos=np.array(film))
    print(robot, seed, "ALL PASS" if all(c["passed"] for c in checks) else [c for c in checks if not c["passed"]], flush=True)


def draw(robot, seed, out, size=(640, 480)):
    import imageio
    import mujoco

    from homebot.scenes import SCENES

    _, env, _ = SCENES["litter_box"].setup(seed, None, robot=robot)
    m, d = env.model, env.data
    ren = mujoco.Renderer(m, size[1], size[0])
    with imageio.get_writer(out / f"{robot}_{seed}.mp4", fps=HZ * SPEED / EVERY, quality=6, macro_block_size=8) as vid:
        for q in np.load(out / f"{robot}_{seed}.npz")["qpos"][::EVERY]:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            both = []
            for cam in ("overview", "box_cam"):
                ren.update_scene(d, cam)
                both.append(ren.render().copy())
            vid.append_data(np.hstack(both))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("robot")
    ap.add_argument("seed", type=int)
    ap.add_argument("--out", default="/tmp/litter")
    ap.add_argument("--no-film", action="store_true")
    ap.add_argument("--film-only", action="store_true")
    a = ap.parse_args()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    if not a.film_only:
        run(a.robot, a.seed, o)
    if not a.no_film:
        draw(a.robot, a.seed, o)
