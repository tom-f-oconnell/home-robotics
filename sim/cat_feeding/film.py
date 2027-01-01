"""Run the whole task, check it and film it at 10x speed: an overview next to a close view of
the place where the work is. Much faster than the recorder (python -m homebot.run
refill_cat_water_and_food --candidates) where there is no graphics card.

    python sim/cat_feeding/film.py tall_onepost 0 out_dir

Writes <robot>_seed<seed>.mp4, a few pictures and <robot>_seed<seed>.json (every check).
Without out_dir nothing is filmed: the checks are printed only."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
CLOSE = {"pour_water": "bowl_cam", "pour_food": "bowl_cam", "dispense": "food_cam", "get_cup": "food_cam", "cup_back": "food_cam"}


def main(robot, seed, out=None, every=0.4):
    os.environ["HOMEBOT_ROBOT"] = robot
    import imageio.v2 as imageio
    import mujoco
    import numpy as np

    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES
    from homebot.tasks import load_task

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from household.water import BLUE, CLEAR

    skills.load_candidates()
    spec = SCENES["cat_feeding"]
    ctx, env, _ = spec.setup(seed, None)
    m, d = env.model, env.data
    name, now = f"{robot}_seed{seed}", {"cam": "sink_cam", "next": 0.0}
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        ren = mujoco.Renderer(m, 480, 640)
        film = imageio.get_writer(out / f"{name}.mp4", fps=round(10 / every), quality=7, macro_block_size=8)

        def shoot(m, d, force=False):
            if d.time < now["next"] and not force:
                return None
            now["next"] = d.time + every
            views = []
            env.props["water"].paint(BLUE)
            for c in ("overview", now["cam"]):
                ren.update_scene(d, c)
                views.append(ren.render().copy())
            env.props["water"].paint(CLEAR)
            film.append_data(np.hstack(views))
            return views

        env.hooks.append(shoot)
    task, rows = load_task("refill_cat_water_and_food"), []
    for st in task["steps"]:
        now["cam"] = CLOSE.get(st["id"], "sink_cam")
        t, t0 = time.time(), d.time
        for _ in range(1 + (st["on_fail"].get("retry", 0) if isinstance(st.get("on_fail"), dict) else 0)):
            r = run_skill(ctx, st["skill"], dict(st["args"]))
            if r.ok:
                break
        rows.append({"step": st["id"], "ok": r.ok, "failure": r.failure, "sim_s": round(d.time - t0, 1), "checks": {c.name: [c.passed, c.value] for c in r.checks}})
        print(name, st["id"], r.ok, r.failure or "", round(d.time - t0, 1), "s simulated,", round(time.time() - t), "s to run", flush=True)
        if out:
            imageio.imwrite(out / f"{name}_{st['id']}.png", np.hstack(shoot(m, d, True)))
        if not r.ok and st.get("on_fail") != "continue":
            break
    if out:
        film.close()
    final = {c.name: c for c in spec.final_checks_run(ctx, task["success"])}
    for n, c in final.items():
        print(name, "FINAL", n, c.passed, "" if c.passed else str(c.value)[:500])
    print(name, "ALL PASSED" if all(c.passed for c in final.values()) else "NOT ALL PASSED", round(d.time), "s simulated")
    if out:
        (out / f"{name}.json").write_text(json.dumps({"robot": robot, "seed": seed, "sim_s": round(d.time, 1), "steps": rows,
                                                      "final": {n: [c.passed, c.value] for n, c in final.items()}}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
