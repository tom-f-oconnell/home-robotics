"""Run the whole mopping task and film it, with the floor's state drawn on top. Much faster
than the recorder (python -m homebot.run mop_room) where there is no graphics card.

    python sim/mopping/film.py tall_onepost 0 out_dir [max_spots] [task]

task: mop_room (default), or mop_room_chairs, which first moves a chair out of the way and puts it back after.

Writes <robot>_<seed>.mp4 (60x speed) and <robot>_<seed>.json (every check)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(robot, seed, out, max_spots=80, job="mop_room", every=2.0):
    os.environ["HOMEBOT_ROBOT"] = robot
    import imageio
    import mujoco
    import numpy as np

    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES
    from homebot.tasks import load_task

    skills.load_candidates()
    spec = SCENES[job]
    ctx, env, _ = spec.setup(seed, None)
    m, d, fl = env.model, env.data, env.props["floor"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{robot}_seed{seed}" + ("" if job == "mop_room" else "_" + job.removeprefix("mop_room_"))
    ren = mujoco.Renderer(m, 480, 560, max_geom=20000)
    film = imageio.get_writer(out / f"{name}.mp4", fps=30, quality=6, macro_block_size=8)
    nxt = [0.0]
    eye = np.eye(3).ravel()

    def paint():
        for i in np.flatnonzero(fl.wet):
            if ren.scene.ngeom >= ren.scene.maxgeom:
                break
            col = (0.15, 0.45, 0.95, 0.55) if fl.mopped[i] else (0.3, 0.9, 0.95, 0.5)
            mujoco.mjv_initGeom(ren.scene.geoms[ren.scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([fl.size / 2, fl.size / 2, 0.001]),
                                np.array([*fl.cells[i], 0.002]), eye, np.array(col, np.float32))
            ren.scene.ngeom += 1

    def shoot(m, d):
        if d.time < nxt[0]:
            return
        nxt[0] = d.time + every
        views = []
        b = env.robot.base_pose()
        cam = mujoco.MjvCamera()
        cam.lookat = [b[0] + 0.45 * np.cos(b[2]), b[1] + 0.45 * np.sin(b[2]), 0.55]
        cam.distance, cam.elevation, cam.azimuth = 3.3, -38, 90
        for c in ("top", cam):
            ren.update_scene(d, c)
            paint()
            views.append(ren.render().copy())
        film.append_data(np.hstack(views))

    env.hooks.append(shoot)
    ctx.note = lambda msg, **k: print(f"  {d.time:7.1f}", msg, str(k)[:300], flush=True)
    task, rows = load_task(job), []
    for st in task["steps"]:
        a = dict(st["args"])
        if st["id"] == "mop":
            a["max_spots"] = max_spots
        t, t0 = time.time(), d.time
        r = run_skill(ctx, st["skill"], a)
        rows.append({"step": st["id"], "ok": r.ok, "failure": r.failure, "sim_s": round(d.time - t0, 1),
                     "checks": {c.name: [c.passed, c.value] for c in r.checks}})
        print(st["id"], r.ok, r.failure, round(d.time - t0, 1), "s simulated,", round(time.time() - t), "s to run", flush=True)
        if "traceback" in r.outputs:
            print(r.outputs["traceback"])
        if not r.ok and st["id"] != "mop" and st.get("on_fail") != "continue":
            break
    film.close()
    final = {n: spec.final_checks[n](ctx) for n in task["success"]}
    for n, c in final.items():
        print("FINAL", n, c.passed, str(c.value)[:700])
    (out / f"{name}.json").write_text(json.dumps({"robot": robot, "seed": seed, "sim_s": round(d.time, 1), "steps": rows,
                                                  "final": {n: [c.passed, c.value] for n, c in final.items()}}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], *(int(v) for v in sys.argv[4:5]), *sys.argv[5:6])
