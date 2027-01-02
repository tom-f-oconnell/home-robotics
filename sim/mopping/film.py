"""Run the whole mopping task, save how everything moved, and film that afterwards, with the floor's state drawn on top.

    python sim/mopping/film.py tall_onepost 0 out_dir [max_spots] [task]
    HOMEBOT_VIDEO=0 python tools/batch.py --seeds 10-12 --out outputs/mop -- python sim/mopping/film.py tall_onepost {seed} {out} 80 mop_room_rugs
    python sim/mopping/film.py draw out_dir/tall_onepost_seed0.npz         # only the film, from a saved run

task: mop_room (default), mop_room_chairs, which first moves a chair out of the way and puts it back after, or mop_room_rugs, with rugs to
stay off. HOMEBOT_EYES=1 in front: the robot goes by its camera.

Writes <robot>_<seed>.npz (the motion), .json (every check) and .mp4 (60x speed; not with HOMEBOT_VIDEO=0). Ends with 0 if
every check passed, and notes the first failure for tools/batch.py if not."""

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
    import numpy as np

    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES
    from homebot.tasks import load_task, note_step

    skills.load_candidates()
    spec = SCENES[job]
    ctx, env, _ = spec.setup(seed, None)
    d, fl = env.data, env.props["floor"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{robot}_seed{seed}" + ("" if job == "mop_room" else "_" + job.removeprefix("mop_room_"))
    nxt, shots = [0.0], []

    def shoot(m, d):
        if d.time >= nxt[0]:
            nxt[0] = d.time + every
            shots.append((d.time, d.qpos.astype(np.float32), np.packbits(fl.wet), np.packbits(fl.mopped)))

    env.hooks.append(shoot)
    ctx.note = lambda msg, **k: print(f"  {d.time:7.1f}", msg, str(k)[:300], flush=True)
    task, rows = load_task(job), []
    for st in task["steps"]:
        a = dict(st["args"])
        if st["id"] == "mop":
            a["max_spots"] = max_spots
        note_step(st["id"])
        t, t0 = time.time(), d.time
        r = run_skill(ctx, st["skill"], a)
        rows.append({"step": st["id"], "ok": r.ok, "failure": r.failure, "sim_s": round(d.time - t0, 1),
                     "checks": {c.name: [c.passed, c.value] for c in r.checks}})
        print(st["id"], r.ok, r.failure, round(d.time - t0, 1), "s simulated,", round(time.time() - t), "s to run", flush=True)
        if "traceback" in r.outputs:
            print(r.outputs["traceback"])
        if not r.ok and st["id"] != "mop" and st.get("on_fail") != "continue":
            break
    t, q, wet, mopped = map(np.array, zip(*shots))
    np.savez_compressed(out / f"{name}.npz", t=t, q=q, wet=wet, mopped=mopped, robot=robot, seed=seed, job=job, eyes=os.environ.get("HOMEBOT_EYES", "0"))
    final = dict(zip(task["success"], spec.final_checks_run(ctx, task["success"])))  # on the truth, not on what the robot believes
    for n, c in final.items():
        print("FINAL", n, c.passed, str(c.value)[:700])
    import failures

    bad = [n for n, c in final.items() if not c.passed]
    if (c := final.get("no_self_contact")) and not c.passed:
        first = c.value[0]
        failures.note("no_self_contact", None, first["links"], at_s=first["first_s"], peak_n=first.get("peak_n"))
    elif bad:  # the step that went wrong says more than the checks at the end
        step = next((r for r in rows if not r["ok"]), None)
        failures.note(bad[0], step["step"] if step else "at the end", [], failed=bad, why=step and step["failure"])
    def plain(x):  # keys of some notes are pairs of names
        return {k if isinstance(k, str) else " + ".join(map(str, k)) if isinstance(k, tuple) else str(k): plain(v) for k, v in x.items()} if isinstance(x, dict) else \
            [plain(v) for v in x] if isinstance(x, (list, tuple)) else x

    (out / f"{name}.json").write_text(json.dumps(plain({"robot": robot, "seed": seed, "sim_s": round(d.time, 1), "steps": rows,
                                                  "final": {n: [c.passed, c.value] for n, c in final.items()}}), indent=1, default=str))
    return not bad


def draw(saved):
    """The film of a saved run: from above and following the robot."""
    import imageio
    import mujoco
    import numpy as np

    z = np.load(saved)
    os.environ.update(HOMEBOT_ROBOT=str(z["robot"]), HOMEBOT_EYES=str(z["eyes"]))
    from homebot import skills
    from homebot.scenes import SCENES

    skills.load_candidates()
    _, env, _ = SCENES[str(z["job"])].setup(int(z["seed"]), None)  # the same room as in the run
    m, fl, d = env.model, env.props["floor"], mujoco.MjData(env.model)
    ren, eye, n = mujoco.Renderer(m, 480, 560, max_geom=20000), np.eye(3).ravel(), len(fl.cells)
    film = imageio.get_writer(Path(saved).with_suffix(".mp4"), fps=30, quality=6, macro_block_size=8)
    for q, wet, mopped in zip(z["q"], z["wet"], z["mopped"]):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        mopped = np.unpackbits(mopped)[:n]
        b = d.body("base_link").xpos
        cam = mujoco.MjvCamera()
        cam.lookat = [b[0], b[1], 0.55]
        cam.distance, cam.elevation, cam.azimuth = 3.3, -38, 90
        views = []
        for c in ("top", cam):
            ren.update_scene(d, c)
            for i in np.flatnonzero(np.unpackbits(wet)[:n]):
                if ren.scene.ngeom >= ren.scene.maxgeom:
                    break
                col = (0.15, 0.45, 0.95, 0.55) if mopped[i] else (0.3, 0.9, 0.95, 0.5)
                mujoco.mjv_initGeom(ren.scene.geoms[ren.scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([fl.size / 2, fl.size / 2, 0.001]),
                                    np.array([*fl.cells[i], 0.014]), eye, np.array(col, np.float32))
                ren.scene.ngeom += 1
            views.append(ren.render().copy())
        film.append_data(np.hstack(views))
    film.close()


if __name__ == "__main__":
    if sys.argv[1] == "draw":
        draw(sys.argv[2])
    else:
        good = main(sys.argv[1], int(sys.argv[2]), sys.argv[3], *(int(v) for v in sys.argv[4:5]), *sys.argv[5:6])
        if os.environ.get("HOMEBOT_VIDEO", "1") != "0":
            name = f"{sys.argv[1]}_seed{sys.argv[2]}" + "".join("_" + j.removeprefix("mop_room_") for j in sys.argv[5:6] if j != "mop_room")
            draw(Path(sys.argv[3]) / f"{name}.npz")
        sys.exit(0 if good else 1)
