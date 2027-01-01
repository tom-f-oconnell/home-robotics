"""Run the whole task without filming, one process per run, and print which step failed.
Each step is reported on stderr as it ends; one JSON line per run goes to stdout.

python sim/cat_wet_food/try_runs.py --robots tall_onepost pitch_onepost --seeds 0 1 --jobs 4
HOMEBOT_EYES=1 LOOKS_OUT=out python ...            # the robot goes by its cameras; out/ gets how far off every look was
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def one(seed, track=None):
    sys.path[:0] = [str(REPO)]
    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES

    class Quiet:
        def event(self, *a, **k):
            pass

    skills.load_candidates()
    task = json.loads((REPO / "homebot" / "tasks" / "serve_wet_food.json").read_text())
    scene = SCENES[task["scene"]]
    ctx, env, _ = scene.setup(seed, None)
    ctx.rec = Quiet()
    frames, names = [], []  # the motion, to be filmed afterwards: drawing while it runs takes ten times as long
    if track:
        def keep(m, d):
            if d.time >= 0.1 * len(frames):
                frames.append(d.qpos.copy().astype("f4"))
                names.append(now[0])

        now = [""]
        env.hooks.append(keep)
    t0, failed, tried = time.time(), [], {}
    for st in task["steps"]:
        if track:
            now[0] = st["id"]
        again = st["on_fail"].get("retry", 0) if isinstance(st["on_fail"], dict) else 0
        for k in range(again + 1):
            res = run_skill(ctx, st["skill"], st["args"])
            print(f"{os.environ['HOMEBOT_ROBOT']} {seed} {st['id']}: {'ok' if res.ok else res.failure}", file=sys.stderr, flush=True)
            if res.ok:
                break
            tried[st["id"]] = str(res.failure)[:160]
        if not res.ok:
            failed.append(st["id"])
            if st["on_fail"] == "abort" or again:
                break
    looks = getattr(ctx.world, "log", [])
    if hasattr(ctx.world, "look"):  # what counts is where things really are
        from dataclasses import replace

        ctx = replace(ctx, world=ctx.truth)
    found = {n: scene.final_checks[n](ctx) for n in task["success"]}
    checks = {n: bool(c.passed) for n, c in found.items()}
    if track:
        import numpy as np

        np.savez_compressed(track, qpos=np.array(frames), step=np.array(names), seed=seed, robot=os.environ["HOMEBOT_ROBOT"])
    if looks and os.environ.get("LOOKS_OUT"):
        Path(os.environ["LOOKS_OUT"]).mkdir(parents=True, exist_ok=True)
        (Path(os.environ["LOOKS_OUT"]) / f"{os.environ['HOMEBOT_ROBOT']}_{seed}.json").write_text(json.dumps(looks, default=float))
    print("RESULT " + json.dumps(dict(robot=os.environ["HOMEBOT_ROBOT"], seed=seed, can=os.environ.get("CAN_SIZE", "3oz"), ok=not failed and all(checks.values()),
                                      failed_steps=failed, why=tried, failed_checks={n: str(found[n].value)[:700] for n, v in checks.items() if not v},
                                      by_camera=bool(looks), looks=len(looks), not_found=sum(not x["found"] for x in looks), peak_pull_n=env.props["cans"]["cat_food"].peak_tab_n, sim_min=round(env.data.time / 60, 1), wall_min=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["tall_onepost", "pitch_onepost"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--track", help="folder to save each run's motion in, for film.py")
    ap.add_argument("--one", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one is not None:
        one(a.one, a.track and str(Path(a.track) / f"{os.environ['HOMEBOT_ROBOT']}_{a.one}.npz"))
        sys.exit()

    def go(job):
        robot, seed = job
        p = subprocess.run([sys.executable, __file__, "--one", str(seed), *(["--track", a.track] if a.track else [])], env={**os.environ, "HOMEBOT_ROBOT": robot, "PYTHONPATH": str(REPO)}, stdout=subprocess.PIPE, text=True)
        out = [line for line in p.stdout.splitlines() if line.startswith("RESULT ")]
        print(out[0][7:] if out else f"{robot} seed {seed} crashed (see above)", flush=True)

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(go, [(r, s) for s in a.seeds for r in a.robots]))
