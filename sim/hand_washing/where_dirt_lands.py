"""How far up its fingers does the robot touch things in a chore?

    python sim/hand_washing/where_dirt_lands.py clean_litter_box 0 1 2
    python sim/hand_washing/where_dirt_lands.py serve_wet_food 0 1

Runs the whole chore (exact positions, no film) and notes, in the hand's own frame, every point where a hand touched something that isn't
part of the robot. Prints, per thing touched, the greatest distance from the fingertips: what has to be washed or covered.
Writes /tmp/dirt_<task>_<seed>.json. 5 to 10 min a run."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
TIP = 15.0  # mm: the fingertips are this far beyond the point between the fingers (TCP)


def watch(env, log: dict, every: int = 5):
    """Hook: for each (hand, thing touched) the contact points' farthest distance from the fingertips (mm), on fingers and on the palm."""
    m = env.model
    part = {}
    for b in range(m.nbody):
        n = m.body(b).name
        for s, h in (("r", "right"), ("l", "left")):
            if n in (f"link_{s}7r", f"link_{s}7l"):
                part[b] = (h, "fingers")
            elif n in (f"link_{s}6", f"link_{s}5", f"link_{s}4"):
                part[b] = (h, "palm or wrist")
    own = {b for b in range(m.nbody) if m.body(int(m.body_rootid[b])).name == "base_link"}
    site = {"right": m.site("r_tcp").id, "left": m.site("l_tcp").id}
    k = [0]

    def hook(m, d):
        k[0] += 1
        if k[0] % every:
            return
        for c in d.contact[: d.ncon]:
            if c.dist > 0:
                continue
            a, b = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for x, y in ((a, b), (b, a)):
                if x in part and y not in own:
                    h, where = part[x]
                    s = site[h]
                    z = float((c.pos - d.site_xpos[s]) @ d.site_xmat[s].reshape(3, 3)[:, 2]) * 1000
                    e = log.setdefault(f"{h} | {where} | {m.body(y).name}", {"from_tip_mm": 0.0, "samples": 0, "hist": {}})
                    up = TIP - z
                    e["from_tip_mm"] = round(max(e["from_tip_mm"], up), 1)
                    e["samples"] += 1
                    bin_ = str(int(up // 10 * 10))
                    e["hist"][bin_] = e["hist"].get(bin_, 0) + 1

    env.hooks.append(hook)


def run(task_name, seed, robot="tall_onepost"):
    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES
    from homebot.tasks import load_task

    os.environ["HOMEBOT_ROBOT"] = robot
    skills.load_candidates()
    task, t0 = load_task(task_name), time.time()
    spec = SCENES[task["scene"]]
    ctx, env, _ = spec.setup(seed, None)
    log, stopped = {}, None
    watch(env, log)
    for st in task["steps"]:
        again = st.get("on_fail")
        for _ in range(1 + (again.get("retry", 0) if isinstance(again, dict) else 0)):
            r = run_skill(ctx, st["skill"], dict(st["args"]))
            if r.ok:
                break
        if not r.ok and again != "continue":
            stopped = st["id"]
            break
    out = {"task": task_name, "seed": seed, "robot": robot, "sim_s": round(float(env.data.time)), "stopped_at": stopped, "touched": log}
    Path(f"/tmp/dirt_{task_name}_{seed}.json").write_text(json.dumps(out, indent=1))
    print(task_name, seed, "stopped at", stopped, f"{env.data.time:.0f} s of robot time, {time.time() - t0:.0f} s to run")
    for k, e in sorted(log.items()):
        print(f"  {k:60s} up to {e['from_tip_mm']:6.1f} mm from the tips", flush=True)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        run(sys.argv[1], int(s))
