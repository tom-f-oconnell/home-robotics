"""How long the robot's own thinking takes during a chore, and where in the chore it falls.

    MUJOCO_GL=egl python sim/compute/trace.py OUT.json SCRIPT.py [its arguments]
    MUJOCO_GL=egl python sim/compute/trace.py OUT.json -m homebot.run play_with_cat --seeds 0

Runs any chore as it is. Between two steps of the simulator the robot thinks, so that time is measured, and what only the
simulator needs (physics, drawing the camera's pictures, adding the camera's faults) is taken out. Known heavy parts are timed by name.
Run it with OMP_NUM_THREADS=1 and `taskset -c 0` for the time on one core.
"""

from __future__ import annotations

import atexit
import json
import os
import resource
import runpy
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]
NAMED = {  # module ending: {function or Class.method: name}
    "detector": {"boxes": "detector", "masks_in_boxes": "outlines", "segments": "outlines"},
    "locate": {"Locator.locate": "fit dish", "Locator.locate_all": "fit dish", "Locator.measure_surface": "fit dish", "Locator.standing_out": "fit dish"},
    "planning": {"ArmPlanner.plan": "plan arm move", "ArmPlanner.timed": "plan arm move"},
    "grasping": {"plan_base": "where to stand", "solve_base": "where to stand"},
    "aharobot_utils": {"Controller._ik_search": "arm angles"},
    "aharobot_loading": {"stands_there": "will it stand", "place_there": "where to stand"},
    "seeing": {"Eyes._look": "find dishes", "Eyes.survey": "find dishes"},
    "floor": {"FloorFinder.look": "see floor"},
    "cat_eyes": {"FloorEyes.look": "see cat"},
    "camera": {"Camera._stereo": "stereo depth", "Camera._photo": "SIM"},
    "landmarks": {"Landmarks.line_up": "line up", "Eyes.look": "line up"},
    "slam": {"Slam.add": "map"},
}
least = 0.005  # s: shorter gaps are the control loop itself
now = time.perf_counter
stack, spent = [], defaultdict(float)
gaps, steps = [], defaultdict(int)
last = {}
main = [None]  # the simulation the chore runs in
loop = [0.0, 0]  # the control loop: seconds and steps


def timed(f, name):
    def g(*a, **k):
        t0, inner = now(), [0.0]
        stack.append(inner)
        try:
            return f(*a, **k)
        finally:
            dt = now() - t0
            stack.pop()
            spent[name] += dt - inner[0]
            if stack:
                stack[-1][0] += dt
    g.__dict__.update(getattr(f, "__dict__", {}))
    g.traced = True
    return g


def wire():
    return sys.modules.get("compute.wire") or NoModels


class NoModels:
    models = [0.0]


def patch():
    farm = getattr(sys.modules.get("compute"), "farm", None)
    if farm is not None:
        farm.clock = lambda: round(main[0].time, 3) if main[0] is not None else 0.0
    for mod in list(sys.modules.values()):
        for end, what in NAMED.items():
            if getattr(mod, "__name__", "").split(".")[-1] != end or not str(getattr(mod, "__file__", "")).startswith(str(ROOT)):
                continue
            for path, name in what.items():
                owner = mod
                *cls, fn = path.split(".")
                for c in cls:
                    owner = getattr(owner, c, None)
                f = owner and owner.__dict__.get(fn)
                if f and not getattr(f, "traced", False):
                    setattr(owner, fn, timed(f, name))


real_step = mujoco.mj_step


def step(m, d, *a, **k):
    steps[id(d)] += 1
    if main[0] is None or steps[id(d)] > steps[id(main[0])]:  # the data stepped most is the chore; others are trials
        if main[0] is not d:
            main[0] = d
            gaps.clear(), last.clear(), spent.clear()
    if d is not main[0]:
        return real_step(m, d, *a, **k)
    if last:
        t1 = now()
        drawing = spent.pop("SIM", 0.0)
        dt = t1 - last["t"] - drawing
        if dt > least:
            gaps.append(dict(at=round(d.time, 3), s=round(dt, 4), t0=last["t"], t1=t1, drawing=round(drawing, 4), eyes=round(wire().models[0] - last["eyes"], 4), parts={k: round(v, 4) for k, v in spent.items() if v > 1e-4}))
        else:
            loop[0] += max(dt, 0)
            loop[1] += 1
        spent.clear()
    out = real_step(m, d, *a, **k)
    last["t"], last["eyes"] = now(), wire().models[0]
    if loop[1] % 500 == 0:
        patch()
    return out


def save(out):
    parts = defaultdict(float)
    for x in gaps:
        for k, v in x["parts"].items():
            parts[k] += v
        parts["other"] += x["s"] - sum(x["parts"].values())
    total = sum(x["s"] for x in gaps)
    r = dict(what=sys.argv, sim_s=round(main[0].time, 1) if main[0] is not None else 0, thinking_s=round(total, 1), parts={k: round(v, 1) for k, v in parts.items()},
             pauses_over_1s=sum(x["s"] > 1 for x in gaps), longest_s=max((x["s"] for x in gaps), default=0),
             control_loop_ms=round(1000 * loop[0] / max(loop[1], 1), 3), steps=loop[1],
             peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), threads=os.environ.get("OMP_NUM_THREADS"), gaps=gaps, jobs=getattr(getattr(sys.modules.get("compute"), "farm", None), "log", []))
    Path(out).write_text(json.dumps(r))
    print("TRACE", {k: v for k, v in r.items() if k not in ("gaps", "jobs")}, file=sys.stderr)


def go():
    out, *rest = sys.argv[1:]
    mujoco.mj_step = step
    for c in ("render", "update_scene"):
        setattr(mujoco.Renderer, c, timed(getattr(mujoco.Renderer, c), "SIM"))
    atexit.register(save, out)
    signal.signal(signal.SIGUSR1, lambda *_: save(out))  # so far
    if rest[0] == "-m":
        sys.path.insert(0, str(ROOT))
        sys.argv = rest[1:]
        runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
    else:
        sys.path.insert(0, str(Path(rest[0]).resolve().parent))
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")


if __name__ == "__main__":
    go()
