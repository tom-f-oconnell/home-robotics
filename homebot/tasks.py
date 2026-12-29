"""Tasks: an ordered list of library skills with arguments, written as JSON so an LLM can
write one and the runner can check it before anything moves.

    {"name": ..., "scene": "print_bed", "steps": [{"id", "skill", "args", "on_fail", "why"}],
     "success": [names of the scene's final checks]}

on_fail: "abort" (default), "continue", or {"retry": n}.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import skills  # noqa: F401  (registers the library)
from .core import SKILLS, plain, run_skill

TASK_DIR = Path(__file__).resolve().parent / "tasks"
RUNS_DIR = Path(os.environ.get("HOMEBOT_RUNS") or Path(__file__).resolve().parents[1] / "runs")


def load_task(name_or_path) -> dict:
    p = Path(name_or_path)
    if not p.is_file():
        p = TASK_DIR / f"{name_or_path}.json"
    if not p.is_file():
        raise ValueError(f"no task named {name_or_path!r}; saved tasks: {sorted(f.stem for f in TASK_DIR.glob('*.json'))}")
    return json.loads(p.read_text())


def validate(task: dict) -> list[str]:
    """Problems that would stop the task before it runs (unknown skills, bad arguments)."""
    from .scenes import SCENES

    errs = []
    if task.get("scene") not in SCENES:
        errs.append(f"unknown scene {task.get('scene')!r}; known: {sorted(SCENES)}")
    ids = set()
    for i, st in enumerate(task.get("steps", [])):
        sid = st.get("id", f"#{i}")
        if sid in ids:
            errs.append(f"duplicate step id {sid}")
        ids.add(sid)
        sk = SKILLS.get(st.get("skill"))
        if sk is None:
            errs.append(f"{sid}: unknown skill {st.get('skill')!r}")
            continue
        params = sk.params()
        for a in st.get("args", {}):
            if a not in params:
                errs.append(f"{sid}: {sk.name} has no parameter {a!r} (has {sorted(params)})")
        for n, p in params.items():
            if p["required"] and n not in st.get("args", {}):
                errs.append(f"{sid}: {sk.name} needs {n!r}")
        of = st.get("on_fail", "abort")
        if not (of in ("abort", "continue") or (isinstance(of, dict) and isinstance(of.get("retry"), int))):
            errs.append(f"{sid}: bad on_fail {of!r}")
    if task.get("scene") in SCENES:
        known = SCENES[task["scene"]].final_checks
        for s in task.get("success", []):
            if s not in known:
                errs.append(f"unknown success check {s!r}; scene has {sorted(known)}")
    return errs


def save_task(task: dict, overwrite: bool = False) -> Path:
    errs = validate(task)
    if errs:
        raise ValueError("; ".join(errs))
    p = TASK_DIR / f"{task['name']}.json"
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p.name} exists; bump the name or pass overwrite")
    p.write_text(json.dumps(task, indent=2) + "\n")
    return p


def run_task(task: dict | str, seed: int = 0, run_dir: str | Path | None = None, record: bool = True,
             stop_after: str | None = None, overrides: dict | None = None) -> dict:
    """Run a task in its simulated scene and write the run directory. `overrides` maps
    step id -> args to replace (for trying a variation without editing the task).
    Returns the report (also saved as report.json / report.md)."""
    from .evaluate import write_report
    from .scenes import SCENES

    task = load_task(task) if isinstance(task, str) else task
    errs = validate(task)
    if errs:
        raise ValueError("; ".join(errs))
    run_dir = Path(run_dir or RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{task['name']}_s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "task.json").write_text(json.dumps(task, indent=2))
    scene = SCENES[task["scene"]]
    ctx, env, rec = scene.setup(seed, run_dir if record else None)
    steps_out = []
    aborted = None
    for st in task["steps"]:
        args = dict(st.get("args", {}))
        args.update((overrides or {}).get(st["id"], {}))
        tries = 1 + (st.get("on_fail", {}).get("retry", 0) if isinstance(st.get("on_fail"), dict) else 0)
        for attempt in range(tries):
            if rec:
                rec.step_begin(st["id"] + (f"_try{attempt + 1}" if attempt else ""), st["skill"], args)
            t0 = env.data.time
            res = run_skill(ctx, st["skill"], args)
            if rec:
                rec.step_end(st["id"] + (f"_try{attempt + 1}" if attempt else ""), res)
            steps_out.append({"id": st["id"], "skill": st["skill"], "args": args, "attempt": attempt + 1, "ok": res.ok,
                              "failure": res.failure, "checks": [c.to_dict() for c in res.checks],
                              "outputs": plain(res.outputs), "sim_s": round(env.data.time - t0, 2),
                              "frames": rec.frames.get(st["id"] + (f"_try{attempt + 1}" if attempt else ""), []) if rec else [],
                              "contacts": rec.contacts.get(st["id"] + (f"_try{attempt + 1}" if attempt else ""), []) if rec else [],
                              "effort": rec.effort.get(st["id"] + (f"_try{attempt + 1}" if attempt else ""), []) if rec else []})
            if res.ok:
                break
        if not res.ok and st.get("on_fail", "abort") != "continue":
            aborted = st["id"]
            break
        if stop_after and st["id"] == stop_after:
            break
    final = [c.to_dict() for c in scene.final_checks_run(ctx, task.get("success", []))]
    if rec:
        rec.snapshot("final")
    rec_out = rec.finish() if rec else {}
    report = {"task": task["name"], "task_version": task.get("version"), "author": task.get("author"),
              "seed": seed, "robot": getattr(env, "robot_name", "stock"), "scene": task["scene"], "layout": ctx.memory.get("layout"), "overrides": overrides or {},
              "stopped_after": stop_after, "aborted_at": aborted, "steps": steps_out, "final_checks": final,
              "success": all(c["passed"] is True for c in final) and aborted is None and not stop_after,
              "proxies": list(scene.proxies), "files": rec_out, "sim_time_s": round(float(env.data.time), 1),
              "run_dir": str(run_dir)}
    write_report(run_dir, report)
    return report
