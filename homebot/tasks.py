"""Tasks: an ordered list of library skills with arguments, written as JSON so an LLM can
write one and the runner can check it before anything moves.

    {"name": ..., "scene": "print_bed", "steps": [{"id", "skill", "args", "on_fail", "why"}],
     "success": [names of the scene's final checks]}

on_fail: "abort" (default), "continue", or {"retry": n}. "continue" only says what to do next: a step that failed still fails the run, whatever the final
checks say, unless a later try of it worked, or a later step that makes up for it did and says so: "recovers": ["tidy", "check"].

A step can also be a loop over a list an earlier step made (ctx.memory[for_each]), for
work whose amount isn't known when the task is written:

    {"id": "tidy", "for_each": "to_pick", "order": "nearest", "passes": 2, "on_fail": "continue",
     "steps": [{"id": "pick", "skill": "pick_up", "args": {"item": "$item"}}, ...]}

"$item" stands for the list entry. If one of the inner steps fails, the rest of that round is
skipped and the item is tried again in the next pass. What is still left at the end is
put in ctx.memory["failed_<id>"] and the step fails. In the report the inner steps are named
tidy.<item>.pick (with .2 after the item on a second pass).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import control, skills  # noqa: F401  (skills registers the library)
from .core import SKILLS, SkillResult, plain, run_skill
from .safe_state import StopChore

TASK_DIR = Path(__file__).resolve().parent / "tasks"
RUNS_DIR = Path(os.environ.get("HOMEBOT_RUNS") or Path(__file__).resolve().parents[1] / "runs")


def load_task(name_or_path) -> dict:
    p = Path(name_or_path)
    if not p.is_file():
        p = TASK_DIR / f"{name_or_path}.json"
    if not p.is_file():
        raise ValueError(f"no task named {name_or_path!r}; saved tasks: {sorted(f.stem for f in TASK_DIR.glob('*.json'))}")
    return json.loads(p.read_text())


def _flat_steps(steps):
    """Every step that runs a skill, those inside loops included, and the loops' problems."""
    out, errs = [], []
    for i, st in enumerate(steps):
        if "for_each" not in st:
            out.append(st)
            continue
        sid = st.get("id", f"#{i}")
        inner = st.get("steps") or []
        if not inner or any("for_each" in x for x in inner):
            errs.append(f"{sid}: a for_each step needs a list of plain steps")
        if st.get("order", "given") not in ("given", "nearest"):
            errs.append(f"{sid}: unknown order {st.get('order')!r}")
        if st.get("on_fail", "abort") not in ("abort", "continue"):
            errs.append(f"{sid}: a loop's on_fail is abort or continue")
        out += [{**x, "id": f"{sid}.{x.get('id', k)}"} for k, x in enumerate(inner) if "for_each" not in x]
    return out, errs


def validate(task: dict) -> list[str]:
    """Problems that would stop the task before it runs (unknown skills, bad arguments)."""
    from .scenes import SCENES

    steps, errs = _flat_steps(task.get("steps", []))
    if task.get("scene") not in SCENES:
        errs.append(f"unknown scene {task.get('scene')!r}; known: {sorted(SCENES)}")
    ids = set()
    for i, st in enumerate(steps):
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
    before = []
    for st in task.get("steps", []):
        if missing := [x for x in st.get("recovers", []) if x not in before]:
            errs.append(f"{st.get('id')}: recovers {missing}, but no step before it is called that")
        before.append(st.get("id"))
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
    link = control.from_environment(task["name"], seed=seed)  # None unless the phone app's hub started this
    ctx, env, rec = scene.setup(seed, run_dir if record else None)
    feed = None
    if link is not None and link.home:
        from .app.feed import Feed

        feed = Feed(link, ctx, env, task["name"])
        if link.only_stand_by:  # switched on to be driven by hand, with its arms out of the way of doors
            control.say("Folding its arms")
            run_skill(ctx, "tuck_arms", {})
            if hasattr(ctx.robot, "fold_narrow"):
                ctx.robot.fold_narrow()
            feed.rest(False)
            return {"task": task["name"], "success": True, "steps": [], "final_checks": [], "run_dir": str(run_dir)}
    steps_out = []
    aborted = ended = None
    check = getattr(getattr(ctx.robot, "ctrl", None), "self_check", None)
    def run_step(st, sid, item=None, count=None):
        """One plain step, with its retries. Returns whether it passed."""
        args = dict(st.get("args", {}))
        args.update((overrides or {}).get(st["id"], {}))
        args = {k: item if v == "$item" else v for k, v in args.items()}
        tries = 1 + (st.get("on_fail", {}).get("retry", 0) if isinstance(st.get("on_fail"), dict) else 0)
        for attempt in range(tries):
            name = sid + (f"_try{attempt + 1}" if attempt else "")
            if rec:
                rec.step_begin(name, st["skill"], args)
            t0 = env.data.time
            note_step(sid)
            control.step(sid, st["skill"], args, count)
            if check:
                check.step = sid
            res = run_skill(ctx, st["skill"], args)
            if rec:
                rec.step_end(name, res)
            steps_out.append({"id": sid, "skill": st["skill"], "args": args, "attempt": attempt + 1, "ok": res.ok,
                              "failure": res.failure, "checks": [c.to_dict() for c in res.checks],
                              "outputs": plain(res.outputs), "sim_s": round(env.data.time - t0, 2), "end_s": round(float(env.data.time), 2),
                              "frames": rec.frames.get(name, []) if rec else [],
                              "contacts": rec.contacts.get(name, []) if rec else [],
                              "effort": rec.effort.get(name, []) if rec else []})
            if res.ok or check and check.over:
                break
        return res.ok

    def run_loop(st):
        left = list(ctx.memory.get(st["for_each"], []))
        for k in range(st.get("passes", 1)):
            todo, left = left, []
            of = len(todo)
            while todo and not sent_home():
                if st.get("order") == "nearest":
                    b = ctx.robot.base_pose()
                    todo.sort(key=lambda i: float(((ctx.world.pose(i)[0][:2] - b[:2]) ** 2).sum()))
                item = todo.pop(0)
                count = of - len(todo), of
                for x in st["steps"]:
                    sid = f"{st['id']}.{item}{f'.{k + 1}' if k else ''}.{x['id']}"
                    if not run_step({**x, "id": f"{st['id']}.{x['id']}"}, sid, item, count) and x.get("on_fail") != "continue":
                        left.append(item)
                        break
        ctx.memory[f"failed_{st['id']}"] = left
        return not left

    def sent_home():
        """Dock was pressed, and nothing is in its hands any more."""
        return link is not None and link.go_home and not link.held(ctx.robot.ctrl)

    def run_all():
        """Every step. Returns where it stopped, if it did."""
        for st in task["steps"]:
            ok = run_loop(st) if "for_each" in st else run_step(st, st["id"])
            if check and check.over:  # with $HOMEBOT_SELF_CHECK=stop: it has failed, whatever comes next
                return st["id"]
            if not ok and st.get("on_fail", "abort") != "continue":
                return st["id"]
            if stop_after and st["id"] == stop_after or sent_home():
                return None  # sent home: not with something in its hand
        return None

    try:
        aborted = run_all()
    except StopChore as why:  # Abort in the phone app, or the battery
        from .put_down import end_early, said

        aborted = f"ended early: {why}"
        if rec and rec.step_id:
            rec.step_end(rec.step_id, SkillResult(False, [], aborted))
        control.say("Putting down what it holds")
        ended = end_early(ctx, task, str(why), tell=lambda text: link and link.alert("alarm", text, "put down"))
        if link:
            link.alert("needs you" if str(why) == "battery" else "note", ("The battery is low. " if str(why) == "battery" else "") + "Ended early. " + said(ended), "put down")
    early = str(aborted)[13:] if ended is not None else "sent home" if sent_home() and len(steps_out) and steps_out[-1]["id"] != task["steps"][-1]["id"] else None
    if early == "sent home":
        link.alert("note", "Went home before the chore was finished", "sent home")
    final = [c.to_dict() for c in scene.final_checks_run(ctx, task.get("success", []))]
    if rec:
        rec.snapshot("final")
    rec_out = rec.finish() if rec else {}
    lost = unrecovered(steps_out, task)
    report = {"task": task["name"], "task_version": task.get("version"), "author": task.get("author"),
              "seed": seed, "robot": getattr(env, "robot_name", "stock"), "scene": task["scene"], "layout": ctx.memory.get("layout"), "overrides": overrides or {},
              "stopped_after": stop_after, "aborted_at": aborted, "ended_early": ended, "steps": steps_out, "final_checks": final,
              "failed_steps": [s["id"] for s in lost],
              "success": all(c["passed"] is True for c in final) and aborted is None and not stop_after and not lost,
              "proxies": list(scene.proxies), "files": rec_out, "sim_time_s": round(float(env.data.time), 1),
              "run_dir": str(run_dir)}
    write_report(run_dir, report)
    if feed:
        feed.finish(report)
        control.done(success=report["success"], ended=early)
        feed.rest(ended is None)
    if not report["success"] and not stop_after and not (check and check.over):  # self_check has noted that one already
        note_failure(report, ctx, task)
    return report


def unrecovered(steps: list[dict], task: dict | None = None) -> list[dict]:
    """The steps that failed and that nothing later made up for (robot/aharobot/failures.py)."""
    import failures

    return failures.unrecovered(steps, {s["id"]: s["recovers"] for s in (task or {}).get("steps", []) if s.get("recovers")})


def note_step(name):
    import failures  # on the path once the robot is loaded

    failures.step(name)


def note_failure(report: dict, ctx=None, task=None):
    """The first thing that went wrong, for grouping runs (robot/aharobot/failures.py): also a step that the task went on without, since what comes
    after it often fails because of it. A step that worked on a later try doesn't count."""
    import failures

    lost = {failures.same_step(s["id"]) for s in unrecovered(report["steps"], task)}
    failed = [s for s in report["steps"] if not s["ok"] and failures.same_step(s["id"]) in lost]
    touched = next((c["value"][0] for c in report["final_checks"] if c["name"] == "no_self_contact" and c["passed"] is False), None)
    bad = [c for c in report["final_checks"] if c["passed"] is not True]
    then = [s["id"] for s in failed[1:]] + [c["name"] for c in bad]
    if touched and (not failed or touched["first_s"] <= failed[0]["end_s"]):
        at = next((s["id"] for s in report["steps"] if touched["first_s"] <= s["end_s"]), None)
        return failures.note("no_self_contact", at, touched["links"], at_s=touched["first_s"], peak_n=touched["peak_n"])
    if failed:
        step = failed[0]
        c = next((c for c in step["checks"] if c["passed"] is False), None)
        why = c["name"] if c else str(step["failure"] or "failed").split(":")[0]
        parts = [f"link_{v[0]}6" if k == "hand" and v in ("left", "right") else str(v) for k, v in step["args"].items()
                 if k in ("item", "object", "tool", "target", "surface_item", "container", "hand")]
        bodies = []  # the same things by their names in the simulator, for the clip's camera
        for p in parts:
            it = ctx.tools.items.get(p) if ctx else None
            bodies += [ctx.world.body(p)] if it else [p] if p.startswith("link_") else []
        return failures.note(why, step["id"], parts, at_s=step["end_s"], exact=False, bodies=bodies, from_s=round(step["end_s"] - step["sim_s"], 2), why=step["failure"],
                             detail=(c or {}).get("detail") or "", then=then)
    if bad:
        return failures.note(bad[0]["name"], "at the end", [], then=then[1:])
