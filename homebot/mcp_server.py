"""MCP server: how Claude (or any MCP client) works with the robot's skill library, the
house tool database and simulated trials.

    python -m homebot.mcp_server                           # stdio, for Claude Code
    claude mcp add homebot -- python -m homebot.mcp_server   # register it with Claude Code

What an LLM can do through it:
  * read the skill library and the house tool database (and note where a tool was seen);
  * write a task as an ordered list of library skills, have it checked, and save it;
  * start simulated trials, wait for them, and read their diagnostics: the measured
    report, key frames from the cameras, the trace plot and trace statistics;
  * store its own judgement of a run, kept apart from the measured checks;
  * compare runs, and propose new candidate skills as code.

What it cannot do: move a real robot (there is none yet; that will sit behind a separate,
person-approved switch and only accept tested skills), promote a candidate skill to the
library (python -m homebot.promote, a person's decision), or run candidate code unless
the server was started with --allow-candidate-code.

Nothing here is real-time: skills run to completion inside the simulator (later, on the
robot), and this server only starts them and reads results.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:  # mcp >= 2
    from mcp.server.mcpserver import Image, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp import Image
    from mcp.server.fastmcp.exceptions import ToolError

from . import skills as skill_lib
from .core import SKILLS
from .evaluate import JUDGEMENT_SCHEMA, save_judgement, summarize
from .tasks import RUNS_DIR, TASK_DIR, _flat_steps, load_task, save_task, validate
from .tooldb import ToolDB

REPO = Path(__file__).resolve().parents[1]
ALLOW_CANDIDATES = False
MAX_PARALLEL = int(os.environ.get("HOMEBOT_MAX_PARALLEL", "3"))  # simulated trials running at once

INSTRUCTIONS = """Tools for teaching a home robot new tasks in simulation.

A task is a JSON list of steps; each step runs one skill from the library with arguments.
Typical loop: list_skills / describe_skill and find_house_tools to see what exists ->
write the task -> validate_task -> save_task -> start_runs on several seeds -> run_status
until finished -> get_report, get_frames, get_trace_stats -> submit_judgement ->
change arguments (overrides) or the task and try again -> compare_runs.

Measured checks (robot sensors, simulator state, device APIs) and your judgement are
stored separately. Look at the frames yourself; do not just restate the checks, and say
where they disagree. Each report lists what the simulation fakes ("proxies")."""

server = MCPServer("homebot", instructions=INSTRUCTIONS)


def tool(name: str | None = None):
    """Register an MCP tool whose expected failures (unknown names, a task that does not
    validate, a judgement that does not match the schema) reach the model as a readable
    message. Anything else is a crash and stays in the server's log."""

    def wrap(fn):
        @functools.wraps(fn)
        def inner(*a, **kw):
            try:
                return fn(*a, **kw)
            except (ValueError, KeyError) as e:
                raise ToolError(str(e.args[0]) if e.args else type(e).__name__) from e
            except (FileExistsError, FileNotFoundError) as e:
                raise ToolError(str(e)) from e

        return server.tool(name=name)(inner) if name else server.tool()(inner)

    return wrap


def _run_dir(run_id: str) -> Path:
    p = (RUNS_DIR / run_id).resolve()
    if RUNS_DIR.resolve() not in p.parents or not p.is_dir():
        raise ValueError(f"unknown run {run_id!r}; see list_runs")
    return p


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _status(rd: Path) -> dict:
    """status.json of a run, corrected when the process behind a "running" state is gone."""
    st = json.loads((rd / "status.json").read_text()) if (rd / "status.json").exists() else {}
    if st.get("state") in ("running", "starting") and "pid" in st and not _alive(st["pid"]):
        st["state"] = "crashed"
        st.setdefault("note", "the process ended without writing a result")
    return st


# ------------------------------------------------------------------------------ skills
@tool()
def list_skills(tag: str = "", include_candidates: bool = True) -> list[dict]:
    """List skills: name, one-line description, hands needed, status ("tested" skills are
    in the library; "candidate" ones are proposals) and tags. Filter by tag if given."""
    if include_candidates and ALLOW_CANDIDATES:
        skill_lib.load_candidates()
    out = []
    for s in SKILLS.values():
        if (not tag or tag in s.tags) and (include_candidates or s.status == "tested"):
            out.append({"name": s.name, "description": s.description, "hands": s.hands, "status": s.status,
                        "tags": list(s.tags)})
    return out


@tool()
def describe_skill(name: str) -> dict:
    """Everything about one skill: parameters with defaults, its start condition, what its
    success checks measure, and what to try when it fails."""
    if name not in SKILLS:
        raise ValueError(f"unknown skill {name!r}; known: {sorted(SKILLS)}")
    return SKILLS[name].describe()


@tool()
def propose_skill(name: str, code: str, overwrite: bool = False) -> dict:
    """Propose a new skill as Python code. It is linted and saved as a candidate, not added
    to the library. The code must define `def <name>(ctx, ...)` with a docstring, decorated
    with @skill(start=..., success=..., recovery=..., status="candidate"), return a
    SkillResult built from Checks, move the robot only through ctx.robot, and look things
    up through ctx.world and ctx.tools. Read an existing skill's source first (homebot/
    skills/manipulation.py). Candidates run in simulation only, and only if the person who
    started this server allowed candidate code."""
    path = skill_lib.save_candidate(name, code, overwrite)
    return {"saved": str(path.relative_to(REPO)), "status": "candidate",
            "runnable_now": ALLOW_CANDIDATES,
            "note": "" if ALLOW_CANDIDATES else "this server was started without --allow-candidate-code, "
                    "so tasks cannot use it until a person restarts the server with that flag"}


# -------------------------------------------------------------------------- house tools
@tool()
def find_house_tools(text: str = "", kind: str = "") -> list[dict]:
    """Search the house tool database (tools, devices, fixtures, containers) by words in
    the name or uses, and/or by kind. Returns id, name, kind, uses, where it is and
    whether that location is known."""
    db = ToolDB()
    return [{"id": it["id"], "name": it["name"], "kind": it.get("kind"), "uses": it.get("uses", []),
             "location": it.get("location", {}), "seen": it.get("seen")} for it in db.find(text, kind or None)]


@tool()
def get_house_tool(item_id: str) -> dict:
    """The full database entry of one item: location, size, grasp points (where and how the
    gripper may hold it), named features (edges, surfaces), interfaces (e.g. OctoPrint),
    limits and safety notes."""
    return ToolDB().get(item_id)


@tool()
def update_house_tool_location(item_id: str, place: str, pos: list[float] | None = None, note: str = "") -> dict:
    """Record where an item is now (a place in words, and a position if known). Use it when
    the robot or a person has seen the item somewhere new. The change is written to the
    database file."""
    db = ToolDB()
    it = db.get(item_id)
    loc = it.setdefault("location", {})
    loc.update({"place": place, "known": True, **({"pos": [round(float(v), 3) for v in pos]} if pos else {})})
    if note:
        it["notes"] = (it.get("notes", "") + " " + note).strip()
    db.mark_seen(item_id, pos or loc.get("pos", [0, 0, 0]), place=place, save=True)
    return it


# -------------------------------------------------------------------------------- tasks
@tool()
def list_scenes() -> list[dict]:
    """Simulated scenes a task can run in, the final checks each scene can measure (use
    their names in a task's "success" list), and what each simulation fakes."""
    from .scenes import SCENES

    return [{"scene": n, "final_checks": sorted(s.final_checks), "proxies": list(s.proxies)} for n, s in SCENES.items()]


@tool()
def list_tasks() -> list[dict]:
    """Saved tasks: name, description, scene, number of steps, author."""
    out = []
    for f in sorted(TASK_DIR.glob("*.json")):
        t = json.loads(f.read_text())
        out.append({"name": t["name"], "description": t.get("description", ""), "scene": t.get("scene"),
                    "steps": len(t.get("steps", [])), "author": t.get("author")})
    return out


@tool()
def get_task(name: str) -> dict:
    """A saved task's full JSON."""
    return load_task(name)


@tool()
def validate_task(task: dict) -> dict:
    """Check a task before saving or running it: scene, skill names, argument names,
    required arguments, on_fail values, success check names. Task format:
    {"name", "description", "scene", "author", "steps": [{"id", "skill", "args", "on_fail",
    "why"}], "success": [...]}. on_fail is "abort" (default), "continue" or {"retry": n}."""
    if ALLOW_CANDIDATES:
        skill_lib.load_candidates()
    errs = validate(task)
    cand = sorted({st["skill"] for st in task.get("steps", [])
                   if st.get("skill") in SKILLS and SKILLS[st["skill"]].status != "tested"})
    return {"ok": not errs, "errors": errs, "candidate_skills_used": cand}


@tool(name="save_task")
def save_task_tool(task: dict, overwrite: bool = False) -> dict:
    """Validate and save a task under its name. Put who wrote it in "author" (model name,
    or the person). Saved tasks can be run with start_runs."""
    if ALLOW_CANDIDATES:
        skill_lib.load_candidates()
    path = save_task(task, overwrite)
    return {"saved": str(path.relative_to(REPO))}


# --------------------------------------------------------------------------------- runs
@tool()
def start_runs(task: str, seeds: list[int] | None = None, overrides: dict | None = None,
               stop_after: str = "") -> list[dict]:
    """Start one simulated trial of a saved task per seed. Each seed is a different layout
    (where the printer stands and how it is turned, where the bin and the pad are, where
    the robot starts, the print's size and spot, the dirt), so success on one seed says
    little; use at least three. Trials run in the background, 5 to 10 minutes each; poll
    run_status. Only a few may run at once (the error says how many). `overrides` replaces
    step arguments for these trials only: {"step_id": {"arg": value}}. `stop_after` ends
    each trial after that step id (such a trial never counts as a success)."""
    t = load_task(task)
    seeds = seeds or [0]
    running = [rd.name for rd in RUNS_DIR.glob("*") if rd.is_dir() and _status(rd).get("state") in ("running", "starting")]
    if len(running) + len(seeds) > MAX_PARALLEL:
        raise ValueError(f"{len(running)} trial(s) already running ({', '.join(running) or 'none'}) and you asked for "
                         f"{len(seeds)} more; at most {MAX_PARALLEL} run at once on this computer. Wait for "
                         f"run_status to say finished, or start fewer.")
    known = {st["id"] for st in _flat_steps(t["steps"])[0]}
    bad = sorted(set(overrides or {}) - known) + ([stop_after] if stop_after and stop_after not in known else [])
    if bad:
        raise ValueError(f"no such step id(s) {bad}; the task's steps are {sorted(known)}")
    out = []
    for seed in seeds:
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{t['name']}_s{seed}"
        rd = RUNS_DIR / run_id
        rd.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "homebot.run", task, "--seeds", str(seed), "--out", str(rd)]
        if overrides:
            cmd += ["--overrides", json.dumps(overrides)]
        if stop_after:
            cmd += ["--stop-after", stop_after]
        if ALLOW_CANDIDATES:
            cmd += ["--candidates"]
        with open(rd / "log.txt", "w") as log:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (rd / "status.json").write_text(json.dumps({"state": "starting", "seed": seed, "pid": proc.pid}))
        out.append({"run_id": run_id, "seed": seed})
        time.sleep(1.1)  # run ids are timestamps
    return out


@tool()
def run_status(run_id: str) -> dict:
    """Whether a trial is running, finished or crashed; steps completed so far; and, when
    finished, the measured result."""
    rd = _run_dir(run_id)
    st = _status(rd) or {"state": "finished" if (rd / "report.json").exists() else "unknown"}
    done = []
    if (rd / "events.jsonl").exists():
        for line in (rd / "events.jsonl").read_text().splitlines():
            e = json.loads(line)
            if e["kind"] == "step_end":
                done.append(f"{e['step']}:{'ok' if e['ok'] else 'FAILED'}")
    st["steps_done"] = done
    if st.get("state") == "crashed" or (st.get("state") != "finished" and (rd / "log.txt").exists()):
        st["log_tail"] = (rd / "log.txt").read_text()[-800:]
    return st


@tool()
def list_runs(task: str = "", limit: int = 20) -> list[dict]:
    """Recent trials, newest first: run id, state, measured success, stored judgements."""
    out = []
    for rd in sorted((p for p in RUNS_DIR.glob("*") if p.is_dir()), reverse=True):
        if task and f"_{task}_s" not in rd.name:
            continue
        st = _status(rd)
        js = sorted(p.stem for p in (rd / "judgements").glob("*.json")) if (rd / "judgements").exists() else []
        out.append({"run_id": rd.name, "state": st.get("state", "finished" if (rd / "report.json").exists() else "unknown"),
                    "success": st.get("success"), "judgements": js})
        if len(out) >= limit:
            break
    return out


@tool()
def get_report(run_id: str, step_id: str = "") -> str:
    """The measured report of a finished trial (Markdown): final checks, every step's
    checks with values, thresholds and where each number came from, failure reasons, what
    the simulation fakes, and file names of frames. With step_id, only that step in full
    (JSON, including the skill's outputs and any traceback)."""
    rd = _run_dir(run_id)
    if not (rd / "report.json").exists():
        raise ValueError("no report yet; see run_status")
    if not step_id:
        return (rd / "report.md").read_text()
    r = json.loads((rd / "report.json").read_text())
    steps = [s for s in r["steps"] if s["id"] == step_id]
    if not steps:
        raise ValueError(f"no step {step_id!r}; steps: {[s['id'] for s in r['steps']]}")
    ev = rd / "events.jsonl"
    events = [json.loads(line) for line in ev.read_text().splitlines()] if ev.exists() else []
    notes = [e for e in events if e["kind"] == "note" and (e.get("step") or "").startswith(step_id)]
    return json.dumps({"attempts": steps, "notes": notes}, indent=2, default=str)  # attempts include first contacts


@tool()
def get_frames(run_id: str, step_id: str = "", camera: str = "overview", when: str = "end",
               max_frames: int = 4) -> list:
    """Camera frames from a trial, as images. Cameras: overview (the room), printer_cam
    (looks down at the print bed), bin_cam (looks straight down into the bin and at the
    floor around it), head_cam (the robot's own view). `when`: "start" or "end" of a step,
    "inspect" (the pictures inspect_surface took, printer_cam only) or "final" (after the
    last step). Without step_id you get the frames of the first max_frames steps in order;
    ask per step for more."""
    rd = _run_dir(run_id)
    files = sorted((rd / "frames").glob("*.png"))
    pick = [f for f in files if f.stem.endswith(f"_{camera}") and
            (when in ("inspect", "final") and f"_{when}" in f.stem or
             when in ("start", "end") and f"_{when}_" in f.stem)]
    if step_id:
        pick = [f for f in pick if f"_{step_id}_" in f.stem or f"_{step_id}_try" in f.stem]
    pick = pick[:max(1, min(max_frames, 8))]
    if not pick:
        raise ValueError(f"no frames match; available: {sorted({f.stem.split('_', 1)[1] for f in files})[:60]}")
    out = []
    for f in pick:
        out.append(f"{f.name}:")
        out.append(Image(path=f))
    return out


@tool()
def get_trace_plot(run_id: str) -> list:
    """One image of the whole trial over time: each hand's tracking error (actual position
    against where the joint commands put it), gripper openings, whether each hand's
    fingers both touch the held object, object heights and the sheet's bend. Steps are
    shaded green (passed) or red (failed)."""
    rd = _run_dir(run_id)
    if not (rd / "traces.png").exists():
        raise ValueError("no trace plot yet; see run_status")
    return ["traces.png:", Image(path=rd / "traces.png")]


@tool()
def get_trace_stats(run_id: str, step_id: str = "") -> dict:
    """Numbers from the recorded traces, per step (or one step): when it ran (simulated
    seconds) and how far the base moved; per hand the worst and mean tracking error
    (actual position against where the joint commands put it, mm; large values mean the
    arm was loaded or blocked) and when the worst was (look at that moment with
    get_video_frames), how far it ended from the goal of its last move (mm), the smallest
    gripper opening (mm) and the fraction of the step it held its object with both
    fingers; how far tracked objects moved and where they ended; the largest sheet bend
    (deg); the arm motor that worked hardest as a share of its limit, and every arm motor
    that got to 90% of its limit, with for how long (a motor at its limit for seconds
    explains a hand that stopped short; a fraction of a second is a quick move)."""
    import numpy as np

    from .recorder import effort_near_limit

    rd = _run_dir(run_id)
    z = np.load(rd / "traces.npz", allow_pickle=False)
    t = z["t"]
    out = {}
    for (t0, t1), name in zip(z["step_marks"], z["step_names"]):
        name = str(name)
        if step_id and name != step_id and not name.startswith(step_id + "_try"):
            continue
        m = (t >= t0) & (t <= t1)
        if not m.any():
            out[name] = {"sim_s": round(float(t1 - t0), 2), "note": "no samples (step took no simulated time)"}
            continue
        e = {"from_s": round(float(t0), 2), "to_s": round(float(t1), 2), "sim_s": round(float(t1 - t0), 2)}
        if "base" in z.files:
            b = z["base"][m]
            e["base_moved_m"] = round(float(np.linalg.norm(b[-1][:2] - b[0][:2])), 3)
            e["base_end"] = [round(float(b[-1][0]), 3), round(float(b[-1][1]), 3), round(float(np.degrees(b[-1][2])), 1)]
        for h in ("left", "right"):
            err = np.linalg.norm(z[f"{h}_tcp"][m] - z[f"{h}_cmd"][m], axis=1) * 1000
            e[f"{h}_tracking_error_mm"] = {"max": round(float(err.max()), 1), "mean": round(float(err.mean()), 1),
                                           "worst_at_s": round(float(t[m][err.argmax()]), 2)}
            goal = float(np.linalg.norm(z[f"{h}_tcp"][m][-1] - z[f"{h}_goal"][m][-1]) * 1000)
            if np.isfinite(goal):
                e[f"{h}_end_distance_to_goal_mm"] = round(goal, 1)
            e[f"{h}_min_opening_mm"] = round(float(z[f"{h}_opening"][m].min()) * 1000, 1)
            if f"{h}_contact" in z:
                e[f"{h}_holding_fraction"] = round(float(z[f"{h}_contact"][m].mean()), 2)
        for k in z.files:
            if k.startswith("pos__"):
                p = z[k][m]
                e[f"{k[5:]}_moved_m"] = round(float(np.linalg.norm(p[-1] - p[0])), 3)
                e[f"{k[5:]}_end_pos"] = [round(float(v), 3) for v in p[-1]]
        if "sheet_flex_deg" in z:
            e["max_sheet_bend_deg"] = round(float(np.abs(z["sheet_flex_deg"][m]).max()), 2)
        if "effort" in z.files and len(z["effort_names"]):
            names, eff = [str(n) for n in z["effort_names"]], np.abs(z["effort"][m])
            j = int(eff.max(axis=0).argmax())
            e["highest_motor_effort"] = {"motor": names[j], "share_of_limit": round(float(eff[:, j].max()), 2),
                                         "at_s": round(float(t[m][eff[:, j].argmax()]), 2)}
            e["motors_near_limit"] = effort_near_limit(names, t[m], eff)
        out[name] = e
    return out


@tool()
def get_video_frames(run_id: str, times_s: list[float], camera: str = "overview") -> list:
    """Frames from the trial's video at up to 6 simulated times, for looking at what
    happened in the middle of a step: get_frames only has each step's first and last
    frame. Cameras: overview (the room) and printer_cam (close, looking down at the print
    bed). get_trace_stats gives each step's time span and when each hand's tracking error
    peaked; the report lists when things first touched each other."""
    import io

    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image as PILImage

    from .recorder import VIDEO_HZ

    rd = _run_dir(run_id)
    if not (rd / "report.json").exists():
        raise ValueError("this trial has not finished; its video can be read once it has (see run_status)")
    vid = rd / ("video.mp4" if camera == "overview" else f"video_{''.join(c for c in camera if c.isalnum() or c == '_')}.mp4")
    if not vid.exists():
        have = ["overview" if f.stem == "video" else f.stem[6:] for f in sorted(rd.glob("video*.mp4"))]
        raise ValueError(f"this trial has no {camera} video; it has: {have or 'none (still running, or no ffmpeg)'}")
    if not times_s:
        raise ValueError("give at least one time in simulated seconds")
    z = np.load(rd / "traces.npz", allow_pickle=False)
    reader = imageio.get_reader(vid)
    n = reader.count_frames()
    # runs recorded before frame times were saved: frames are 1/VIDEO_HZ plus one physics step apart
    vt = z["video_t"] if "video_t" in z.files else float(z["t"][0]) + np.arange(n) * (1.0 / VIDEO_HZ + 0.002)
    out = []
    for want in list(times_s)[:6]:
        i = int(np.argmin(np.abs(vt[:n] - float(want))))
        buf = io.BytesIO()
        PILImage.fromarray(reader.get_data(i)).save(buf, format="PNG")
        out.append(f"t = {float(vt[i]):.2f} s:")
        out.append(Image(data=buf.getvalue(), format="png"))
    reader.close()
    return out


# ---------------------------------------------------------------------------- judging
@tool()
def judgement_schema() -> dict:
    """The JSON schema a judgement must follow (verdict, confidence, per-step assessments
    with evidence, disagreements with the measured checks, likely causes, next trials,
    missing diagnostics)."""
    return JUDGEMENT_SCHEMA


@tool()
def submit_judgement(run_id: str, judgement: dict, judge: str) -> dict:
    """Store your judgement of a finished trial (see judgement_schema), after reading its
    report and looking at its frames and traces. `judge` names who is judging (model name).
    It is saved beside the measured report, never merged into it. Returns how it compares
    with the measured result: agreement on the outcome, and steps that only the checks or
    only you flagged."""
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in judge)[:60] or "judge"
    judgement = dict(judgement)
    judgement["_judge"] = {"backend": "mcp", "model": judge}
    return save_judgement(_run_dir(run_id), name, judgement)


@tool()
def compare_runs(run_ids: list[str]) -> dict:
    """Pass counts per step and per final check over several trials, each trial's measured
    result and the judgements stored for it. Use it to see which step is unreliable across
    layouts, and whether a change helped."""
    return summarize([_run_dir(r) for r in run_ids])


def main():
    global ALLOW_CANDIDATES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-candidate-code", action="store_true",
                    help="let tasks use skills from skills/candidates/ (LLM-written code runs on this computer, "
                         "in simulation). Off by default.")
    ap.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http"])
    a = ap.parse_args()
    ALLOW_CANDIDATES = a.allow_candidate_code
    RUNS_DIR.mkdir(exist_ok=True)
    server.run(a.transport)


if __name__ == "__main__":
    main()
