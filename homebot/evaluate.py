"""Run reports, and LLM judgements kept separate from the measured checks.

report.json / report.md: written by the runner from measured checks only.
judgements/<judge>.json: an LLM's (or a person's) verdict on the same run, in
JUDGEMENT_SCHEMA. Comparing the two is the point: we've already seen a measured check
pass a crumpled shirt (LeHome's fold rule), and an LLM looking at frames can be just as
wrong the other way. Disagreements are listed, not resolved automatically.

    python -m homebot.evaluate runs/<run> --judge claude-code   # Claude Code's sign-in on this computer
    python -m homebot.evaluate runs/<run> --judge anthropic     # Claude API (ant auth login, or an API key)
    python -m homebot.evaluate runs/<run> --judge local --model <vision model>   # small model on the LAN
    python -m homebot.evaluate runs/<run> --judge manual        # writes judge_prompt.md; answer in judge_answer.json
    python -m homebot.evaluate --summary runs/a runs/b runs/c   # pass counts over several runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Kept inside what Claude's structured outputs accept: every object closed
# (additionalProperties false) with all keys required, no numeric ranges, no free-form
# dicts. That is why `overrides` is a list of {step_id, arg, value_json} and not a dict.
JUDGEMENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "confidence", "summary", "steps", "disagreements", "likely_causes", "next_trials",
                 "missing_diagnostics"],
    "properties": {
        "verdict": {"type": "string", "enum": ["success", "partial", "failure", "unsure"]},
        "confidence": {"type": "number", "description": "0 to 1"},
        "summary": {"type": "string", "description": "two or three sentences"},
        "steps": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "assessment", "evidence"],
            "properties": {"id": {"type": "string"},
                           "assessment": {"type": "string", "enum": ["ok", "problem", "unclear"]},
                           "evidence": {"type": "string", "description": "which frame, trace or check this rests on"}}}},
        "disagreements": {"type": "array", "items": {"type": "string"},
                          "description": "places where the images or traces contradict a measured check"},
        "likely_causes": {"type": "array", "items": {"type": "string"}},
        "next_trials": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["change", "overrides", "seeds"],
            "properties": {
                "change": {"type": "string"},
                "overrides": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["step_id", "arg", "value_json"],
                    "properties": {"step_id": {"type": "string"}, "arg": {"type": "string"},
                                   "value_json": {"type": "string", "description": "the new value, JSON-encoded"}}}},
                "seeds": {"type": "array", "items": {"type": "integer"}}}}},
        "missing_diagnostics": {"type": "array", "items": {"type": "string"},
                                "description": "data that would have made this judgement easier"},
    },
}


def check_schema(value, schema, path="$") -> list[str]:
    """Problems with `value` against the subset of JSON Schema used above (type, enum,
    required, properties, items, additionalProperties false). Used for every judge,
    because only some backends enforce the schema themselves."""
    errs = []
    types = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool}
    t = schema.get("type")
    if t and (not isinstance(value, types[t]) or (t in ("integer", "number") and isinstance(value, bool))):
        return [f"{path}: expected {t}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not one of {schema['enum']}")
    if t == "object":
        for k in schema.get("required", []):
            if k not in value:
                errs.append(f"{path}: missing {k!r}")
        for k, v in value.items():
            if k in schema.get("properties", {}):
                errs += check_schema(v, schema["properties"][k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False and not k.startswith("_"):
                errs.append(f"{path}: unexpected key {k!r}")
    if t == "array" and "items" in schema:
        for i, v in enumerate(value):
            errs += check_schema(v, schema["items"], f"{path}[{i}]")
    return errs


def overrides_from_trial(trial: dict) -> dict:
    """A judgement's next_trials[i].overrides list -> the {step_id: {arg: value}} dict run_task takes."""
    out = {}
    for o in trial.get("overrides", []):
        out.setdefault(o["step_id"], {})[o["arg"]] = json.loads(o["value_json"])
    return out


def write_report(run_dir, report: dict):
    run_dir = Path(run_dir)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (run_dir / "report.md").write_text(report_markdown(report))


def report_markdown(r: dict) -> str:
    L = [f"# Run report: {r['task']} (seed {r['seed']})", ""]
    L.append(f"**Measured result: {'SUCCESS' if r['success'] else 'FAILED'}**"
             + (f", aborted at step `{r['aborted_at']}`" if r["aborted_at"] else "")
             + (f", because of step `{'`, `'.join(r['failed_steps_that_count'])}`" if r.get("failed_steps_that_count") else "")
             + (f", stopped on request after step `{r['stopped_after']}` (so not a full run)" if r.get("stopped_after") else "")
             + f". Sim time {r['sim_time_s']} s. Task author: {r.get('author')}.")
    L += ["", "Every number below is measured (robot sensors, simulator state or device APIs). "
          "LLM opinions are stored separately under judgements/."]
    if r.get("layout"):
        L += ["", "Layout for this seed: " + ", ".join(f"{k} {v}" for k, v in r["layout"].items()) + "."]
    if r.get("overrides"):
        L += ["", f"Step arguments overridden for this run: `{json.dumps(r['overrides'])}`"]
    L += ["", "## Final checks", ""]
    L.append("| check | pass | value | threshold | source |")
    L.append("| --- | --- | --- | --- | --- |")
    for c in r["final_checks"]:
        L.append(f"| {c['name']} | {_pf(c['passed'])} | {c['value']} | {c['threshold']} | {c['source']} |")
    notes = [f"- {c['name']}: {c['detail']}" for c in r["final_checks"] if c.get("detail")]
    if notes:
        L += [""] + notes
    L += ["", "## Steps", ""]
    for s in r["steps"]:
        L.append(f"### {s['id']} ({s['skill']}{', attempt ' + str(s['attempt']) if s['attempt'] > 1 else ''}): "
                 f"{'ok' if s['ok'] else 'FAILED ' + str(s['failure'])}")
        L.append(f"args `{json.dumps(s['args'])}`, {s['sim_s']} s sim")
        for c in s["checks"]:
            extra = f" ({c['detail']})" if c.get("detail") else ""
            L.append(f"- {_pf(c['passed'])} {c['name']} = {c['value']} (threshold {c['threshold']}, {c['source']}){extra}")
        if s.get("outputs", {}).get("traceback"):
            L.append("```\n" + s["outputs"]["traceback"] + "\n```")
        extra_out = {k: v for k, v in s.get("outputs", {}).items() if k not in ("traceback", "wall_s")}
        if extra_out:
            L.append("outputs: `" + json.dumps(extra_out, default=str)[:500] + "`")
        if s.get("contacts"):
            L.append("first contacts in this step (what touched what, at sim time): "
                     + "; ".join(f"{c['between'][0]} + {c['between'][1]} at {c['t']} s"
                                 + (f" (up to {c['peak_n']} N)" if c.get("peak_n") else "") for c in s["contacts"][:25])
                     + (" ..." if len(s["contacts"]) > 25 else ""))
        if s.get("effort"):
            L.append("arm motors at 90% of their limit or more in this step (largest share, total time): "
                     + "; ".join(f"{e['motor']} {round(e['peak_share'] * 100)}%, {e['seconds_near_limit']} s"
                                 for e in s["effort"][:8])
                     + (" ..." if len(s["effort"]) > 8 else ""))
        if s["frames"]:
            L.append("frames: " + ", ".join(s["frames"]))
        L.append("")
    L += ["## What the simulation fakes", ""] + [f"- {p}" for p in r["proxies"]]
    L += ["", "## Files", "", f"- traces plot: {r['files'].get('traces_png')}",
          f"- video: {r['files'].get('videos') or r['files'].get('video')}",
          "- raw traces: traces.npz; events: events.jsonl", ""]
    return "\n".join(L)


def _pf(v):
    return "PASS" if v is True else "FAIL" if v is False else "n/a"


JUDGE_PROMPT = """You are judging one simulated robot run. You get the measured report (checks from robot
sensors, simulator state and device APIs), a plot of the traces and key camera frames.

Judge whether the task really succeeded, step by step. Look at the images yourself: do not
just restate the checks. Where an image or trace contradicts a measured check, say so in
"disagreements" (measured checks can be too lenient or too strict). Suggest at most three
next trials, each a concrete change: step argument overrides (step id, argument name, new
value JSON-encoded), other seeds, or a change to a skill described in words. Say what
diagnostics were missing.

Reply with JSON only, matching this schema:
{schema}

Report:
{report}
"""


def judge_inputs(run_dir, max_frames=12):
    run_dir = Path(run_dir)
    report = (run_dir / "report.md").read_text()
    imgs = [run_dir / "traces.png"] if (run_dir / "traces.png").exists() else []
    frames = sorted((run_dir / "frames").glob("*.png"))
    # prefer the frames of failed steps, the inspections and the final frames
    data = json.loads((run_dir / "report.json").read_text())
    want = []
    for s in data["steps"]:
        if not s["ok"]:
            want += s["frames"]
    want += [f"frames/{p.name}" for p in frames if "inspect" in p.name or "final" in p.name]
    want += [f"frames/{p.name}" for p in frames if "overview" in p.name and "_end_" in p.name]
    seen, pick = set(), []
    for w in want:
        if w not in seen and (run_dir / w).exists():
            seen.add(w)
            pick.append(run_dir / w)
    return JUDGE_PROMPT.format(schema=json.dumps(JUDGEMENT_SCHEMA), report=report), imgs + pick[:max_frames]


def judge(run_dir, backend: str = "manual", model: str | None = None, judge_name: str | None = None) -> dict:
    from .llm import get_backend

    prompt, images = judge_inputs(run_dir)
    llm = get_backend(backend, model, **({"work_dir": run_dir} if backend == "manual" else {}))
    text = llm.complete(prompt, images=images, json_schema=JUDGEMENT_SCHEMA)
    j = _parse_json(text)
    j["_judge"] = {"backend": backend, "model": llm.model, "images": [str(p.name) for p in images]}
    save_judgement(run_dir, judge_name or f"{backend}", j)
    return j


def save_judgement(run_dir, name: str, j: dict) -> dict:
    """Check a judgement against JUDGEMENT_SCHEMA and store it under judgements/, next to
    (never inside) the measured report. Returns the comparison with the measured result."""
    errs = check_schema(j, JUDGEMENT_SCHEMA)
    if not 0 <= j.get("confidence", -1) <= 1:
        errs.append("$.confidence: must be between 0 and 1")
    if errs:
        raise ValueError("judgement does not match the schema: " + "; ".join(errs[:8]))
    d = Path(run_dir) / "judgements"
    d.mkdir(exist_ok=True)
    measured = json.loads((Path(run_dir) / "report.json").read_text())
    known = {s["id"] for s in measured["steps"]}
    failed = {s["id"] for s in measured["steps"] if not s["ok"]}
    flagged = {s["id"] for s in j["steps"] if s["assessment"] == "problem"}
    cmp = {
        "measured_success": measured["success"],
        "judge_says_success": j["verdict"] == "success",
        "agree_on_outcome": measured["success"] == (j["verdict"] == "success"),
        "steps_failed_by_checks_only": sorted(failed - flagged),
        "steps_flagged_by_judge_only": sorted((flagged & known) - failed),
        "unknown_step_ids": sorted({s["id"] for s in j["steps"]} - known),
    }
    j["_compare"] = cmp
    (d / f"{name}.json").write_text(json.dumps(j, indent=2))
    return cmp


def summarize(run_dirs) -> dict:
    """Pass counts per step and per final check over several runs, with each run's
    judgements beside its measured result. This is what to look at before promoting a
    task or skill, and what an LLM gets from the compare_runs tool."""
    runs, steps, finals = [], {}, {}
    for rd in run_dirs:
        rd = Path(rd)
        if not (rd / "report.json").exists():
            runs.append({"run": rd.name, "status": "no report (still running or crashed)"})
            continue
        r = json.loads((rd / "report.json").read_text())
        last = {}
        for s in r["steps"]:
            last[s["id"]] = s  # the last attempt of each step counts
        for sid, s in last.items():
            e = steps.setdefault(sid, {"skill": s["skill"], "ok": 0, "n": 0, "failures": []})
            e["n"] += 1
            e["ok"] += bool(s["ok"])
            if not s["ok"]:
                e["failures"].append(f"seed {r['seed']}: {s['failure']}")
        for c in r["final_checks"]:
            e = finals.setdefault(c["name"], {"ok": 0, "n": 0, "values": []})
            e["n"] += 1
            e["ok"] += bool(c["passed"])
            e["values"].append(c["value"])
        judgements = {}
        for jf in sorted((rd / "judgements").glob("*.json")) if (rd / "judgements").exists() else []:
            j = json.loads(jf.read_text())
            judgements[jf.stem] = {"verdict": j["verdict"], "confidence": j["confidence"],
                                   "agrees_with_checks": j["_compare"]["agree_on_outcome"],
                                   "disagreements": j["disagreements"]}
        runs.append({"run": rd.name, "seed": r["seed"], "measured_success": r["success"], "aborted_at": r["aborted_at"],
                     "sim_time_s": r["sim_time_s"], "judgements": judgements})
    done = [r for r in runs if "measured_success" in r]
    return {"task_runs": len(done), "measured_successes": sum(r["measured_success"] for r in done),
            "runs": runs, "steps": steps, "final_checks": finals}


def _parse_json(text: str) -> dict:
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e < 0:
        raise ValueError(f"the judge's reply holds no JSON object: {text[:200]!r}")
    return json.loads(text[s:e + 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="+")
    ap.add_argument("--judge", default="manual", help="claude-code | anthropic | local | manual")
    ap.add_argument("--model")
    ap.add_argument("--summary", action="store_true", help="summarize the given runs instead of judging one")
    a = ap.parse_args()
    if a.summary:
        print(json.dumps(summarize(a.run_dir), indent=2, default=str))
        return
    for rd in a.run_dir:
        print(json.dumps(judge(rd, a.judge, a.model), indent=2))


if __name__ == "__main__":
    main()
