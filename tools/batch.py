#!/usr/bin/env python3
"""Run a chore on many layouts, and stop as soon as it's clear that it won't reach its target.

    python tools/batch.py --seeds 0-49 --target 0.9 --jobs 4 --out outputs/mugs -- python -m homebot.run wipe_counters --seeds {seed}
    python tools/batch.py --seeds 0-49 --target 0.9 --ok '"ok": true' --out outputs/cycle -- python sim/dishwasher_cycle/run_cycle.py --robot tall_onepost --seeds {seed}
    python tools/batch.py --seeds 0-49 --out outputs/cycle --report                     # the table again

It runs 3 layouts, then up to 10, then the rest. After each of these it stops if the target can't be reached any more, or if this many failures
would happen less than 1 time in 100 to a chore that does reach it. Layouts not run are counted in the result: "4 of 10 passed, 40 not run".
Options that are compared get the same seeds, and the same order.

A run passes if its command ends with 0 and, with --ok, prints something that matches. It fails all the same if a step of it failed, or crashed, and nothing
later made up for that (failures.unrecovered), if the robot touched itself, if the log has an exception in it, or, without --ok, if the program noted any failure.
--recount goes by these rules again over the runs in --out, without running anything. {out} in the command is a folder of the run's own. Failures are
grouped by what the program noted (robot/aharobot/failures.py): the first failed check, the step, and the parts involved. For looking at by eye it
names one or two runs of every group, every run that gave no reason, and a few that passed.

It then draws a short clip of one or two failures of each group (failure_clips.py) and writes one page with the groups, their clips and the tally of all
batches so far: OUT/index.html, which needs no other file. A copy goes to the project's shared folder ($HOMEBOT_SHARED, or /mnt/project-files if there is one)
as failures_NAME.html. The saved motion of every failure stays in OUT, so that any of them can be drawn later. The numbers, without pictures, go to
docs/new_tasks/failures/DATE-NAME.json, to be committed: one file per batch, so that threads don't get in each other's way.

    python tools/batch.py --tally          # which failures are common, over all batches
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "robot/aharobot"))
import failures  # noqa: E402

TALLY = Path(os.environ.get("HOMEBOT_TALLY", ROOT / "docs/new_tasks/failures"))
SHARED = Path(os.environ.get("HOMEBOT_SHARED", "/mnt/project-files"))
FIRST = (3, 10)
DOUBT = 0.01


def seeds_of(text):
    out = []
    for part in text.replace(",", " ").split():
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def hopeless(failed, done, total, target):
    """Why the target won't be reached, or None."""
    if total - failed < target * total - 1e-9:
        return f"{failed} failures: {target:.0%} of {total} can't be reached any more"
    chance = sum(math.comb(done, k) * (1 - target) ** k * target ** (done - k) for k in range(failed, done + 1))
    if chance < DOUBT:
        return f"{failed} of {done} failed: a chore that passes {target:.0%} would do that less than 1 time in {1 / DOUBT:.0f}"
    return None


def run(cmd, seed, out, ok, limit):
    folder = out / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    why = folder / "failures.jsonl"
    for old in [why, folder / "too_long", *folder.glob("motion_*")]:  # of an earlier batch of the same name
        old.unlink(missing_ok=True)
    t = time.time()
    with open(folder / "log", "w") as f:
        p = subprocess.Popen([c.replace("{seed}", str(seed)).replace("{out}", str(folder)) for c in cmd], stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, "HOMEBOT_FAIL_LOG": str(why)}, start_new_session=True)
        try:
            code = p.wait(limit)
        except subprocess.TimeoutExpired:
            (folder / "too_long").touch()  # tells failures.py why
            os.killpg(p.pid, signal.SIGTERM)  # only what this run started. It gets a moment to save its motion
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            code = "too long"
    return dict(seed=seed, exit=code, wall_s=round(time.time() - t), **verdict(folder, code, ok))


def steps_of(folder, text):
    """The steps of a homebot run, or of a script that prints them like one: [{"id", "ok", "failure"}], and which make up for which."""
    for f in sorted(folder.rglob("report.json")):
        r = json.loads(f.read_text())
        if isinstance(r, dict) and r.get("steps") and "final_checks" in r:
            task = f.parent / "task.json"
            now = ROOT / "homebot/tasks" / f"{r.get('task')}.json"  # a run from before tasks could say "recovers"
            plans = [json.loads(t.read_text()).get("steps", []) for t in (now, task) if t.exists()]
            return r["steps"], {s["id"]: s["recovers"] for plan in plans for s in plan if s.get("recovers")}
    if line := re.search(r"^seed \d+: (?:SUCCESS|FAILED) \| ([^|]*)\|", text, re.M):  # homebot.run without {out}
        return [dict(id=a, ok=b == "ok", failure=None) for a, b in re.findall(r"(\S+):(ok|FAIL)\b", line[1])], {}
    return [dict(id=a, ok=b == "True", failure=c) for a, b, c in re.findall(r"^([\w.]+) (True|False) (.*?) [\d.]+ s simulated", text, re.M)], {}


def verdict(folder, code, ok):
    """Whether a run passed, and if not, why: by how it ended, and by what is in its folder."""
    text, why = (folder / "log").read_text(errors="replace"), folder / "failures.jsonl"
    notes = [json.loads(x) for x in why.read_text().splitlines()] if why.exists() else []
    passed = code == 0 and (not ok or bool(re.search(ok, text)))
    found = []
    for s in failures.unrecovered(*steps_of(folder, text)):
        found.append(dict(check="exception" if str(s["failure"]).startswith("exception") else "step_failed", step=s["id"], parts=[], why=s["failure"], detail=str(s["failure"] or "")))
    # the last line of a traceback says what it was. A pool of workers that is ended shows SystemExit, and nothing is wrong,
    # either, nor one that Python ignored while it was closing down
    for what in re.findall(r"^Traceback \(most recent call last\):\n(?:[ \t].*\n|\n)*(\S.*)", re.sub(r"^Exception ignored .*\nTraceback.*", "", text, flags=re.M), re.M):
        if not what.startswith(("SystemExit", "KeyboardInterrupt")):
            found.append(dict(check="exception", step=None, parts=[], why=what[:200], detail=what[:200]))
    if found or any(n["check"] == "no_self_contact" for n in notes) or notes and not ok:
        passed = False
    return dict(passed=passed, why=None if passed else (notes + found + [None])[0], more=[] if passed else (notes + found)[1:])


def recount(rows, out, ok):
    """The same runs by today's rules. Returns the rows, and the seeds that no longer count as passed."""
    new = [{**r, **verdict(out / f"seed_{r['seed']}", r["exit"], ok)} for r in rows]
    return new, [r["seed"] for r, was in zip(new, rows) if was["passed"] and not r["passed"]]


def groups(rows):
    out = defaultdict(list)
    for r in rows:
        if not r["passed"]:
            w = r["why"]
            out[(w["check"], w.get("step") or "", " + ".join(w.get("parts", []))) if w else ("no reason noted", f"exit {r['exit']}", "")].append(r["seed"])
    return sorted(out.items(), key=lambda x: -len(x[1]))


def look_at(rows, seed=0):
    """Which runs to look at by eye: (seed, why)."""
    out, rng = [], random.Random(seed)
    gs = groups(rows)
    for (check, step, _), seeds in gs:
        out += [(s, "no reason noted" if check == "no reason noted" else f"failed: {check}{', ' + step if step else ''}") for s in (seeds if check == "no reason noted" else seeds[:2])]
    good = [r["seed"] for r in rows if r["passed"]]
    pick = good if len(good) <= 5 else good[:2] + sorted(rng.sample(good[2:], 2))
    return out + [(s, "passed") for s in pick]


def report(rows, asked, stopped):
    good = sum(r["passed"] for r in rows)
    lines = [f"**{good} of {len(rows)} passed" + (f", {asked - len(rows)} of {asked} not run" if asked > len(rows) else "") + "**" + (f" ({stopped})" if stopped else "")]
    gs = groups(rows)
    if gs:
        lines += ["", "| First failed check | Step | Parts | Runs | Seeds |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {c} | {s} | {p} | {len(x)} | {' '.join(map(str, x[:12]))}{' ...' if len(x) > 12 else ''} |" for (c, s, p), x in gs]
    if not good and len(gs) == 1 and len(rows) > 1:
        lines += ["", "Every run failed the same way. Look at one first: the test itself may be wrong."]
    lines += ["", "Look at by eye: " + "; ".join(f"seed {s} ({w})" for s, w in look_at(rows))]
    return "\n".join(lines)


def clips(rows, out, each=2):
    """Draw one or two failures of every group: {seed: file or why there is none}."""
    import failure_clips

    done = {}
    for (check, _, _), seeds in groups(rows):
        for s in seeds[:each]:
            run = out / f"seed_{s}"
            if not (notes := failure_clips.rows_of(run)):
                done[s] = "no reason noted, so nothing to aim at: see the log"
                continue
            try:
                done[s] = failure_clips.clip(run, notes[0], run / "failure.mp4") or "no motion was saved"
            except Exception as e:  # one that can't be drawn shouldn't cost the others
                done[s] = f"could not be drawn: {type(e).__name__}: {e}"
    return done


def tally():
    """Failures over all batches that were logged: rows of (check, parts, runs, tasks, last date), most common first."""
    out = defaultdict(lambda: [0, set(), ""])
    for f in sorted(TALLY.glob("*.json")):
        b = json.loads(f.read_text())
        for g in b["groups"]:
            x = out[g["check"], g["parts"]]
            x[0] += g["runs"]
            x[1].add(b["name"])
            x[2] = max(x[2], b["date"])
    return sorted(((c, p, n, sorted(t), d) for (c, p), (n, t, d) in out.items()), key=lambda r: -r[2])


def tally_text():
    return "\n".join(["| First failed check | Parts | Runs | Batches | Last seen |", "| --- | --- | --- | --- | --- |",
                      *(f"| {c} | {p} | {n} | {', '.join(t)} | {d} |" for c, p, n, t, d in tally())])


def keep_numbers(name, rows, asked, stopped, target):
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    date = time.strftime("%Y-%m-%d")
    TALLY.mkdir(parents=True, exist_ok=True)
    f = TALLY / f"{date}-{name}.json"
    f.write_text(json.dumps(dict(name=name, date=date, at=time.strftime("%Y-%m-%d %H:%M %z"), commit=commit, target=target, asked=asked, ran=len(rows), passed=sum(r["passed"] for r in rows), stopped_early=stopped, page=f"failures_{name}.html",
                                 groups=[dict(check=c, step=s, parts=p, runs=len(x), seeds=x) for (c, s, p), x in groups(rows)]), indent=1) + "\n")
    return f


def about(row):
    """What else the program noted about a failure, for under its clip."""
    n = row["why"] or {}
    return html.escape("".join([f", at {n['at_s']} s" if n.get("at_s") is not None else "", f". {n['detail'][:1].upper()}{n['detail'][1:]}" if n.get("detail") else "",
                                f". Failed after that: {', '.join(n['then'])}" if n.get("then") else ""]))


def page(name, rows, asked, stopped, drawn):
    """One HTML file with everything in it."""
    e = html.escape
    good = sum(r["passed"] for r in rows)
    out = [f"<!DOCTYPE html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Failures: {e(name)}</title>",
           "<style>body{font:16px/1.45 system-ui,sans-serif;max-width:1000px;margin:1.5rem auto;padding:0 1rem;color:#1c1c1c;background:#fff}h2{margin-top:2rem;border-top:1px solid #ccc;padding-top:1rem}"
           ".clips{display:flex;flex-wrap:wrap;gap:1rem}figure{margin:0;flex:1 1 320px;max-width:480px}video{width:100%;background:#000}figcaption,.small{font-size:.875rem;color:#555}"
           ".scroll{overflow-x:auto}table{border-collapse:collapse}td,th{text-align:left;padding:.3rem .8rem .3rem 0;border-bottom:1px solid #ddd;vertical-align:top}</style>",
           f"<h1>{e(name)}: {good} of {len(rows)} passed</h1><p class=small>{time.strftime('%Y-%m-%d %H:%M %Z')}."
           + (f" {asked - len(rows)} of {asked} layouts not run: {e(stopped or '')}." if asked > len(rows) else "") + "</p>"]
    for (c, s, p), seeds in groups(rows):
        out.append(f"<h2>{len(seeds)} &times; {e(c)}</h2><p>{e(' during ' + s if s else '').strip().capitalize()}{'. ' if s else ''}{'Parts: ' + e(p) + '. ' if p else ''}Seeds {' '.join(map(str, seeds))}.</p><div class=clips>")
        for x in seeds:
            if x in drawn:
                got = drawn[x]
                out.append("<figure>" + (f"<video controls loop muted playsinline src='data:video/mp4;base64,{base64.b64encode(got.read_bytes()).decode()}'></video>" if isinstance(got, Path) else f"<p>{e(got)}</p>")
                           + f"<figcaption>Seed {x}{about(next(r for r in rows if r['seed'] == x))}</figcaption></figure>")
        out.append("</div>")
    rows_ = "".join(f"<tr><td>{e(c)}<td>{e(p)}<td>{n}<td>{e(', '.join(t))}<td>{d}" for c, p, n, t, d in tally())
    out.append(f"<h2>All batches so far</h2><div class=scroll><table><tr><th>First failed check<th>Parts<th>Runs<th>Batches<th>Last seen{rows_}</table></div>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0-2", help="such as 0-49 or 1,5,9")
    ap.add_argument("--target", type=float, default=0.9, help="share that has to pass")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--ok", help="a pattern that the output of a run that passed matches")
    ap.add_argument("--limit", type=float, default=3600, help="seconds for one run")
    ap.add_argument("--all", action="store_true", help="don't stop early")
    ap.add_argument("--out", type=Path, help="folder for the logs, the motion and the page; its name is the batch's")
    ap.add_argument("--no-clips", action="store_true")
    ap.add_argument("--no-log", action="store_true", help="don't write the numbers into docs/new_tasks/failures: for trying things out")
    ap.add_argument("--tally", action="store_true", help="only print the failures of all batches")
    ap.add_argument("--recount", action="store_true", help="go over the runs in --out again by today's rules for what counts as passed. Give the same --ok")
    ap.add_argument("--report", action="store_true", help="only print the table of a batch that was run before")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.tally:
        return print(tally_text())
    if not a.out:
        ap.error("give --out")
    seeds, log = seeds_of(a.seeds), a.out / "batch.json"
    if a.report:
        got = json.loads(log.read_text())
        return print(report(got["rows"], got["asked"], got["stopped"]))
    if a.recount:
        got = json.loads(log.read_text())
        rows, lost = recount(got["rows"], a.out, a.ok)
        print(f"{a.out.name}: {sum(r['passed'] for r in got['rows'])} of {len(rows)} counted as passed, {sum(r['passed'] for r in rows)} by today's rules")
        blind = [r["seed"] for r in rows if not steps_of(a.out / f"seed_{r['seed']}", (a.out / f"seed_{r['seed']}/log").read_text(errors="replace"))[0]]
        if blind:
            print(f"  No steps found in the logs of seeds {blind}: a step that failed there can't be seen, so check these in another way")
        for r in rows:
            if r["seed"] in lost:
                print(f"  seed {r['seed']}: {r['why']['check']}, {r['why'].get('step')}: {r['why'].get('detail') or ''}")
        return None
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or "{seed}" not in " ".join(cmd):
        ap.error("give a command with {seed} in it, after --")
    a.out.mkdir(parents=True, exist_ok=True)
    rows, stopped = [], None
    for upto in (*(n for n in FIRST if n < len(seeds)), len(seeds)):
        with ThreadPoolExecutor(a.jobs) as pool:
            for r in pool.map(lambda s: run(cmd, s, a.out, a.ok, a.limit), seeds[len(rows):upto]):
                rows.append(r)
                print(f"seed {r['seed']}: {'passed' if r['passed'] else 'FAILED'} in {r['wall_s']} s", flush=True)
        stopped = None if a.all or upto == len(seeds) else hopeless(sum(not r["passed"] for r in rows), len(rows), len(seeds), a.target)
        log.write_text(json.dumps(dict(asked=len(seeds), target=a.target, stopped=stopped, command=cmd, rows=rows), indent=1))
        if stopped:
            break
    print("\n" + report(rows, len(seeds), stopped))
    if not a.no_log:
        print("numbers:", keep_numbers(a.out.name, rows, len(seeds), stopped, a.target))
    text = page(a.out.name, rows, len(seeds), stopped, {} if a.no_clips else clips(rows, a.out))
    if not SHARED.is_dir() and not a.no_log:
        print(f"NOT copied to the shared folder, since there is no {SHARED} here. Copy the page below there by hand as failures_{a.out.name}.html, or set $HOMEBOT_SHARED")
    for f in [a.out / "index.html"] + ([SHARED / f"failures_{a.out.name}.html"] if SHARED.is_dir() and not a.no_log else []):
        f.write_text(text)
        print("page:", f)
    good = sum(r["passed"] for r in rows)
    raise SystemExit(0 if not stopped and good >= a.target * len(seeds) - 1e-9 else 1)


if __name__ == "__main__":
    main()
