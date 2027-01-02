"""Run chores with one thing at a time changed (faults.py), and count what still works.

    python sim/stress/sweep.py run --out outputs/stress.jsonl --chores covers load --faults grip=1.0,0.7,0.5 weight=2 --seeds 0 1 2 --jobs 4
    python sim/stress/sweep.py table outputs/stress.jsonl

Each line of the file is one run: which chore, what was changed, the layout, and each part of it (a dish, or a check) that worked
or not. Runs already in the file are skipped, so a sweep can be stopped and started again. The same layouts are used for every
value, and for none changed, so that they can be compared one to one. Another robot: run the same with HOMEBOT_OWN=1 and another --out.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = "tall_onepost"


def _rows(out):
    for line in out.splitlines():
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except ValueError:
                pass


def read_load(out):
    """Each dish by where it is at the end, after every dish has been tried and the racks are in."""
    parts, why, over = {}, {}, None
    for r in _rows(out):
        if "item" in r and "ok" in r:
            parts[r["item"]] = bool(r["ok"])
            if not r["ok"]:
                why[r["item"]] = f"{r.get('stage')}: {' | '.join(map(str, r.get('notes', [])))[-200:]}"
        elif "loaded" in r and "fails" in r:
            over = r
    if over is None:
        return {}, {}
    parts = {k: k not in over["fails"] for k in {**parts, **over["fails"]}}
    return parts, {k: f"{why.get(k, '')} at the end: {v}" for k, v in over["fails"].items()}


def read_unload(out):
    parts, why = {}, {}
    for r in _rows(out):
        if "type" in r and "shelf" in r:
            parts[r["type"]] = bool(r["counter"] and r["shelf"])
            if not parts[r["type"]]:
                why[r["type"]] = f"{r.get('stage')}: {' | '.join(map(str, r.get('notes', [])))[-200:]}"
    return parts, why


def read_trials(out):
    parts, why = {}, {}
    for r in _rows(out):
        if r.get("success") is not None and "type" in r:
            parts[r["type"]] = bool(r["success"])
            if not r["success"]:
                why[r["type"]] = f"{r.get('stage')}: {' | '.join(map(str, r.get('notes', [])))[-200:]}"
    return parts, why


def read_pass(out):
    """PASS of the final checks, and every step on the way done too. Nothing where the run didn't get to its end."""
    if not re.search(r"^\d+ (PASS|FAIL)\b", out, re.M):
        return {}, {}
    bad = [line[:300] for line in out.splitlines() if re.match(r"\d+ \w+ False\b|\d+ (right|left) (?!ok\b)", line)]
    ok = re.search(r"^\d+ PASS\b", out, re.M) and not bad
    bad += [line[:300] for line in out.splitlines() if (" False " in line or "FAIL" in line) and line[:300] not in bad]
    return {"run": bool(ok)}, {} if ok else {"run": " | ".join(bad)[:600]}


def read_dose(out):
    r = next(_rows(out), None)
    return ({"run": bool(r["ok"])}, {} if r["ok"] else {"run": json.dumps({k: v for k, v in r.items() if k not in ("robot", "washer", "looks")}, default=str)[-500:]}) if r else ({}, {})


def read_cycle(out):
    r = next(_rows(out), None)
    if r is None:
        return {}, {}
    ok = bool(r.get("success", r.get("ok", r.get("passed"))))
    return {"run": ok}, {} if ok else {"run": json.dumps(r, default=str)[-600:]}


def read_task(out):
    """Every step and every final check: a step that failed counts, also where the final checks passed."""
    m = re.search(r"^seed \d+: (SUCCESS|FAILED) \| (.*)$", out, re.M)
    if not m:
        return {}, {}
    bad = [w for w in m[2].split(" | ")[0].split() + m[2].split() if re.search(r"[:=]FAIL", w)]
    ok = m[1] == "SUCCESS" and not bad
    return {"run": ok}, {} if ok else {"run": " ".join(dict.fromkeys(bad))[:500] or "FAILED"}


def read_wet(out):
    m = re.search(r"^RESULT (.*)$", out, re.M)
    if not m:
        return {}, {}
    r = json.loads(m[1])
    return {"run": bool(r["ok"])}, {} if r["ok"] else {"run": json.dumps({k: r[k] for k in ("failed_steps", "why", "failed_checks")}, default=str)[:600]}


HAND, DL, DS = "sim/hand_washing/", "sim/dishwasher_loading/scripts/", "sim/design_study/"
TRIALS = [DL + "aharobot_trials.py", "--robot", R, "--dishwasher", "real", "--controller-wrist", "--cup-mode", "roll_over", "--item-jitter", "0.02",
          "--types", "fork", "table_knife", "spoon", "teaspoon", "dinner_plate", "side_plate", "mug", "glass", "--seeds", "{seed}", "--out", "{tmp}"]
BOWLS = [DL + "aharobot_trials.py", "--robot", R, "--dishwasher", "real", "--controller-wrist", "--bowl-mode", "roll_over", "--hand", "wide_flat_pads",
         "--item-jitter", "0.02", "--types", "bowl", "mug", "dinner_plate", "fork", "--seeds", "{seed}", "--out", "{tmp}"]  # the 18 cm hand
EYES = {"HOMEBOT_EYES": "1"}
TASKS = {"print_bed": ("clear_print_bed", ""), "light": ("turn_on_light", ""), "floor": ("clear_floor", ""), "litter": ("clean_litter_box", ""), "mop": ("mop_room", ""),
         "play": ("play_with_cat", ""), "dust": ("dust_room", ""), "dust_damp": ("dust_damp", "_tray"), "counters": ("wipe_counters", "_tray")}  # homebot tasks: name, and which robot
# name: (command after faults.py, environment, reader). "_cam": the robot goes by its cameras; else it is told where things are
CHORES = {
    "covers": ([HAND + "covers.py", "{seed}"], {}, read_pass),
    "covers_cam": ([HAND + "covers.py", "{seed}"], EYES, read_pass),
    "wash": ([HAND + "wash.py", "{seed}"], {}, read_pass),
    "wash_cam": ([HAND + "wash.py", "{seed}"], EYES, read_pass),
    "detergent": (["sim/detergent/dose.py", "--robot", R + "_tray", "--washer", "front", "--seeds", "{seed}"], {}, read_dose),
    "detergent_cam": (["sim/detergent/dose.py", "--robot", R + "_tray", "--washer", "front", "--eyes", "--seeds", "{seed}"], {}, read_dose),
    "load": (TRIALS, {}, read_trials),
    "load_cam": (TRIALS + ["--vision"], {}, read_trials),
    "bowl": (BOWLS, {}, read_trials),
    "unload": ([DS + "unload_onepost.py", "--robot", R, "--seeds", "{seed}"], {}, read_unload),
    "cycle": (["sim/dishwasher_cycle/run_cycle.py", "--robot", R, "--seeds", "{seed}"], {}, read_cycle),
    "door": (["sim/dishwasher_cycle/run_cycle.py", "--robot", R, "--empty", "--only", "open", "--seeds", "{seed}"], {}, read_cycle),
    "cycle_cam": (["sim/dishwasher_cycle/run_cycle.py", "--robot", R, "--camera", "--seeds", "{seed}"], {}, read_cycle),
    "cat_water": (["-m", "homebot.run", "refill_cat_water_and_food", "--candidates", "--robot", R, "--seeds", "{seed}", "--out", "{tmp}"], {}, read_task),
    "cat_water_cam": (["-m", "homebot.run", "refill_cat_water_and_food", "--candidates", "--robot", R, "--seeds", "{seed}", "--out", "{tmp}"], EYES, read_task),
    "wet_food": (["sim/cat_wet_food/try_runs.py", "--one", "{seed}"], {}, read_wet),
    "wet_food_cam": (["sim/cat_wet_food/try_runs.py", "--one", "{seed}"], EYES, read_wet),
    "full_load_cam": ([DL + "full_load.py", "--robot", R, "--hand", "wide_flat_pads", "--vision", "--localize", "--seeds", "{seed}"], {}, read_load),
    "full_load_pads": ([DL + "full_load.py", "--robot", R, "--hand", "flat_pads", "--stand", "bowl_white", "--handed", "--seeds", "{seed}"], {}, read_load),  # two stock hands with pads, bowls in a stand
    "full_load_pads_cam": ([DL + "full_load.py", "--robot", R, "--hand", "flat_pads", "--stand", "bowl_white", "--vision", "--localize", "--seeds", "{seed}"], {}, read_load),
    "full_load_stock": ([DL + "full_load.py", "--robot", R, "--hand", "stock", "--handed", "--seeds", "{seed}"], {}, read_load),  # two 12 cm hands; no bowls
    "full_unload": ([DS + "unload_full.py", "--robot", R, "--door", "--cutlery", "--seeds", "{seed}"], {}, read_unload),
    "full_load": ([DL + "full_load.py", "--robot", R, "--hand", "wide_flat_pads", "--handed", "--seeds", "{seed}"], {}, read_load),
}
for _name, (_task, _tray) in TASKS.items():
    _cmd = ["-m", "homebot.run", _task, "--candidates", "--robot", R + _tray, "--seeds", "{seed}", "--out", "{tmp}"]
    CHORES |= {_name: (_cmd, {"HOMEBOT_ROBOT": R + _tray}, read_task), f"{_name}_cam": (_cmd, {**EYES, "HOMEBOT_ROBOT": R + _tray}, read_task)}


def one(chore, fault, seed, tmp, limit):
    cmd, env, read = CHORES[chore]
    name = "_".join([chore, *(f"{k}{v}" for k, v in fault.items()), str(seed)])
    folder = tmp / name
    folder.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, str(ROOT / "sim/stress/faults.py"), json.dumps(fault), *(c.format(seed=seed, tmp=folder) for c in cmd)]
    t = time.time()
    with open(folder / "log", "w") as f:
        try:
            code = subprocess.run(argv, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1", "HOMEBOT_ROBOT": R, "STRESS_SEED": str(seed), **env}, stdout=f, stderr=subprocess.STDOUT, timeout=limit).returncode
        except subprocess.TimeoutExpired:
            code = "too long"
    out = (folder / "log").read_text(errors="replace")
    parts, why = read(out)
    return dict(chore=chore, fault=fault, seed=seed, parts=parts, why=why, wall_s=round(time.time() - t), **({} if parts else dict(crashed=code, end=out[-600:])))


def folders(chore, fault, seed):
    """The folder names a run may have: numbers as 1.0 or 1, and the finger force by its old name, which was for both fingers together."""
    old = {("squeeze" if k == "press" else k): (2 * v if k == "press" else v) for k, v in fault.items()}
    short = lambda v: int(v) if isinstance(v, float) and v.is_integer() else v  # noqa: E731
    return list(dict.fromkeys("_".join([chore, *(f"{k}{w(v)}" for k, v in f.items()), str(seed)]) for f in (fault, old) for w in (lambda v: v, short)))


def recount(files, tmp, partly=False):
    """Read the logs in tmp again with today's rules and correct the results in files. Says what changed.
    Changes nothing if a log is missing or has no result, unless partly is set."""
    new, missing = {}, []
    for f in files:
        rows = new[f] = [json.loads(line) for line in Path(f).read_text().splitlines() if line.strip()]
        for r in rows:
            if not r["parts"]:
                continue  # gave no result then either
            log = next((x for n in folders(r["chore"], r["fault"], r["seed"]) if (x := tmp / n / "log").exists()), None)
            parts, why = CHORES[r["chore"]][2](log.read_text(errors="replace")) if log else ({}, {})
            if not parts:
                missing.append(f"{f}: {r['chore']} {r['fault']} {r['seed']}: {'no result in ' + str(log) if log else 'no log'}")
            elif parts != r["parts"]:
                print(f"{f}: {r['chore']} {r['fault']} {r['seed']}: {r['parts']} -> {parts} {why}")
                r["parts"], r["why"] = parts, why
    if missing:
        print("\n".join(missing), file=sys.stderr)
        if not partly:
            sys.exit(f"ERROR: {len(missing)} of {sum(map(len, new.values()))} runs can't be recounted, listed above. Nothing was written; --partly corrects the others.")
        print(f"WARNING: {len(missing)} of {sum(map(len, new.values()))} runs were NOT recounted, listed above", file=sys.stderr)
    for f, rows in new.items():
        Path(f).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"recounted {sum(map(len, new.values())) - len(missing)} runs")


def key(r):
    return r["chore"], json.dumps(r["fault"], sort_keys=True), r["seed"]


def read(files):
    rows = [json.loads(line) for f in files for line in Path(f).read_text().splitlines() if line.strip()]
    for r in rows:  # older files: the motor's force, shared by two fingers
        if "squeeze" in r["fault"]:
            r["fault"]["press"] = r["fault"].pop("squeeze") / 2
    return rows


def value(v):
    try:
        return float(v)
    except ValueError:  # the name of a light
        return v


def table(rows):
    got = defaultdict(lambda: [0, 0, 0, 0])
    base = {(r["chore"], r["seed"]): r["parts"] for r in rows if not r["fault"]}
    for r in rows:
        g = got[r["chore"], json.dumps(r["fault"])]
        g[0] += sum(r["parts"].values())
        g[1] += len(r["parts"])
        g[3] += not r["parts"]
        b = base.get((r["chore"], r["seed"]))
        if b:
            g[2] += sum(b[p] and not r["parts"].get(p, True) for p in b)
    for (c, f), (ok, n, lost, crash) in sorted(got.items()):
        print(f"{c:16}{f:34}{ok:4} of {n:<4} newly failing: {lost}" + (f"  ({crash} gave no result)" if crash else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--chores", nargs="+", choices=list(CHORES), required=True)
    r.add_argument("--faults", nargs="*", default=[], help="name=value,value ...; several names in one run: name=value+name=value. Nothing changed is always run too")
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--limit", type=float, default=3600, help="s, for one run")
    r.add_argument("--tmp", default="/tmp/stress")
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    c = sub.add_parser("recount", help="read the logs of runs again with today's rules, and correct their results")
    c.add_argument("files", nargs="+")
    c.add_argument("--tmp", default="/tmp/stress")
    c.add_argument("--partly", action="store_true", help="go on where logs are missing")
    a = ap.parse_args()
    if a.do == "recount":
        return recount(a.files, Path(a.tmp), a.partly)
    if a.do == "table":
        return table(read(a.files))
    faults = [{}]
    for f in a.faults:
        if "+" in f:
            faults.append({k: value(v) for k, v in (x.split("=") for x in f.split("+"))})
        else:
            k, vs = f.split("=")
            faults += [{k: value(v)} for v in vs.split(",")]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {key(x) for x in read([out])} if out.exists() else set()
    todo = [(c, f, s) for s in a.seeds for f in faults for c in a.chores if (c, json.dumps(f, sort_keys=True), s) not in done]
    lock = threading.Lock()

    def go(job):
        r = one(*job, Path(a.tmp), a.limit)
        with lock, open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
            print(r["chore"], r["fault"], r["seed"], f"{sum(r['parts'].values())}/{len(r['parts'])}", f"{r['wall_s']} s", r["why"] or r.get("end", "")[-200:], flush=True)

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(go, todo))


if __name__ == "__main__":
    main()
