#!/usr/bin/env python3
"""Log what developing a new task costs: wall time by step, CPU-hours, GPU-hours, and the language model's tokens and turns.

    python tools/devlog.py start --task wash_windows --at 2027-01-02T10:00Z --prompt request.txt   # when the user asked, and with which words
    python tools/devlog.py step --task wash_windows exact                          # a big step starts (and the last one ends)
    python tools/devlog.py mark --task wash_windows prototype                      # a moment: prototype, all_pass, done
    python tools/devlog.py step --task wash_windows wait:user                      # waiting is a step too: wait:user, wait:gpu
    python tools/devlog.py run  --task wash_windows -- python -m homebot.run wash_windows --seeds 0 1
    python tools/devlog.py llm  --task wash_windows --transcript ~/.claude/projects/X/SESSION.jsonl   # where the transcript is on disk
    python tools/devlog.py llm  --task wash_windows --result result.json           # elsewhere: a session's newest "result" event
    python tools/devlog.py work                                                    # sort this session's model work by task, activity and subject. In a terminal, step and mark do it too
    python tools/devlog.py tasks                                                   # the names in use
    python tools/devlog.py report wash_windows
    python tools/devlog.py transcript SESSION.jsonl OUT_DIR                        # a copy with keys and personal details taken out

Records go to docs/new_tasks/dev_time/TASK/WRITER.jsonl, one file per session or machine, so that two never write the same file. They hold
numbers and labels only, never a command's arguments. Needs nothing but Python. How to use it, and what it can't see:
docs/new_tasks/new_task_dev-time_benchmarking.md
"""

from __future__ import annotations

import argparse
import getpass
import gzip
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = Path(os.environ.get("DEVLOG_DIR", ROOT / "docs/new_tasks/dev_time"))
TOKENS = ("input", "cache_write", "cache_read", "output", "thinking")  # thinking is part of output
MARKS = ("prototype", "all_pass", "done")
STAGES = ("feasible", "exact", "varied", "camera", "stress")  # as in docs/new_tasks/developing_a_new_task.md
GUIDE = ROOT / "docs/new_tasks/developing_a_new_task.md"


def now():
    return time.time()


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def unix(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def session():
    """The session's id as in its claude.ai link, or the local session's id, or None."""
    remote = os.environ.get("CLAUDE_CODE_REMOTE_SESSION_ID", "")
    return remote.replace("cse_", "session_") or os.environ.get("CLAUDE_CODE_SESSION_ID") or None


def machine():
    return os.environ.get("DEVLOG_HOST") or ("cloud" if os.environ.get("CLAUDE_CODE_REMOTE") else socket.gethostname())


def log_file(task):
    if not re.fullmatch(r"[\w-]+", task):
        sys.exit(f"task name {task!r}: letters, digits, _ and - only")
    writer = (session() or getpass.getuser()).replace("session_", "")[-12:]
    return LOGS / task / f"{machine()}-{writer}.jsonl"


def write(task, kind, t=None, **more):
    f = log_file(task)
    f.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(t=iso(now() if t is None else t), kind=kind, session=session(), **more)
    with open(f, "a") as out:  # one short write, so runs side by side don't mix their lines
        out.write(json.dumps(rec) + "\n")
    return rec


def read(task):
    recs = []
    for f in sorted((LOGS / task).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs.append({**r, "at": unix(r["t"]), "file": f.name})
    return sorted(recs, key=lambda r: r["at"])


def current_step(task):
    """The step this session is in, else the newest one of any session."""
    steps = [r for r in read(task) if r["kind"] == "step"]
    mine = [r for r in steps if r["session"] == session()]
    return (mine or steps or [{"name": None}])[-1]["name"]


def names():
    """{task: its log files} here and on main, as far as the network lets us look."""
    got = defaultdict(set)
    for f in LOGS.glob("*/*.jsonl"):
        got[f.parent.name].add(f.name)
    if LOGS.is_relative_to(ROOT):
        git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True, timeout=30, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).stdout
        try:
            git("fetch", "-q", "origin", "main")
            for p in git("ls-tree", "-r", "--name-only", "origin/main", str(LOGS.relative_to(ROOT)) + "/").splitlines():
                if len(Path(p).relative_to(LOGS.relative_to(ROOT)).parts) == 2:
                    got[Path(p).parent.name].add(Path(p).name)
        except (OSError, subprocess.TimeoutExpired):
            print("devlog: couldn't look on main for names in use", file=sys.stderr)
    return got


def start(a):
    """The request's time, and what the session began with. The request's own words stay out: only their fingerprint is kept."""
    at = unix(a.at) if a.at else None
    own, same = log_file(a.task).name, lambda s: s.lower().replace("-", "_")
    used = {t: f for t, f in names().items() if same(t) == same(a.task) and f - {own}}
    if used and not (a.join and a.task in used):
        sys.exit(f"the name {next(iter(used))} is taken. For a new task choose another (devlog.py tasks lists them). To work on that same task, add --join --task {next(iter(used))}")
    if a.join and not used:
        sys.exit(f"there is no task {a.task} to join; there are: {', '.join(sorted(names()))}")
    version = re.search(r"\*\*Version ([\w.-]+)", GUIDE.read_text()) if GUIDE.exists() else None
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    write(a.task, "mark", at, name="asked")
    write(a.task, "setup", guide="none" if a.no_guide else version and version[1], commit=commit, machine=machine(), cores=cores(), threads=os.cpu_count(),
          effort=os.environ.get("CLAUDE_EFFORT"), prompt_sha256=hashlib.sha256(Path(a.prompt).read_bytes()).hexdigest() if a.prompt else None)


# ---- a command's CPU and GPU time

def family(root):
    """The process ids of a command and everything it started."""
    kids = defaultdict(list)
    for line in subprocess.run(["ps", "-e", "-o", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines():
        pid, parent = map(int, line.split())
        kids[parent].append(pid)
    out, todo = set(), [root]
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo += kids[p]
    return out


def gpu_use(pids):
    """(one of these processes has the GPU open, its share of the GPU's time in percent or None if not shown, whether that is an estimate),
    or None without an NVIDIA GPU. Work that goes through NVIDIA's sharing service (MPS) is booked on the service, and its clients, of type
    M+C, show "-": each is then taken to have an equal part of it. Programs that only draw show "-" too, and nothing says how much they used."""
    try:
        r = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode:
        return None
    rows = [w for w in map(str.split, r.stdout.splitlines()) if len(w) > 3 and w[0].isdigit() and w[1].isdigit()]
    num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None
    mine = [w for w in rows if int(w[1]) in pids]
    shown = [num(w[3]) for w in mine if num(w[3]) is not None]
    share, guess = sum(shown) if shown else None, False
    for gpu in {w[0] for w in mine if w[2].startswith("M") and num(w[3]) is None}:
        service = [num(w[3]) or 0.0 for w in rows if w[0] == gpu and w[-1].startswith("nvidia-cuda-mps")]
        if service:
            clients = [w for w in rows if w[0] == gpu and w[2].startswith("M")]
            share, guess = (share or 0.0) + sum(service) * sum(w in mine for w in clients) / len(clients), True
    return bool(mine), None if share is None else min(share, 100.0), guess


def cores():
    """Real cores, where the machine says so: os.cpu_count() counts threads, often two per core."""
    try:
        ids = {tuple(re.findall(r"^(?:physical id|core id)\s*:\s*(\d+)", part, re.M)) for part in Path("/proc/cpuinfo").read_text().split("\n\n")}
    except OSError:
        return None
    return len({i for i in ids if len(i) == 2}) or None


def label_of(cmd):
    """The script or module, without arguments: those may hold paths or keys, and the log is public."""
    for i, w in enumerate(cmd):
        if w == "-m" and i + 1 < len(cmd):
            return cmd[i + 1]
        if w.endswith((".py", ".sh")):
            return Path(w).name
    return Path(cmd[0]).name


def run(a):
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        sys.exit("nothing to run: devlog.py run --task TASK -- COMMAND")
    if os.environ.get("DEVLOG_RUN"):  # inside a run that is logged already: don't count it twice
        os.execvp(cmd[0], cmd)
    t0 = now()
    ident = f"{int(t0 * 1000):x}-{os.getpid()}"
    step = a.step or current_step(a.task)
    write(a.task, "run_start", t0, id=ident, step=step, label=a.label or label_of(cmd), machine=machine(), cores=cores(), threads=os.cpu_count(), load=round(os.getloadavg()[0], 1))
    try:
        p = subprocess.Popen(cmd, env={**os.environ, "DEVLOG_RUN": ident})
    except OSError as e:
        write(a.task, "run_end", id=ident, step=step, wall_s=0, cpu_s=0, exit=127)
        sys.exit(f"{cmd[0]}: {e.strerror}")
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda n, _: p.send_signal(n))
    gpu = dict(held=0.0, busy=0.0, seen=False, known=False, guess=False)
    over = threading.Event()

    def watch():
        last = t0
        while True:
            use = gpu_use(family(p.pid))
            if use is None:
                return
            t = now()
            gpu["seen"] = True
            gpu["held"] += (t - last) * use[0]
            gpu["busy"] += (t - last) * (use[1] or 0.0) / 100
            gpu["known"] |= use[1] is not None  # an idle program shows "-" now and then; one that never shows a number is unknown, not idle
            gpu["guess"] |= use[2]
            last = t
            if over.wait(a.every):
                return

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    _, status, used = os.wait4(p.pid, 0)
    t1 = now()
    over.set()
    w.join(5)
    code = os.waitstatus_to_exitcode(status)
    more = dict(gpu_held_s=round(gpu["held"], 1)) if gpu["seen"] else {}
    if gpu["known"] or gpu["seen"] and not gpu["held"]:
        more["gpu_busy_s"] = round(gpu["busy"], 1)
    if gpu["guess"]:
        more["gpu_busy_estimated"] = True
    write(a.task, "run_end", t1, id=ident, step=step, wall_s=round(t1 - t0, 1), cpu_s=round(used.ru_utime + used.ru_stime, 1), exit=code, **more)
    sys.exit(code if code >= 0 else 128 - code)


# ---- the language model

def from_result(event):
    """Totals of a session so far, from a "result" event (or the JSON that `claude -p --output-format json` prints)."""
    def find(d):
        if isinstance(d, dict):
            if "modelUsage" in d:
                return d
            d = list(d.values())
        if isinstance(d, list):
            for x in reversed(d):  # the newest is last
                got = find(x)
                if got:
                    return got
        return None

    r = find(event)
    if r is None:
        sys.exit("no modelUsage in that: give a whole result event")
    names = dict(input="inputTokens", cache_write="cacheCreationInputTokens", cache_read="cacheReadInputTokens", output="outputTokens", thinking="thinkingTokens")
    models = {m: {k: u.get(v, 0) for k, v in names.items()} for m, u in r["modelUsage"].items()}
    return dict(models=models, usd_list_price=round(r.get("total_cost_usd", 0), 2), **(dict(api_s=round(r["duration_api_ms"] / 1000)) if r.get("duration_api_ms") else {}))


def from_transcript(path, until=None):
    """The same totals from a transcript on disk, with its subagents' (SESSION/subagents/*.jsonl)."""
    path = Path(path).expanduser()
    models, calls, prompts, agents = {}, {}, 0, 0
    for f in [path, *sorted(path.with_suffix("").glob("subagents/**/*.jsonl"))]:
        agents += f != path
        for line in f.read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if until and d.get("timestamp") and unix(d["timestamp"]) > until:
                continue
            m = d.get("message") or {}
            if d.get("type") == "assistant" and m.get("usage") and m.get("model") != "<synthetic>":
                u = m["usage"]  # a reply is written in several lines with the same id: count it once, at its largest
                new = [u.get("input_tokens") or 0, u.get("cache_creation_input_tokens") or 0, u.get("cache_read_input_tokens") or 0, u.get("output_tokens") or 0,
                       (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0]
                key = m.get("id") or d.get("uuid")
                calls[key] = (m["model"], [max(x, y) for x, y in zip(new, calls.get(key, (0, [0] * 5))[1])])
            elif d.get("type") == "user" and f == path and not d.get("isMeta") and not d.get("isSidechain"):
                c = m.get("content")
                prompts += isinstance(c, str) or any(isinstance(x, dict) and x.get("type") == "text" for x in c or [])
    for model, u in calls.values():
        t = models.setdefault(model, dict.fromkeys(TOKENS, 0))
        for k, v in zip(TOKENS, u):
            t[k] += v
    return dict(models=models, turns=len(calls), prompts=prompts, subagents=agents)


def llm(a):
    at = unix(a.at) if a.at else None
    if a.transcript:
        got = from_transcript(a.transcript, at)
    else:
        got = from_result(json.load(sys.stdin if a.result == "-" else open(a.result)))
    for k in ("turns", "prompts", "new_turns"):
        if getattr(a, k) is not None:
            got[k] = getattr(a, k)
    who = a.session or (Path(a.transcript).stem if a.transcript else session())
    write(a.task, "llm", at, of=who, effort=a.effort or os.environ.get("CLAUDE_EFFORT"), agent=os.environ.get("AI_AGENT"), baseline=a.baseline, **got)
    print(json.dumps(got))


# ---- what kind of work the model did

def work(a, quiet=False):
    """Sort a session's work by activity and subject, and log it under the tasks it was for. Written anew each time, so it can be run again as the session goes on."""
    import work_kinds as W

    if a.score:
        for name, r in W.score(a.score).items():
            print(f"{name}: {r['agree']} of {r['of']} agree" + "".join(f"\n  {n} x {k}" for k, n in r["wrong"].items()))
        return
    own = not (a.transcript or a.events)
    a.transcript = a.transcript or own and own_transcript()
    a.events = a.events or own and not a.transcript and own_events()
    if not (a.transcript or a.events):
        sys.exit("This session's transcript isn't on disk. In the cloud, call the list_events tool on the session itself first, as in docs/new_tasks/new_task_dev-time_benchmarking.md#cloud-sessions. "
                 "Else give --transcript FILE or --events FOLDER")
    replies, info = W.from_transcript(a.transcript) if a.transcript else W.from_events(a.events, a.model)
    older = info.pop("before_id", None)
    if older:
        print(f"these events don't go back to the session's start. If its tasks began earlier, call list_events again with before_id {older}, then this again")
    if info.get("lost"):
        print(f"{info['lost']} replies are missing between the saved events: page back from the newest ones without leaving any out")
    if not replies:
        sys.exit("no replies of the model in there")
    if not any(r.model for r in replies):
        sys.exit("the events don't name the model: give --model, as get_session shows it")
    for r in replies:
        r.effort = r.effort or a.effort or (os.environ.get("CLAUDE_EFFORT") if a.events else None)
    who = a.session or (Path(a.transcript).stem if a.transcript and not own else session()) or "session"
    if not a.sheet:
        mine = {who, session()} if own or who == os.environ.get("CLAUDE_CODE_SESSION_ID") else {who}
        records, asked = tasks_of(mine)
        if a.whole or a.task and not records:
            for r in replies:
                r.task = a.task
        elif not records:
            sys.exit("this session has logged no step, so nothing says which task it was for: log one, or give --task")
        else:
            W.divide(replies, records, asked)
    fixes = W.label(replies)
    if a.ask:
        info["asked"], spent = W.ask(replies, a.ask, a.max_usd, scrub)
        print(f"{a.ask} labelled {info['asked']} replies for ${spent:.4f}")
    if a.sheet:
        if in_git(Path(a.sheet).resolve()):
            sys.exit(f"{a.sheet} is inside a git repository. The sheet quotes commands: give a place outside.")
        W.sheet(replies, a.sheet, a.sample, scrub)
        return print(f"label columns C and D of {a.sheet} by hand, then: devlog.py work --score {a.sheet}")
    found = dict.fromkeys(r.task for r in replies if r.task)
    if a.task and a.task not in found:
        sys.exit(f"this session logged no work on {a.task}, only on {', '.join(found) or 'nothing'}. --whole books all of it there anyway")
    recs, user = W.stretches(replies)
    for task in [a.task] if a.task else found:
        part = [r for r in replies if r.task == task]
        of = [{k: v for k, v in r.items() if k != "task"} for r in recs if r["task"] == task]
        fixed = [x for x in fixes if x["task"] == task]
        about = dict(info, user_s=round(user[task]), unpriced=sum(r.pop("unpriced") for r in of))
        if len(part) < len(replies):  # the session's own counter knows nothing of tasks
            about = {k: v for k, v in about.items() if k not in ("counter_usd", "same_time_usd")}
            about.update(part_of_session=True, **(dict(guessed=sum(r.guessed for r in part)) if "guessed" in info else {}))
        f = log_file(task).parent / "work" / f"{re.sub(r'[^A-Za-z0-9]', '', who)[-12:]}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for kind, rows in (("session", [dict(at=part[0].start, of=who, **about)]), ("work", of), ("fix", [dict(at=x["first"], **{k: x[k] for k in ("name", "subject", "tries", "passed")}, usd=round(x["usd"], 4)) for x in fixed])):
            lines += [json.dumps(dict(t=iso(r.pop("at")), kind=kind, **r)) + "\n" for r in rows]
        f.write_text("".join(lines))
        if not quiet:
            print(f"{task}: {len(part)} replies in {len(of)} stretches, {len(fixed)} fixes: {f}")
    left = sum(r.task is None for r in replies)
    if left and not quiet:
        print(f"{left} replies before or after these tasks left out")


def own_transcript():
    """This session's transcript, where Claude Code keeps one on this disk."""
    me = os.environ.get("CLAUDE_CODE_SESSION_ID")
    base = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    return next(iter(base.glob(f"projects/*/{me}.jsonl")), None) if me else None


def own_events():
    """In the cloud: this session's answers of the list_events tool that were too long for the model, which Claude Code saves to files. Other sessions' are left out."""
    import work_kinds as W

    me = os.environ.get("CLAUDE_CODE_SESSION_ID")
    base = Path(os.environ.get("DEVLOG_TOOL_RESULTS", "/tmp/claude-tool-results"))
    return [f for f in base.glob(f"{me}/*list_events*") if me in W.whose(f)] if me else []


def tasks_of(ids):
    """What a session logged about its tasks: [(time, task, whether that ended it)] and {task: when the user asked}."""
    records, asked = [], {}
    for d in LOGS.glob("*/"):
        for r in read(d.name):
            if r["session"] in ids and r["kind"] in ("setup", "step", "mark"):
                if r.get("name") == "asked":
                    asked.setdefault(d.name, r["at"])
                else:
                    records.append((r["at"], d.name, r.get("name") == "done"))
    return records, asked


def sort_along():
    """After each step and mark: sort this session's work so far, where its transcript is on disk. Never in the way of the work itself."""
    try:
        if own_transcript():
            work(argparse.Namespace(**dict.fromkeys(("score", "transcript", "events", "session", "model", "effort", "ask", "sheet", "task")), whole=False), quiet=True)
    except (Exception, SystemExit) as e:
        print(f"devlog: the step is logged, but sorting the model's work failed: {type(e).__name__}: {e}", file=sys.stderr)


def work_report(task, end):
    """The tables about the kind of work, up to a time."""
    import work_kinds as W

    recs = [json.loads(x) for f in sorted((LOGS / task / "work").glob("*.jsonl")) for x in f.read_text().splitlines()]
    recs = [r for r in recs if unix(r["t"]) <= end]
    if any(r["kind"] == "work" for r in recs):
        print("\n## What kind of work the model did")
        for line in W.report(*([r for r in recs if r["kind"] == k] for k in ("work", "fix", "session")), hm):
            print(line)


# ---- the report

def union(spans):
    total, end = 0.0, float("-inf")
    for s, e in sorted(spans):
        total += max(0.0, e - max(s, end))
        end = max(end, e)
    return total


def hm(s):
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min" if s >= 3600 else f"{s / 60:.1f} min"


def summarise(task, until=None):
    recs = read(task)
    if not recs:
        sys.exit(f"nothing logged for {task} in {LOGS}")
    marks = {}
    for r in recs:
        if r["kind"] == "mark":
            marks.setdefault(r["name"], r["at"])
    if until and until not in marks:
        sys.exit(f"no mark {until!r}; there are: {', '.join(marks) or 'none'}")
    begin = marks.get("asked", recs[0]["at"])
    end = marks[until] if until else max(r["at"] for r in recs)
    steps = defaultdict(lambda: dict(wall=0.0, runs=0, spans=[], run_s=0.0, cpu=0.0, held=0.0, busy=0.0, guess=False, unknown=False))
    by = defaultdict(list)
    for r in recs:
        if r["kind"] == "step" and r["at"] <= end:
            by[r["file"]].append(r)
    for rs in by.values():
        for r, nxt in zip(rs, [x["at"] for x in rs[1:]] + [end]):
            steps[r["name"]]["wall"] += max(0.0, nxt - r["at"])
    starts = {r["id"]: r for r in recs if r["kind"] == "run_start" and r["at"] < end}
    done = set()
    for r in recs:
        if r["kind"] == "run_end" and r["id"] in starts:
            done.add(r["id"])
            s, part = steps[r["step"]], 1.0
            a, b = starts[r["id"]]["at"], r["at"]
            if b > end:  # still going at the mark: count the part before it
                part, b = (end - a) / max(b - a, 1e-9), end
            s["runs"] += 1
            s["spans"].append((a, b))
            s["run_s"] += r["wall_s"] * part
            s["cpu"] += r["cpu_s"] * part
            s["held"] += r.get("gpu_held_s", 0) * part
            s["busy"] += r.get("gpu_busy_s", 0) * part
            s["guess"] |= r.get("gpu_busy_estimated", False)
            s["unknown"] |= r.get("gpu_held_s", 0) > 0 and "gpu_busy_s" not in r
    last, base, added = {}, {}, defaultdict(int)
    for r in recs:
        if r["kind"] == "llm" and r["at"] <= end:
            (base if r.get("baseline") else last)[r["of"]] = r
            added[r["of"]] += 0 if r.get("baseline") else r.get("new_turns", 0)
    return dict(task=task, begin=begin, end=end, marks=marks, steps=steps, lost=len(starts) - len(done), llm=last, base=base, added=added)


def report(a):
    if not read(a.task):  # sorted work only, without a log of steps and runs
        return work_report(a.task, float("inf"))
    s = summarise(a.task, a.until)
    wall = s["end"] - s["begin"]
    print(f"{a.task}: {iso(s['begin'])} to {iso(s['end'])}{' (' + a.until + ')' if a.until else ''}, {hm(wall)}\n")
    for name, t in sorted(s["marks"].items(), key=lambda x: x[1]):
        print(f"- {name}: {hm(t - s['begin'])} after the start")
    for r in read(a.task):
        if r["kind"] == "setup":
            print(f"- session {(r['session'] or '?')[-8:]}: instructions {r['guide'] or '?'}, commit {r['commit']}, {r['machine']} with {r['cores'] or '?'} cores, {r.get('threads') or '?'} threads")
    print("\n| Step | Wall time | Runs | Some run going | Runs added up | CPU-hours | GPU-hours held | GPU-hours busy |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    spans = []
    busy = lambda v, x: ("about " if any(y["guess"] for y in x) else "") + f"{v:.2f}" + (" + unknown" if any(y["unknown"] for y in x) else "")
    tot = [0, 0.0, 0.0, 0.0, 0.0]
    for name, x in s["steps"].items():
        spans += x["spans"]
        row = [x["runs"], x["run_s"], x["cpu"] / 3600, x["held"] / 3600, x["busy"] / 3600]
        tot = [p + q for p, q in zip(tot, row)]
        print(f"| {name or '(no step)'} | {hm(x['wall'])} | {row[0]} | {hm(union(x['spans']))} | {hm(row[1])} | {row[2]:.2f} | {row[3]:.2f} | {busy(row[4], [x])} |")
    going = union(spans)
    print(f"| **All** | {hm(wall)} | {tot[0]} | {hm(going)} | {hm(tot[1])} | {tot[2]:.2f} | {tot[3]:.2f} | {busy(tot[4], s['steps'].values())} |")
    if s["lost"]:
        print(f"\n{s['lost']} runs never reported an end (stopped with the machine, or still going): their time is missing above.")
    api = 0
    if s["llm"]:
        print("\n| Session | Model, effort | Turns | Output tokens (thinking) | New input | Cache read | Model's own time | List price |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    for who, r in s["llm"].items():
        b = s["base"].get(who, {})
        less = lambda k: None if r.get(k) is None else r[k] - (b.get(k) or 0)
        t = less("api_s")
        api += t or 0
        for i, (m, u) in enumerate(sorted(r["models"].items(), key=lambda x: -x[1]["output"])):
            u = {k: v - b.get("models", {}).get(m, {}).get(k, 0) for k, v in u.items()}
            turns, usd = less("turns"), less("usd_list_price")
            extra = [turns if turns is not None else f"at least {s['added'][who]}" if s["added"][who] else "?", hm(t) if t else "?", f"${usd:.2f}" if usd is not None else "?"] if i == 0 else ["", "", ""]
            print(f"| {who[-8:]} | {m}, {r.get('effort') or '?'} | {extra[0]} | {u['output']:,} ({u['thinking']:,}) | {u['input'] + u['cache_write']:,} | {u['cache_read']:,} | {extra[1]} | {extra[2]} |")
    print(f"\nMost that faster or more parallel runs could save: {hm(min(going, max(wall - api, 0)))} of {hm(wall)}"
          f"{'' if api else ' (no model time logged, so this may be too high)'}.")
    work_report(a.task, s["end"] if a.until else float("inf"))


# ---- transcripts

SECRET = [re.compile(p) for p in (
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    r"\b(?:sk|pk|rk)-[\w-]{16,}", r"\bgh[pousr]_\w{20,}", r"\bgithub_pat_\w{20,}", r"\bhf_\w{20,}", r"\bxox[abprs]-[\w-]{10,}", r"\bAKIA[0-9A-Z]{16}\b",
    r"\bAIza[\w-]{30,}", r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]*", r"(?i)\bbearer\s+[\w.~+/-]{16,}=*")]
NAMED = re.compile(r"(?i)((?:api[_-]?key|token|secret|password|passwd)(?:\\*[\"'])?\s*[=:]\s*(?:\\*[\"'])?)([^\s\"'\\,;&$()<>{}]{8,})")
MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
HOME = re.compile(r"(/home/|/Users/)(?!user\b)[\w.-]+")


def scrub(s, words=()):
    for p in SECRET:
        s = p.sub("[removed key]", s)
    s = NAMED.sub(r"\1[removed]", s)
    s = HOME.sub(r"\1someone", MAIL.sub("[removed address]", s))
    for w in words:
        s = re.sub(re.escape(w), "[removed]", s, flags=re.I)
    return s


def scrub_all(x, words=()):
    if isinstance(x, str):
        return scrub(x, words)
    if isinstance(x, list):
        return [scrub_all(v, words) for v in x]
    if isinstance(x, dict):
        return {k: scrub_all(v, words) if k != "usage" else v for k, v in x.items()}
    return x


def in_git(path):
    return any((d / ".git").exists() for d in (path, *path.parents))


def transcript(a):
    src, out = Path(a.source).expanduser(), Path(a.out).resolve()
    if in_git(out):
        sys.exit(f"{out} is inside a git repository. Transcripts stay out of those: give another folder.")
    out.mkdir(parents=True, exist_ok=True)
    for f in [src, *sorted(src.with_suffix("").glob("subagents/**/*.jsonl"))]:
        to = out / ((f.stem if f == src else f"{src.stem}.{f.stem}") + ".jsonl.gz")
        with open(f) as i, gzip.open(to, "wt") as o:
            for line in i:
                try:
                    o.write(json.dumps(scrub_all(json.loads(line), a.remove)) + "\n")
                except ValueError:  # a line cut short
                    o.write(scrub(line, a.remove))
        print(to)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    task = dict(default=os.environ.get("DEVLOG_TASK"), help="the task's name, as in homebot/tasks (default: $DEVLOG_TASK)")
    p = sub.add_parser("start")
    p.add_argument("--task", **task)
    p.add_argument("--at", help="UTC time the user asked, if not now")
    p.add_argument("--prompt", help="a file with the exact request and instructions: its fingerprint is logged, not its text. Keep the file with the transcript")
    p.add_argument("--join", action="store_true", help="the task exists already, and this session goes on with it")
    p.add_argument("--no-guide", action="store_true", help="the session wasn't given developing_a_new_task.md")
    for what in ("mark", "step"):
        p = sub.add_parser(what)
        p.add_argument("name", help=f"{', '.join(MARKS)}, or your own" if what == "mark" else f"{', '.join(STAGES)}, write-up, wait:user, wait:gpu, or your own")
        p.add_argument("--task", **task)
        p.add_argument("--at", help="UTC time, if not now")
    p = sub.add_parser("run")
    p.add_argument("--task", **task)
    p.add_argument("--step", help="default: the step that is going")
    p.add_argument("--label", help="default: the script's or module's name")
    p.add_argument("--every", type=float, default=5, help="seconds between looks at the GPU")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("llm")
    p.add_argument("--task", **task)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--transcript")
    g.add_argument("--result", help="a file with the JSON, or - for standard input")
    p.add_argument("--turns", type=int, help="replies of the model, if known")
    p.add_argument("--new-turns", type=int, help="replies since the last llm record, where only those are known: the report adds them up")
    p.add_argument("--prompts", type=int, help="messages the session got, if known")
    p.add_argument("--effort", help="default: $CLAUDE_EFFORT")
    p.add_argument("--session", help="whose totals, if not this session's")
    p.add_argument("--at", help="UTC time of these totals, if not now")
    p.add_argument("--baseline", action="store_true", help="totals from before this task, to take off: for a session that did other work first")
    p = sub.add_parser("work", help="sort a session's work by activity and subject")
    p.add_argument("--task", **task)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--transcript", help="the session's .jsonl file, as Claude Code in a terminal keeps it")
    g.add_argument("--events", help="a folder with saved answers of the list_events tool, for a cloud session")
    p.add_argument("--whole", action="store_true", help="book the whole session to --task, whatever it logged")
    p.add_argument("--session", help="whose work, if not this session's")
    p.add_argument("--model", help="the model, where the events don't say")
    p.add_argument("--effort", help="the effort level, where the records don't say")
    p.add_argument("--ask", metavar="MODEL", help="let a small model label what the rules leave open, through the claude command. This costs a little")
    p.add_argument("--max-usd", type=float, default=0.05, help="stop asking at this cost (default: %(default)s)")
    p.add_argument("--sheet", help="instead of logging, write a random sample to this .csv file, to label by hand")
    p.add_argument("--sample", type=int, default=60)
    p.add_argument("--score", metavar="SHEET", help="how often the rules agree with a sheet labelled by hand")
    sub.add_parser("tasks", help="the names in use, here and on main")
    p = sub.add_parser("report")
    p.add_argument("task")
    p.add_argument("--until", help="stop at this mark, such as prototype")
    p = sub.add_parser("transcript")
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--remove", nargs="*", default=[], help="more words to take out, such as names")
    a = ap.parse_args()
    if a.what == "tasks":
        return print("\n".join(sorted(names())))
    if a.what not in ("transcript", "work") and not a.task or a.what == "work" and a.whole and not a.task:
        ap.error("give --task, or set DEVLOG_TASK")
    if a.what in ("mark", "step"):
        write(a.task, a.what, unix(a.at) if a.at else None, name=a.name)
        sort_along()
    else:
        dict(start=start, run=run, llm=llm, work=work, report=report, transcript=transcript)[a.what](a)


if __name__ == "__main__":
    main()
