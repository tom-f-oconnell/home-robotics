"""tools/work_kinds.py: what the rules call each kind of reply, that no token or dollar is lost on the way, and that no command gets into a log."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import work_kinds as W  # noqa: E402

SECRET = "hunter2hunter2"


def at(s):
    return f"2027-01-02T10:{s // 60:02d}:{s % 60:02d}.000Z"


class Session:
    """Writes a made-up transcript as Claude Code does: several lines for each reply, results and prompts between them."""

    def __init__(self, folder):
        self.file, self.t, self.n = folder / "abc.jsonl", 0, 0
        self.lines = []

    def add(self, **d):
        self.lines.append(json.dumps(dict(uuid=f"u{len(self.lines)}", timestamp=at(self.t), **d)))
        self.file.write_text("\n".join(self.lines))

    def user(self, text, wait=0):
        self.t += wait
        self.add(type="user", message=dict(role="user", content=text))

    def reply(self, *calls, text="", think=0, out=100, takes=10, results=(), tools=0, background=False):
        """calls: (tool, input); results: (text, failed) for each."""
        self.n += 1
        self.lines.append(json.dumps(dict(type="api-request", id=f"q{self.n}", timestamp=at(self.t))))
        self.t += takes
        usage = dict(input_tokens=2, cache_creation_input_tokens=1000, cache_read_input_tokens=50_000, output_tokens=out, output_tokens_details=dict(thinking_tokens=think),
                     cache_creation=dict(ephemeral_1h_input_tokens=400, ephemeral_5m_input_tokens=600))
        blocks = [dict(type="text", text=text)] * bool(text) + [dict(type="tool_use", id=f"c{self.n}.{i}", name=n, input=x) for i, (n, x) in enumerate(calls)]
        for b in blocks:
            self.add(type="assistant", effort="medium", requestRef=f"q{self.n}", message=dict(id=f"m{self.n}", model="claude-opus-5-6", usage=usage, content=[b]))
        self.t += tools
        for i, _ in enumerate(calls):
            said, failed = results[i] if i < len(results) else ("fine", False)
            self.add(type="user", message=dict(role="user", content=[dict(type="tool_result", tool_use_id=f"c{self.n}.{i}", content=said, is_error=failed)]))

    def labels(self):
        self.replies, _ = W.from_transcript(self.file)
        self.fixes = W.label(self.replies)
        return [(r.activity, r.subject) for r in self.replies]


def bash(command, **more):
    return "Bash", dict(command=command, **more)


@pytest.mark.parametrize("call, want", [
    (("Read", dict(file_path="/x/repo/robot/aharobot/planning.py")), ("look up", "motion")),
    (("Read", dict(file_path="/x/repo/sim/dusting/out/film.png")), ("diagnose", "task logic")),
    (("Edit", dict(file_path="/x/repo/robot/vision/rugs.py", old_string="a", new_string="b")), ("build", "sensing")),
    (("Write", dict(file_path="/x/repo/docs/new_tasks/windows.md", content="words")), ("write up", "none")),
    (("Write", dict(file_path="/x/repo/robot/cad/hook.py", content="code")), ("build", "tool CAD")),
    (("WebSearch", dict(query="friction of silicone")), ("look up", "none")),
    (bash("cd repo && git add -A && git commit -qm 'planning.py: wider margin' && git push"), ("write up", "none")),
    (bash("git log --oneline -3; git diff homebot/nav.py"), ("look up", "motion")),
    (bash("python -m pytest -q tests/test_planning.py 2>&1 | tail -5"), ("run", "checks")),
    (bash("python tools/devlog.py run --task t -- python sim/dusting/run.py 0"), ("run", "task logic")),
    (bash("MUJOCO_GL=egl timeout 600 python -m homebot.run dust_room --seeds 0"), ("run", "shared code")),
    (bash("ls tests/test_*.py | xargs -n 1 python -m pytest -q"), ("run", "checks")),
    (bash("sleep 200; tail -3 fold_runs/a/run.log"), ("run", "unknown")),
    (bash("cat fold_runs/a/summary.txt"), ("diagnose", "unknown")),
    (bash("cat > sim/dusting/decor.py <<'E'\nimport x  # git commit\nE\n"), ("build", "task logic")),
    (bash("python - <<'E'\np='docs/safety.md'; s=open(p).read(); open(p,'w').write(s + 'see robot/cad/hook.py')\nE"), ("write up", "none")),
    (bash("sed -i 's/4/5/' robot/aharobot/planning.py && python -m pytest -q tests/test_planning.py"), ("build", "mixed")),
    (bash("cat > /tmp/look.py <<'E'\nprint(1)\nE\npython /tmp/look.py"), ("look up", "none"))])
def test_one_reply(tmp_path, call, want):
    s = Session(tmp_path)
    s.reply(call)
    assert s.labels() == [want]


def test_reading_after_a_failure_is_diagnosing_until_the_change(tmp_path):
    s, read = Session(tmp_path), ("Read", dict(file_path="/x/repo/homebot/nav.py"))
    run = bash("python -m homebot.run dust_room --seeds 0")
    edit = "Edit", dict(file_path="/x/repo/homebot/nav.py", old_string="a", new_string="b")
    s.user("dust the room")
    s.reply(read)
    s.reply(run, results=[("seed 0: FAILED | fell", False)])  # this runner ends with 0 all the same
    s.reply(read)
    s.reply(edit)
    s.reply(read)
    s.reply(run, results=[("seed 0: FAILED | fell", False)])
    s.reply(edit)
    s.reply(run, results=[("seed 0: SUCCESS", False)])
    assert [a for a, _ in s.labels()] == ["look up", "run", "diagnose", "build", "look up", "run", "build", "run"]
    assert {x for _, x in s.labels()[2:]} == {"motion"}  # the run after a change is about that change
    (fix,) = s.fixes
    assert (fix["tries"], fix["passed"], fix["subject"], fix["name"]) == (2, True, "motion", "homebot.run")
    assert fix["usd"] == pytest.approx(6 * W.usd(s.replies[0]))


@pytest.mark.parametrize("text, ok", [("3 passed in 2 s", True), ("2 failed, 3 passed", False), ("0 failed", True), ("45 of 55 layouts pass", False), ("passed 8/8", True), ("Traceback (most recent call last):", False)])
def test_outcome(text, ok):
    assert W.outcome(W.Call("c", "Bash", {}, 0, 1, False, text)) is ok


def test_time_and_money_add_up(tmp_path):
    s = Session(tmp_path)
    s.user("go")
    s.reply(bash("python sim/dusting/run.py 0"), takes=5, tools=90)  # waits 90 s in a run
    s.reply(text="Running.", takes=5)
    s.user("<task-notification><tool-use-id>c1.0</tool-use-id>completed (exit code 1)</task-notification>", wait=200)  # 200 s until something in the background ended
    s.reply(text="It failed.", takes=5)
    s.user("thanks", wait=1000)
    s.reply(text="Any time.", takes=5)
    s.labels()
    recs, user = W.stretches(s.replies)
    assert user == {None: 1000}
    assert sum(r["tool_s"] for r in recs if r["activity"] == "run") == 290 and sum(r["tool_s"] for r in recs) == 290
    assert sum(r["model_s"] for r in recs) == 20
    each = (2 * 4 + 600 * 5 + 400 * 8 + 50_000 * .20 + 100 * 20) / 1e6
    assert sum(r["usd"] for r in recs) == pytest.approx(4 * each, rel=1e-3)
    assert sum(r["output"] for r in recs) == 400


def page(events, more=False):
    return 'Some words first\n    {"ccr":' + json.dumps(dict(data=[dict(created_at=a, **{k: dict(uuid=f"{a}{k}", internal_anthropic_catchall=d)}) for a, k, d in events], has_more=more, first_id="e1")) + "}\n</other-session>"


def test_cloud_events(tmp_path):
    use = lambda n: dict(input_tokens=2, cache_creation_input_tokens=0, cache_read_input_tokens=1000, output_tokens=n)
    say = lambda i, t, ms, c, sub=None: (at(t), "assistant", dict(timestamp=at(t), parent_tool_use_id=sub, thinking_duration_ms=ms, message=dict(id=i, usage=use(3), content=[c])))
    edit = lambda i, n: dict(type="tool_use", id=i, name="Edit", input=dict(file_path="/x/robot/vision/rugs.py", new_string="x" * n))
    one = [(at(0), "system", dict(subtype="init", model="claude-opus-5-6")), (at(1), "result", dict(total_cost_usd=1.0)),
           say("m1", 10, 8000, edit("c1", 3500)), say("m1", 11, 0, edit("c2", 3500))]
    two = [say("m2", 20, 2000, edit("c3", 700)), say("s1", 21, 1000, edit("c4", 350), "c9"),
           (at(30), "result", dict(total_cost_usd=1.5, begun_message_ids=["m1", "m2"], usage=dict(output_tokens=4000, output_tokens_details=dict(thinking_tokens=1000))))]
    (tmp_path / "b.txt").write_text(page(one, more=True))
    (tmp_path / "a.json").write_text(json.dumps([dict(type="text", text=page(two))]))  # the other way a page gets saved
    rs, info = W.from_events(tmp_path)
    m1, m2, sub = rs
    assert m1.tokens["output"] + m2.tokens["output"] == pytest.approx(4000, abs=2) and m1.tokens["output"] > 6 * m2.tokens["output"]
    assert m1.tokens["thinking"] == 800 and m1.tokens["cache_read"] == 1000  # the same usage twice counts once
    assert sub.agent == "c9" and sub.tokens["output"] > 100 and info["guessed"] == 1
    assert info["older_missing"] and info["before_id"] == "e1" and info["counter_usd"] == 0.5 and info["lost"] == 0
    (tmp_path / "b.txt").write_text(page(one[:2]))  # m1 left out, as when a page is skipped
    assert W.from_events(tmp_path)[1]["lost"] == 1
    assert all(r.estimated and r.model == "claude-opus-5-6" for r in rs)


def devlog(tmp, *args, ok=True, **env):
    r = subprocess.run([sys.executable, str(ROOT / "tools/devlog.py"), *args], capture_output=True, text=True, env={**os.environ, "DEVLOG_DIR": str(tmp / "log"), "DEVLOG_HOST": "box", "CLAUDE_CONFIG_DIR": str(tmp), **env})
    assert not ok or r.returncode == 0, r.stderr
    return r


def test_the_log_holds_numbers_and_labels_only(tmp_path):
    s = Session(tmp_path)
    s.user(f"the key is {SECRET}")
    s.reply(bash(f"KEY={SECRET} python sim/dusting/run.py --key {SECRET}"), results=[(f"FAILED {SECRET}", True)])
    s.reply(("Edit", dict(file_path=f"/home/{SECRET}/sim/dusting/run.py", new_string=SECRET)))
    s.reply(bash(f"KEY={SECRET} python sim/dusting/run.py --key {SECRET}"))
    for _ in range(2):  # a second time replaces the first
        devlog(tmp_path, "work", "--task", "t", "--transcript", str(s.file))
    log = "".join(f.read_text() for f in (tmp_path / "log").rglob("*.jsonl"))
    assert SECRET not in log and log.count('"kind": "session"') == 1 and log.count('"kind": "fix"') == 1
    out = devlog(tmp_path, "report", "t").stdout
    assert "| task logic | 1 | 1 | 0 | - |" in out and "| build | 1 |" in out


def logged(tmp, task, *rows, who="abc"):
    f = tmp / f"log/{task}/box-{who}.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(json.dumps(dict(t=at(t), kind=kind, session=who, name=name)) + "\n" for t, kind, name in rows))


def sorted_work(tmp, task, kind="work"):
    return [r for f in (tmp / f"log/{task}/work").glob("*.jsonl") for r in map(json.loads, f.read_text().splitlines()) if r["kind"] == kind]


def two_tasks(tmp):
    """A chat, then one task, a chat, and two tasks from one message, the last with a subagent that outlives it. 10 s a reply."""
    s, edit = Session(tmp), lambda f: ("Edit", dict(file_path=f"/x/repo/{f}", new_string="b"))
    s.user("hello")
    s.reply(text="Hi.")                        # 0-10: no task
    s.user("dust", wait=20)                    # 30
    s.reply(edit("homebot/nav.py"))            # 30-40: logs its step at 45, but began with the message
    s.reply(edit("homebot/nav.py"), tools=5)   # 40-50
    s.reply(text="Done.")                      # 55-65: done at 60
    s.user("nice weather", wait=35)            # 100
    s.reply(text="Yes.")                       # 100-110: no task
    s.user("mop, then wipe", wait=40)          # 150
    s.reply(edit("robot/vision/rugs.py"))      # 150-160: mop
    s.reply(edit("robot/vision/rugs.py"))      # 160-170: mop, whose end is logged at 165
    s.reply(edit("homebot/tasks/wipe.json"))   # 170-180: wipe, logged at 175
    sub = tmp / "abc/subagents/agent-1.jsonl"
    sub.parent.mkdir(parents=True)
    sub.write_text("\n".join(json.dumps(dict(uuid=f"s{t}", type="assistant", timestamp=at(t), message=dict(id=f"s{t}", model="claude-opus-5-6", usage=dict(output_tokens=7), content=[]))) for t in (162, 178)))
    logged(tmp, "dust", (45, "step", "exact"), (60, "mark", "done"))
    logged(tmp, "mop", (152, "step", "exact"), (165, "mark", "done"))
    logged(tmp, "wipe", (175, "step", "exact"))
    logged(tmp, "other", (35, "step", "exact"), who="someone-else")
    return s


def test_a_session_is_split_by_task(tmp_path):
    s = two_tasks(tmp_path)
    out = devlog(tmp_path, "work", "--transcript", str(s.file)).stdout
    count = lambda t, sub=False: sum(r["replies"] for r in sorted_work(tmp_path, t) if r["subagent"] == sub)
    assert (count("dust"), count("mop"), count("mop", True), count("wipe"), count("wipe", True)) == (3, 2, 2, 1, 0) and "2 replies before or after these tasks left out" in out
    assert {r["subject"] for r in sorted_work(tmp_path, "mop") if not r["subagent"]} == {"sensing"} and not (tmp_path / "log/other/work").exists()
    assert all(r["user_s"] == 0 for t in ("dust", "mop", "wipe") for r in sorted_work(tmp_path, t, "session"))  # the waits were between tasks
    before = (tmp_path / "log/mop/work/abc.jsonl").read_text()
    devlog(tmp_path, "work", "--task", "mop", "--transcript", str(s.file))
    assert (tmp_path / "log/mop/work/abc.jsonl").read_text() == before
    assert "only on dust, mop, wipe" in devlog(tmp_path, "work", "--task", "dusting", "--transcript", str(s.file), ok=False).stderr
    devlog(tmp_path, "work", "--task", "all", "--whole", "--transcript", str(s.file))
    assert count("all") == 8


def test_when_the_user_asked_counts(tmp_path):
    s = Session(tmp_path)
    s.user("dust")
    s.reply(text="Which room?")
    s.user("this one", wait=50)
    s.reply(text="Going.")
    logged(tmp_path, "dust", (0, "mark", "asked"), (65, "setup", None))
    devlog(tmp_path, "work", "--transcript", str(s.file))
    assert sum(r["replies"] for r in sorted_work(tmp_path, "dust")) == 2 and sorted_work(tmp_path, "dust", "session")[0]["user_s"] == 50


def test_steps_sort_by_themselves_where_the_transcript_is(tmp_path):
    home = tmp_path / "claude/projects/-x-repo"
    home.mkdir(parents=True)
    s = Session(home)
    s.user("dust")
    s.reply(("Read", dict(file_path="/x/repo/homebot/nav.py")))
    me = dict(CLAUDE_CODE_SESSION_ID="abc", CLAUDE_CODE_REMOTE_SESSION_ID="", CLAUDE_CONFIG_DIR=str(tmp_path / "claude"))
    devlog(tmp_path, "step", "--task", "dust", "exact", **me)
    assert [r["activity"] for r in sorted_work(tmp_path, "dust")] == ["look up"]
    s.file.write_text('{"type": "assistant", "message": {"usage": {"input_tokens": 1}}}')  # a format that changed
    r = devlog(tmp_path, "mark", "--task", "dust", "done", **me)
    assert "the step is logged, but sorting" in r.stderr and '"done"' in "".join(f.read_text() for f in (tmp_path / "log/dust").glob("*.jsonl"))
    r = devlog(tmp_path, "step", "--task", "dust", "exact", **{**me, "CLAUDE_CODE_SESSION_ID": "elsewhere"})
    assert not r.stderr  # the cloud: nothing on disk, nothing to say


def test_cloud_session_finds_its_own_saved_events(tmp_path):
    saved = tmp_path / "results/local"
    saved.mkdir(parents=True)
    say = lambda i, who: (at(10), "assistant", dict(session_id=who, timestamp=at(10), message=dict(id=i, model="claude-opus-5-6", usage=dict(output_tokens=3), content=[])))
    (saved / "mcp-claude-code-remote-list_events-1.txt").write_text(page([say("m1", "local")]))
    (saved / "mcp-claude-code-remote-list_events-2.txt").write_text(page([say("m2", "another"), say("m3", "another")]))
    logged(tmp_path, "dust", (12, "step", "exact"), who="session_9")
    me = dict(CLAUDE_CODE_SESSION_ID="local", CLAUDE_CODE_REMOTE_SESSION_ID="cse_9", CLAUDE_CONFIG_DIR=str(tmp_path), DEVLOG_TOOL_RESULTS=str(tmp_path / "results"))
    devlog(tmp_path, "work", **me)
    assert sum(r["replies"] for r in sorted_work(tmp_path, "dust")) == 1
    assert "call the list_events tool" in devlog(tmp_path, "work", ok=False, **{**me, "CLAUDE_CODE_SESSION_ID": "fresh"}).stderr


def test_sheet_and_score(tmp_path):
    s = Session(tmp_path)
    s.reply(("Read", dict(file_path="/x/homebot/nav.py")))
    s.reply(bash(f"echo token={SECRET}; cat homebot/nav.py"))
    sheet = tmp_path / "s.csv"
    devlog(tmp_path, "work", "--transcript", str(s.file), "--sheet", str(sheet))
    assert SECRET not in sheet.read_text()
    rows = W.csv.reader(open(sheet, newline=""))
    rows = [next(rows)] + [[*r[:2], "look up", x, *r[4:]] for r, x in zip(rows, ("motion", "checks"))]
    W.csv.writer(open(sheet, "w", newline="")).writerows(rows)
    out = devlog(tmp_path, "work", "--score", str(sheet)).stdout
    assert "activity: 2 of 2 agree" in out and "subject: 1 of 2 agree\n  1 x checks taken for motion" in out
    assert "git repository" in devlog(tmp_path, "work", "--transcript", str(s.file), "--sheet", str(ROOT / "s.csv"), ok=False).stderr


def test_asking_a_small_model_stops_at_the_cap(tmp_path):
    s = Session(tmp_path)
    for _ in range(5):
        s.reply(bash("./frobnicate"), ("Mystery", dict(a="b" * 400)))
    s.labels()
    fake = tmp_path / "claude"
    fake.write_text(f"#!{sys.executable}\nimport json,sys\nsys.stdin.read()\nprint(json.dumps(dict(total_cost_usd=.03, structured_output=dict(labels=[dict(item=0, activity='plan', subject='motion')]))))\n")
    fake.chmod(0o755)
    assert W.ask(s.replies, "m", 0.05, str, claude=str(fake), batch=1) == (2, 0.06)  # the second call starts below the cap; then it stops
    assert [(r.activity, r.subject) for r in s.replies[:3]] == [("plan", "motion")] * 2 + [("unknown", "unknown")]
