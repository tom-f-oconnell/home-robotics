"""tools/devlog.py: times, CPU and GPU seconds, tokens, and what must never get into a log or a saved transcript."""
import gzip
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/devlog.py"
spec = importlib.util.spec_from_file_location("devlog", TOOL)
devlog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(devlog)


def call(tmp, *args, ok=True, **env):
    r = subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True, env={**os.environ, "DEVLOG_DIR": str(tmp / "log"), "DEVLOG_HOST": "box", "CLAUDE_CONFIG_DIR": str(tmp), **env})
    assert not ok or r.returncode == 0, r.stderr
    return r


def records(tmp):
    return [json.loads(x) for f in (tmp / "log/t").glob("*.jsonl") for x in f.read_text().splitlines()]


def test_cpu_of_grandchildren_and_gpu(tmp_path):
    smi = tmp_path / "bin/nvidia-smi"  # says that every process there is uses half of the GPU, one of them not ours
    smi.parent.mkdir()
    smi.write_text("#!/bin/sh\necho '# gpu pid type sm mem'\necho '0 1 C 40 1'\nfor p in $(ps -e -o pid=,args= | grep '[b]usy_child' | awk '{print $1}'); do echo \"0 $p C 50 1\"; done\n")
    smi.chmod(0o755)
    busy = "import time\nt=time.process_time()\nwhile time.process_time()-t<1: pass"
    code = f"import subprocess,sys\nps=[subprocess.Popen([sys.executable,'-c',{busy!r},'busy_child']) for _ in range(2)]\n[p.wait() for p in ps]\nsys.exit(3)"
    r = call(tmp_path, "run", "--task", "t", "--step", "tests", "--every", "0.2", "--", sys.executable, "-c", code, "--key=hunter2hunter2", ok=False,
             PATH=f"{smi.parent}:{os.environ['PATH']}")
    assert r.returncode == 3
    end = [x for x in records(tmp_path) if x["kind"] == "run_end"][0]
    assert 1.9 < end["cpu_s"] < 4 and end["exit"] == 3
    assert 0 < end["gpu_held_s"] <= end["wall_s"] + 0.2 and 0 < end["gpu_busy_s"] <= end["gpu_held_s"]
    assert "hunter2" not in json.dumps(records(tmp_path))


PMON = "# gpu pid type sm mem enc dec jpg ofa command\n"


@pytest.mark.parametrize("rows, want", [
    ("0 1 C 60 1 - - - - nvidia-cuda-mps\n0 7 M+C - - - - - - python\n0 8 M+C - - - - - - python\n0 9 C 30 1 - - - - train", (True, 30.0, True)),  # the service's 60%, by two
    ("0 7 G - - - - - - python", (True, None, False)),
    ("0 7 C 25 1 - - - - python\n0 9 C 30 1 - - - - train", (True, 25.0, False)),
    ("0 9 C 30 1 - - - - train", (False, None, False))])
def test_gpu_share(monkeypatch, rows, want):
    monkeypatch.setattr(devlog.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, PMON + rows, ""))
    assert devlog.gpu_use({7}) == want


def test_unknown_gpu_share_is_not_zero(tmp_path):
    smi = tmp_path / "bin/nvidia-smi"
    smi.parent.mkdir()
    smi.write_text("#!/bin/sh\nfor p in $(ps -e -o pid=,args= | grep '[s]leep 1.3' | awk '{print $1}'); do echo \"0 $p G - - - - - - sleep\"; done\n")
    smi.chmod(0o755)
    call(tmp_path, "run", "--task", "t", "--step", "x", "--every", "0.2", "--", "sleep", "1.3", PATH=f"{smi.parent}:{os.environ['PATH']}")
    end = [x for x in records(tmp_path) if x["kind"] == "run_end"][0]
    assert end["gpu_held_s"] > 0 and "gpu_busy_s" not in end
    assert "0.00 + unknown |" in call(tmp_path, "report", "t").stdout


def test_run_inside_a_run_counts_once(tmp_path):
    call(tmp_path, "run", "--task", "t", "--", sys.executable, str(TOOL), "run", "--task", "t", "--", "true")
    assert [x["kind"] for x in records(tmp_path)] == ["run_start", "run_end"]


def test_report_up_to_a_mark(tmp_path):
    def add(kind, at, who="a", **more):
        f = tmp_path / f"log/t/{who}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a") as o:
            o.write(json.dumps(dict(t=f"2027-01-02T{at}:00Z", kind=kind, session=who, **more)) + "\n")

    add("mark", "10:00", name="asked")
    add("step", "10:00", name="scene")
    add("step", "10:30", name="tuning")
    for i, (a, b) in enumerate((("10:30", "11:00"), ("10:40", "11:10"))):  # side by side: 40 min with something going, 60 added up
        add("run_start", a, id=str(i), step="tuning")
        add("run_end", b, id=str(i), step="tuning", wall_s=1800, cpu_s=3600, exit=0)
    add("run_start", "11:00", id="lost", step="tuning")
    models = lambda n: {"m": dict(input=0, cache_write=0, cache_read=0, output=n, thinking=0)}
    add("llm", "10:00", of="a", baseline=True, models=models(100), api_s=60)
    add("llm", "11:00", of="a", models=models(300), api_s=700, new_turns=4)
    add("llm", "11:20", of="a", models=models(500), api_s=1260, new_turns=6)
    add("mark", "11:20", name="prototype")
    add("run_start", "11:30", id="later", step="tuning")
    add("run_end", "12:30", id="later", step="tuning", wall_s=3600, cpu_s=3600, exit=0)
    out = call(tmp_path, "report", "t", "--until", "prototype").stdout
    assert "| tuning | 50.0 min | 2 | 40.0 min | 1 h 00 min | 2.00 |" in out
    assert "1 runs never reported" in out and "| 400 (0) |" in out and "| 20.0 min |" in out and "at least 10" in out
    assert "could save: 40.0 min of 1 h 20 min" in out


def test_transcript_counts_each_reply_once(tmp_path):
    def reply(i, out, model="big"):
        return dict(type="assistant", timestamp="2027-01-02T10:00:00Z", message=dict(id=i, model=model, usage=dict(input_tokens=1, cache_read_input_tokens=10, output_tokens=out)))

    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [
        dict(type="user", message=dict(content="do it")), reply("a", 3), reply("a", 7),
        dict(type="user", message=dict(content=[dict(type="tool_result", content="x")])), reply("b", 5)]) + "\n{cut")
    (tmp_path / "s/subagents").mkdir(parents=True)
    (tmp_path / "s/subagents/agent-1.jsonl").write_text(json.dumps(reply("c", 2, "small")) + "\n")
    got = devlog.from_transcript(f)
    assert got["models"]["big"]["output"] == 12 and got["models"]["big"]["cache_read"] == 20 and got["models"]["small"]["output"] == 2
    assert (got["turns"], got["prompts"], got["subagents"]) == (3, 1, 1)


def test_result_event(tmp_path):
    u = dict(inputTokens=1, cacheCreationInputTokens=2, cacheReadInputTokens=3, outputTokens=4, thinkingTokens=1)
    old, new = ({"result": {"internal": dict(modelUsage={"m": {**u, "outputTokens": n}}, duration_api_ms=9000, total_cost_usd=1.5)}} for n in (4, 9))
    got = devlog.from_result({"ccr": {"data": [old, new]}})
    assert got == dict(models={"m": dict(input=1, cache_write=2, cache_read=3, output=9, thinking=1)}, usd_list_price=1.5, api_s=9)


def test_saved_transcript_is_clean_and_stays_out_of_repositories(tmp_path):
    f = tmp_path / "s.jsonl"
    secrets = ["sk-ant-api03-" + "a1" * 20, "ghp_" + "b2" * 18, "jane@example.com", "correcthorsebattery", "/home/jane/", "Zanzibar"]
    f.write_text(json.dumps(dict(type="user", message=dict(content=f'{secrets[0]} {secrets[1]} {secrets[2]} PASSWORD="{secrets[3]}" {secrets[4]}x {secrets[5]}, keep this'))) + "\n")
    call(tmp_path, "transcript", str(f), str(tmp_path / "out"), "--remove", "zanzibar")
    text = gzip.open(tmp_path / "out/s.jsonl.gz", "rt").read()
    assert json.loads(text)["message"]["content"].endswith("keep this")
    for s in secrets:
        assert s not in text
    (tmp_path / "repo/.git").mkdir(parents=True)
    assert call(tmp_path, "transcript", str(f), str(tmp_path / "repo/x"), ok=False).returncode != 0
    assert not (tmp_path / "repo/x").exists()


def test_start_keeps_the_request_out(tmp_path):
    (tmp_path / "ask.txt").write_text("please wash the windows")
    call(tmp_path, "start", "--task", "t", "--at", "2027-01-02T10:00Z", "--prompt", str(tmp_path / "ask.txt"))
    asked, setup = records(tmp_path)
    assert asked["name"] == "asked" and asked["t"] == "2027-01-02T10:00:00Z"
    assert setup["guide"] and len(setup["prompt_sha256"]) == 64 and "windows" not in json.dumps(setup)
    assert f"instructions {setup['guide']}" in call(tmp_path, "report", "t").stdout


@pytest.mark.parametrize("task", ["../x", "a/b", ""])
def test_task_names(tmp_path, task):
    assert call(tmp_path, "mark", "asked", "--task", task, ok=False).returncode != 0


def test_a_task_name_is_used_once(tmp_path):
    one, two = dict(CLAUDE_CODE_REMOTE_SESSION_ID="cse_one"), dict(CLAUDE_CODE_REMOTE_SESSION_ID="cse_two")
    call(tmp_path, "start", "--task", "wash_windows", **one)
    call(tmp_path, "start", "--task", "wash_windows", **one)  # the same session may
    for name in ("wash_windows", "Wash-Windows"):
        r = call(tmp_path, "start", "--task", name, ok=False, **two)
        assert r.returncode and "the name wash_windows is taken" in r.stderr
    assert call(tmp_path, "tasks").stdout.split() == ["wash_windows"]
    assert "no task wash_doors to join" in call(tmp_path, "start", "--task", "wash_doors", "--join", ok=False, **two).stderr
    call(tmp_path, "start", "--task", "wash_windows", "--join", **two)
    assert len(list((tmp_path / "log/wash_windows").glob("*.jsonl"))) == 2
