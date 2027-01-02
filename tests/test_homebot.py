"""Fast tests for homebot (no full simulated run; those take minutes, see
`python -m homebot.run`). Run with:  python -m pytest tests -q

What is and is not covered:
  * covered: checks and reports, the tool database, task validation, the OctoPrint mock,
    the judgement schema and comparison, candidate-skill lint, promotion evidence, layout
    generation, the scene building and settling, the MCP tools (through an in-memory MCP
    client), and the model backends against stand-ins (a fake HTTP server, a fake
    `claude` program, a stubbed SDK client).
  * not covered: a real Claude or local-model call (no credentials where this was
    written), and the skills' motions (covered by recorded runs, not unit tests).
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "sim" / "print_bed"))

from homebot import evaluate, promote, tasks  # noqa: E402
from homebot import skills as skill_lib  # noqa: E402
from homebot.core import SKILLS, Check, SkillResult, plain  # noqa: E402
from homebot.devices.octoprint import MockOctoPrint, OctoPrintClient  # noqa: E402
from homebot.llm import LLMError, get_backend  # noqa: E402
from homebot.tooldb import ToolDB  # noqa: E402


# ------------------------------------------------------------------ checks and results
def test_check_makes_numpy_values_plain():
    c = Check("x", np.bool_(False), np.float64(0.123456789), np.array([1.0, 2.0]))
    assert c.passed is False  # not the string "False", which would count as true
    d = c.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["value"] == 0.12346 and d["threshold"] == [1.0, 2.0]
    assert plain({"a": np.int64(3), "b": (np.float32(1.5), [np.bool_(True)])}) == {"a": 3, "b": [1.5, [True]]}


def test_result_fails_when_any_check_fails_and_names_it():
    r = SkillResult.from_checks([Check("a", True), Check("b", False), Check("c", None)], "grasp:")
    assert not r.ok and r.failure == "grasp:b"
    assert SkillResult.from_checks([Check("a", True), Check("c", None)]).ok  # None = not measurable, not a failure


def test_every_skill_says_start_success_recovery():
    assert len(SKILLS) >= 17
    for s in SKILLS.values():
        d = s.describe()
        assert d["description"] and d["start"] and d["success"] and d["recovery"], s.name
        json.dumps(d)  # must be describable to an LLM as JSON
    assert SKILLS["flex_held"].status == "candidate" and SKILLS["stand_clear"].status == "candidate"
    assert sum(s.status == "tested" for s in SKILLS.values()) == 15


# ----------------------------------------------------------------------- tool database
def test_tool_database_lookups(tmp_path):
    db = ToolDB()
    assert [it["id"] for it in db.find("wip")] == ["wipe_pad"]
    assert {it["id"] for it in db.find(kind="container")} == {"waste_bin"}
    pos, approach, opening = db.grasp("steel_sheet", "tab_left")
    assert pos.shape == approach.shape == opening.shape == (3,)
    assert abs(approach @ opening) < 1e-9
    assert db.feature("press_stand", "bend_bar")["axis"] == [0, 1, 0]
    assert db.get("cat_wand")["location"]["known"] is False  # placeholder until the user fills it in
    assert db.keep_clear("waste_bin") is None and db.keep_clear("cat_wand") is None
    db.set_location("prusa_mk3s", [1.0, 2.0, 0.75], yaw_deg=90)  # the box turns and moves with the printer
    c, half, R = db.keep_clear("prusa_mk3s")
    assert np.allclose(c, [1.0 - 0.055, 2.0, 0.975]) and np.allclose(R @ [0, 1, 0], [-1, 0, 0], atol=1e-9)
    assert half.tolist() == [0.27, 0.30, 0.225]
    with pytest.raises(KeyError, match="unknown item"):
        db.get("toaster")
    db.set_location("waste_bin", [1, 2, 0], yaw_deg=30)
    db.mark_seen("waste_bin", [1, 2, 0], place="hall")
    db.save(tmp_path / "db.yaml")
    again = ToolDB(tmp_path / "db.yaml").get("waste_bin")
    assert again["location"]["pos"] == [1.0, 2.0, 0.0] and again["location"]["yaw_deg"] == 30.0
    assert again["seen"]["place"] == "hall"
    assert ToolDB().get("waste_bin")["location"]["pos"] != [1.0, 2.0, 0.0]  # the house file was not touched


# -------------------------------------------------------------------------------- tasks
def test_saved_task_is_valid_and_bad_tasks_are_caught(tmp_path, monkeypatch):
    t = tasks.load_task("clear_print_bed")
    assert tasks.validate(t) == []
    ids = [st["id"] for st in t["steps"]]
    assert len(ids) == 19 and ids.index("tuck2") < ids.index("stand_clear") < ids.index("print")
    assert {"robot_clear", "no_self_contact", "no_stray_contact"} <= set(t["success"])
    bad = {"name": "x", "scene": "print_bed", "success": ["prints_removed", "floor_is_lava"], "steps": [
        {"id": "a", "skill": "teleport", "args": {}},
        {"id": "b", "skill": "pick_tool", "args": {"itm": "wipe_pad"}},
        {"id": "b", "skill": "tuck_arms", "args": {}, "on_fail": "shrug"}]}
    errs = "\n".join(tasks.validate(bad))
    for want in ("unknown skill 'teleport'", "no parameter 'itm'", "needs 'item'", "duplicate step id b",
                 "bad on_fail 'shrug'", "unknown success check 'floor_is_lava'"):
        assert want in errs, want
    monkeypatch.setattr(tasks, "TASK_DIR", tmp_path)
    with pytest.raises(ValueError):
        tasks.save_task(bad)
    t["name"] = "copy_of_task"
    assert tasks.save_task(t).name == "copy_of_task.json"
    with pytest.raises(FileExistsError):
        tasks.save_task(t)
    with pytest.raises(ValueError, match="no task named"):
        tasks.load_task("never_saved")


# ---------------------------------------------------------------------------- OctoPrint
def test_octoprint_mock_behaves_like_the_endpoints_used():
    seen = []
    op = OctoPrintClient("http://sim", "k", transport=MockOctoPrint(on_z=seen.append))
    assert op.printer()["state"]["flags"]["operational"]
    assert op.gcode("G1 Z150 F600") == 204 and seen == [150.0]
    assert op.select_and_print("missing.gcode") == 404
    assert op.select_and_print("next_part.gcode") == 204
    assert op.job()["state"] == "Printing"
    assert op.gcode("G1 Z10") == 409 and seen == [150.0]  # busy: the head must not move
    assert [(m, p, s) for m, p, _, s in op.log][-1] == ("POST", "/api/printer/command", 409)


# ---------------------------------------------------------------------------- judgements
GOOD_JUDGEMENT = {
    "verdict": "failure", "confidence": 0.8, "summary": "The print missed the bin.",
    "steps": [{"id": "over_bin", "assessment": "problem", "evidence": "bin_cam frame: print on the floor"},
              {"id": "wipe", "assessment": "ok", "evidence": "trace: pad pressed on every row"}],
    "disagreements": ["over_bin passed its checks but the part is outside the bin"],
    "likely_causes": ["the part tumbled off the low edge"],
    "next_trials": [{"change": "hold the edge lower", "seeds": [2],
                     "overrides": [{"step_id": "over_bin", "arg": "height_above", "value_json": "0.08"}]}],
    "missing_diagnostics": [],
}


def fake_run(root: Path, name: str, seed: int, success: bool, failed=(), skill_for=None, effort=True) -> Path:
    """A run directory with the files the tools read, without running the simulator. With
    `effort`, the right wrist pitch motor sits at its limit through the over_bin step."""
    from PIL import Image

    rd = root / name
    (rd / "frames").mkdir(parents=True)
    steps = []
    for sid in ("grasp_sheet", "over_bin", "wipe"):
        ok = sid not in failed
        steps.append({"id": sid, "skill": (skill_for or {}).get(sid, sid), "args": {}, "attempt": 1, "ok": ok,
                      "failure": None if ok else "x:y", "sim_s": 1.0, "outputs": {},
                      "checks": [Check("c", ok, 1.0, 2.0, "robot").to_dict()],
                      "frames": [f"frames/000_{sid}_end_overview.png"],
                      "contacts": [{"t": 1.2, "between": ["bin_rim", "steel_sheet"], "peak_n": 3.5}] if sid == "over_bin" else [],
                      "effort": [{"motor": "right wrist pitch", "peak_share": 1.0, "peak_s": 1.04, "seconds_near_limit": 0.64}]
                      if sid == "over_bin" and effort else []})
        Image.new("RGB", (8, 6), (200, 100, 50)).save(rd / "frames" / f"000_{sid}_end_overview.png")
    report = {"task": "clear_print_bed", "task_version": 2, "author": "test", "seed": seed, "scene": "print_bed",
              "layout": {"bin_yaw_deg": 3.0}, "overrides": {}, "stopped_after": None, "aborted_at": None,
              "steps": steps, "success": success, "proxies": ["p"], "files": {}, "sim_time_s": 3.0,
              "run_dir": str(rd),
              "final_checks": [Check("prints_removed", success, {"print0": "bin"}, "all in bin").to_dict()]}
    evaluate.write_report(rd, report)
    n = 50
    z = {"t": np.linspace(0, 3, n), "sheet_flex_deg": np.linspace(0, 7, n), "pos__print0": np.zeros((n, 3)),
         "step_marks": np.array([(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]),
         "step_names": np.array(["grasp_sheet", "over_bin", "wipe"])}
    for h in ("left", "right"):
        z[f"{h}_tcp"] = np.zeros((n, 3))
        z[f"{h}_cmd"] = np.full((n, 3), 0.001)
        z[f"{h}_goal"] = np.full((n, 3), np.nan)
        z[f"{h}_opening"] = np.full(n, 0.02)
        z[f"{h}_contact"] = np.ones(n)
    z["base"] = np.c_[np.linspace(0, 0.3, n), np.zeros(n), np.zeros(n)]
    if effort:
        z["effort_names"] = np.array(["right wrist pitch", "left lift"])
        z["effort"] = np.c_[np.where((z["t"] > 1.0) & (z["t"] < 2.0), -1.0, 0.2), np.full(n, 0.1)]
    try:  # a six-frame video, one frame every half second, each a different grey
        import imageio.v2 as imageio

        for name in ("video.mp4", "video_printer_cam.mp4"):
            imageio.mimsave(rd / name, [np.full((16, 16, 3), 40 * k, np.uint8) for k in range(6)], fps=16,
                            macro_block_size=8)
        z["video_t"] = np.arange(6) * 0.5
    except Exception:  # no ffmpeg here: the tools then say the run has no video
        pass
    np.savez_compressed(rd / "traces.npz", **z)
    Image.new("RGB", (8, 6)).save(rd / "traces.png")
    (rd / "status.json").write_text(json.dumps({"state": "finished", "seed": seed, "success": success}))
    return rd


def test_judgement_schema_and_comparison_with_measured_checks(tmp_path):
    assert evaluate.check_schema(GOOD_JUDGEMENT, evaluate.JUDGEMENT_SCHEMA) == []
    bad = dict(GOOD_JUDGEMENT, verdict="fine", extra=1)
    del bad["summary"]
    errs = "\n".join(evaluate.check_schema(bad, evaluate.JUDGEMENT_SCHEMA))
    assert "'fine' not one of" in errs and "missing 'summary'" in errs and "unexpected key 'extra'" in errs
    assert evaluate.overrides_from_trial(GOOD_JUDGEMENT["next_trials"][0]) == {"over_bin": {"height_above": 0.08}}

    rd = fake_run(tmp_path, "r0", 0, success=True)  # the checks say success ...
    before = (rd / "report.json").read_text()
    cmp = evaluate.save_judgement(rd, "tester", dict(GOOD_JUDGEMENT))  # ... the judge says failure
    assert cmp == {"measured_success": True, "judge_says_success": False, "agree_on_outcome": False,
                   "steps_failed_by_checks_only": [], "steps_flagged_by_judge_only": ["over_bin"],
                   "unknown_step_ids": []}
    assert (rd / "report.json").read_text() == before  # the measured report is never edited by a judgement
    assert json.loads((rd / "judgements" / "tester.json").read_text())["_compare"] == cmp
    with pytest.raises(ValueError, match="does not match the schema"):
        evaluate.save_judgement(rd, "tester2", bad)
    with pytest.raises(ValueError, match="confidence"):
        evaluate.save_judgement(rd, "tester3", dict(GOOD_JUDGEMENT, confidence=7))


def test_report_markdown_and_summary(tmp_path):
    a = fake_run(tmp_path, "a", 0, True)
    b = fake_run(tmp_path, "b", 1, False, failed=("over_bin",))
    md = (b / "report.md").read_text()
    assert "Measured result: FAILED" in md and "FAIL c = 1.0" in md and "bin_yaw_deg 3.0" in md
    assert "what touched what" in md and "bin_rim + steel_sheet at 1.2 s (up to 3.5 N)" in md
    assert "arm motors at 90% of their limit or more in this step" in md and "right wrist pitch 100%, 0.64 s" in md
    evaluate.save_judgement(a, "tester", dict(GOOD_JUDGEMENT))
    s = evaluate.summarize([a, b, tmp_path / "missing"])
    assert s["task_runs"] == 2 and s["measured_successes"] == 1
    assert s["steps"]["over_bin"] == {"skill": "over_bin", "ok": 1, "n": 2, "failures": ["seed 1: x:y"]}
    assert s["final_checks"]["prints_removed"]["ok"] == 1
    assert s["runs"][0]["judgements"]["tester"]["agrees_with_checks"] is False
    assert "no report" in s["runs"][2]["status"]


def test_judge_prompt_picks_failed_steps_and_final_frames(tmp_path):
    rd = fake_run(tmp_path, "r", 0, False, failed=("over_bin",))
    prompt, images = evaluate.judge_inputs(rd)
    assert "Measured result: FAILED" in prompt and '"verdict"' in prompt
    names = [p.name for p in images]
    assert names[0] == "traces.png" and names[1] == "000_over_bin_end_overview.png"


# -------------------------------------------------------------- candidate skills, promotion
GOOD_SKILL = '''
import numpy as np
from homebot.core import Check, SkillResult, skill


@skill(start="hand empty", success="waved", recovery="wave again", status="candidate")
def wave(ctx, times: int = 2):
    """Wave one hand."""
    return SkillResult.from_checks([Check("waved", True, times, source="robot")])
'''


def test_candidate_lint_and_save(tmp_path, monkeypatch):
    assert skill_lib.lint_skill_code(GOOD_SKILL, "wave") == []
    errs = "\n".join(skill_lib.lint_skill_code(
        "import os\nfrom homebot.core import skill\n@skill(start='a', success='b')\ndef wave(robot):\n"
        "    return open('/etc/passwd').__class__\n", "wave"))
    for want in ("import os not allowed", 'must say status="candidate"', "needs recovery", "needs a docstring",
                 "first parameter must be ctx", "open() is not allowed", "__class__ is not allowed"):
        assert want in errs, want
    assert "syntax error" in skill_lib.lint_skill_code("def wave(:", "wave")[0]
    (tmp_path / "candidates").mkdir()
    monkeypatch.setattr(skill_lib, "HERE", tmp_path)
    assert skill_lib.save_candidate("wave", GOOD_SKILL).read_text().strip() == GOOD_SKILL.strip()
    with pytest.raises(FileExistsError):
        skill_lib.save_candidate("wave", GOOD_SKILL)
    with pytest.raises(ValueError, match="already a tested skill"):
        skill_lib.save_candidate("pick_tool", GOOD_SKILL.replace("wave", "pick_tool"))
    assert "wave" not in SKILLS  # saving a candidate does not load or run it


def test_promotion_needs_three_layouts_and_no_flagged_steps(tmp_path):
    use = {"over_bin": "tip_out"}
    runs = [fake_run(tmp_path, f"r{i}", i, True, skill_for=use) for i in range(2)]
    ev = promote.evidence("tip_out", runs)
    assert not ev["eligible"] and "used in 2 runs, need 3" in ev["problems"]
    runs.append(fake_run(tmp_path, "r2", 2, True, skill_for=use))
    assert promote.evidence("tip_out", runs)["eligible"]
    evaluate.save_judgement(runs[0], "tester", dict(GOOD_JUDGEMENT))  # a judge flags its step
    ev = promote.evidence("tip_out", runs)
    assert not ev["eligible"] and "flagged step over_bin" in ev["problems"][0]
    runs.append(fake_run(tmp_path, "r3", 3, False, failed=("over_bin",), skill_for=use))
    assert any("step over_bin failed" in p for p in promote.evidence("tip_out", runs)["problems"])


# ------------------------------------------------------------------------ model backends
def test_manual_backend_writes_prompt_and_reads_answer(tmp_path):
    rd = fake_run(tmp_path, "r", 0, True)
    with pytest.raises(LLMError, match="judge_answer.json"):
        evaluate.judge(rd, "manual")
    assert "Images to look at" in (rd / "judge_prompt.md").read_text()
    (rd / "judge_answer.json").write_text(json.dumps(GOOD_JUDGEMENT))
    j = evaluate.judge(rd, "manual", judge_name="by_hand")
    assert j["_judge"]["backend"] == "manual" and j["_compare"]["agree_on_outcome"] is False
    assert (rd / "judgements" / "by_hand.json").exists()
    with pytest.raises(LLMError, match="unknown LLM backend"):
        get_backend("abacus")


def test_local_backend_against_a_fake_openai_compatible_server(tmp_path):
    got = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got["path"] = self.path
            got["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": json.dumps(GOOD_JUDGEMENT)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rd = fake_run(tmp_path, "r", 0, True)
        llm = get_backend("local", "tiny-vision", base_url=f"http://127.0.0.1:{srv.server_port}/v1")
        text = llm.complete("judge this", images=[rd / "traces.png"])
        assert json.loads(text)["verdict"] == "failure"
        assert got["path"] == "/v1/chat/completions" and got["body"]["model"] == "tiny-vision"
        parts = got["body"]["messages"][0]["content"]
        assert parts[0] == {"type": "text", "text": "judge this"}
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    finally:
        srv.shutdown()
    with pytest.raises(LLMError, match="not reachable"):
        get_backend("local", "m", base_url="http://127.0.0.1:9/v1", timeout_s=2).complete("x")


def test_claude_code_backend_against_a_fake_claude_program(tmp_path, monkeypatch):
    """Checks the command line we build and how we read the reply, with a stand-in for
    the `claude` program. It does not show that the real Claude Code accepts it."""
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$FAKE_ARGS\"\ncat \"$FAKE_REPLY\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "args.txt"))
    monkeypatch.setenv("FAKE_REPLY", str(tmp_path / "reply.json"))
    rd = fake_run(tmp_path, "r", 0, True)
    (tmp_path / "reply.json").write_text(json.dumps({"is_error": False, "result": json.dumps(GOOD_JUDGEMENT)}))
    j = evaluate.judge(rd, "claude-code")
    assert j["verdict"] == "failure" and j["_judge"]["backend"] == "claude-code"
    args = (tmp_path / "args.txt").read_text().splitlines()
    assert args[0] == "-p" and "--json-schema" in args and "--add-dir" in args
    assert args[args.index("--tools") + 1] == "Read" and "--strict-mcp-config" in args
    assert str(rd / "traces.png") in "\n".join(args)  # it is told which images to read
    (tmp_path / "reply.json").write_text(json.dumps({"is_error": False, "result": "ignored",
                                                      "structured_output": GOOD_JUDGEMENT}))
    assert json.loads(get_backend("claude-code").complete("x", json_schema={}))["verdict"] == "failure"
    (tmp_path / "reply.json").write_text(json.dumps({"is_error": True, "result": "Not logged in"}))
    with pytest.raises(LLMError, match="Not logged in"):
        get_backend("claude-code").complete("x")
    (tmp_path / "reply.json").write_text("not json")
    with pytest.raises(LLMError, match="gave no JSON"):
        get_backend("claude-code").complete("x")


def test_anthropic_backend_request_shape_with_a_stubbed_client(tmp_path, monkeypatch):
    """Checks what we send and how stop reasons are handled, with the SDK's client
    replaced by a stub. It does not call the API."""
    anthropic = pytest.importorskip("anthropic")
    calls, replies = [], []

    class Block:
        def __init__(self, type, text=""):
            self.type, self.text = type, text

    class Resp:
        def __init__(self, stop_reason, text="", category=None):
            self.stop_reason = stop_reason
            self.content = [Block("thinking"), Block("text", text)]
            self.stop_details = type("D", (), {"category": category, "explanation": "why"})()

    class Client:
        def __init__(self):
            create = lambda **kw: (calls.append(kw), replies.pop(0))[1]  # noqa: E731
            self.beta = type("B", (), {"messages": type("M", (), {"create": staticmethod(create)})()})()

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    llm = get_backend("anthropic")
    rd = fake_run(tmp_path, "r", 0, True)
    replies[:] = [Resp("schema_enforcement_failed"), Resp("end_turn", '{"ok": 1}')]
    assert llm.complete("judge", images=[rd / "traces.png"], json_schema={"type": "object"}) == '{"ok": 1}'
    assert len(calls) == 2  # resent once after the schema failure
    kw = calls[0]
    assert kw["model"] == "claude-opus-5-6" and "thinking" not in kw and "temperature" not in kw
    assert kw["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    kinds = [b["type"] for b in kw["messages"][0]["content"]]
    assert kinds == ["text", "image", "text"] and kw["messages"][0]["content"][1]["source"]["media_type"] == "image/png"
    replies[:] = [Resp("refusal", category="cyber")]
    with pytest.raises(LLMError, match="declined"):
        llm.complete("judge")
    replies[:] = [Resp("max_tokens")]
    with pytest.raises(LLMError, match="stop_reason=max_tokens"):
        llm.complete("judge")


# ------------------------------------------------------------------------ layouts, scene
def test_layouts_differ_by_seed_and_are_usable():
    from print_bed import scene

    seen = set()
    for seed in range(30):
        a, b = scene.layout(seed), scene.layout(seed)
        assert a.describe() == b.describe()  # a seed always gives the same room
        seen.add(json.dumps(a.describe()))
        assert not scene.chassis_blocked(a, *a.start_base, margin=0.08)  # robot does not start inside the bin
        assert a.pad_xy[0] + 0.05 < a.printer_xy[0] - 0.20  # pad's stand is left of the printer
        assert scene.TABLE_X[0] + 0.05 < a.pad_xy[0] and a.bin_xy[1] < -0.2  # on the table; bin in front of it
        px, py = a.prints[0].xy
        assert -scene.SHEET_W / 2 < px < 0 and scene.SHEET_FRONT < py < scene.SHEET_FRONT + scene.SHEET_D
    assert len(seen) == 30
    nominal = scene.layout(None)
    assert nominal.printer_xy == (0.0, 0.0) and nominal.bin_yaw == 0.0
    assert scene.chassis_blocked(nominal, 0.0, 0.3, 0.0)  # on top of the table
    assert scene.chassis_blocked(nominal, scene.BIN["x"] + 0.2, scene.BIN["y"], 0.0)  # footprint over the bin
    assert not scene.chassis_blocked(nominal, 0.0, -1.0, np.pi / 2)


def test_scene_builds_and_everything_rests_where_the_layout_says():
    from homebot.scenes import SCENES

    ctx, env, rec = SCENES["print_bed"].setup(3, None)
    env.robot.wait(0.5)
    w, lay = ctx.world, env.layout
    p, R = w.pose("steel_sheet")
    S, SR = w.seat_pose("heatbed_seat")
    assert np.linalg.norm(p - S) < 0.001 and np.allclose(R, SR, atol=0.01)  # sheet sits on the turned printer
    assert abs(w.flex_deg()) < 0.5 and w.bond_intact()
    assert w.resting_on("steel_sheet") == ["print0"] and w.touching("steel_sheet", "heatbed_seat")
    assert np.linalg.norm(w.pose("wipe_pad")[0] - lay.pad_home()) < 0.003
    assert ctx.tools.get("wipe_pad")["location"]["pos"] == [round(float(v), 4) for v in lay.pad_home()]
    c, half, Rc = w.container_opening("waste_bin")
    assert np.allclose(c[:2], lay.bin_xy) and w.over_opening(c + Rc @ [0.14, 0.0, 0.3], "waste_bin")[0]
    assert not w.over_opening(c + Rc @ [0.16, 0.0, 0.3], "waste_bin")[0]
    assert not w.inside("print0", "waste_bin")
    assert np.allclose(env.robot.base_pose(), lay.start_base, atol=0.01)
    cmd, q = env.robot.commanded_tcp(), env.robot.joint_state()
    for h in env.robot.hands:  # at rest the hands sit where the commands put them
        assert np.linalg.norm(cmd[h] - env.robot.tcp_pose(h)[0]) < 0.01
    assert q[0].shape == q[1].shape == (12,)
    finals = {c.name: c.passed for c in SCENES["print_bed"].final_checks_run(
        ctx, ["prints_removed", "sheet_seated", "sheet_clean", "tool_home", "robot_clear", "no_self_contact",
              "no_stray_contact", "printing"])}
    assert finals == {"prints_removed": False, "sheet_seated": True, "sheet_clean": False, "tool_home": True,
                      "robot_clear": True, "no_self_contact": True, "no_stray_contact": True,
                      "printing": False}  # nothing done yet: must not pass


def test_a_print_is_refused_until_the_robot_stands_clear_of_the_printer():
    import mujoco

    import robot.aharobot.grasping as g
    from homebot.core import run_skill
    from homebot.robot import rot_about
    from homebot.scenes import SCENES

    ctx, env, _ = SCENES["print_bed"].setup(4, None)
    r, job = env.robot, ctx.devices["octoprint"].job
    x, y, yaw = r.base_pose()
    R = rot_about([0, 0, 1], yaw)
    # the measuring box against known geometry: the chassis front is 0.069 m ahead of the base origin
    dist, part = r.clearance_to_box(np.array([x, y, 0.1]) + R @ [0.6, 0.0, 0.0], [0.1, 0.5, 0.1], R)
    assert dist == pytest.approx(0.431, abs=0.002) and part == "base"
    assert r.clearance_to_box(np.array([x, y, 0.1]), [0.1, 0.1, 0.1], R)[0] < 0  # a box the chassis is inside
    assert run_skill(ctx, "stand_clear", {"fixture": "waste_bin"}).failure == "stand_clear:no_keep_clear_box"
    res = run_skill(ctx, "stand_clear", {"fixture": "prusa_mk3s"})  # already clear at the start: stays put
    assert res.ok and res.outputs["moved_m"] == 0.0 and res.checks[0].value > 0.3

    # Where the robot stands when it has wiped the bed and put the pad back: square in front
    # of the printer, arms folded. This is how version 2 of the task started the print.
    assert run_skill(ctx, "tuck_arms", {}).ok
    loc = ctx.tools.get("prusa_mk3s")["location"]
    Rp = rot_about([0, 0, 1], np.radians(loc["yaw_deg"]))
    front = np.array(loc["pos"]) + Rp @ [0.0, -0.435, 0.0]
    g._set_base(env.model, env.data, front[0], front[1], np.radians(loc["yaw_deg"]) + np.pi / 2)
    mujoco.mj_forward(env.model, env.data)
    r.wait(0.2)
    ctx.memory.setdefault("surface_clear", {})["steel_sheet"] = True  # as if inspect_surface had passed
    res = run_skill(ctx, "start_print", {"file": "next_part.gcode"})
    assert not res.ok and res.failure == "start:robot_in_the_way" and res.checks[0].value < -0.1
    assert "gripper" in res.checks[0].detail or "arm" in res.checks[0].detail
    assert job()["state"] != "Printing"  # nothing was sent to the printer
    assert SCENES["print_bed"].final_checks_run(ctx, ["robot_clear"])[0].passed is False

    res = run_skill(ctx, "stand_clear", {"fixture": "prusa_mk3s"})
    assert res.ok and res.outputs["clearance_before_m"] < -0.1 and 0.2 < res.outputs["moved_m"] < 0.6
    assert res.checks[0].name == "clear_of_prusa_mk3s_m" and res.checks[0].value >= 0.05 and res.checks[0].source == "robot"
    res = run_skill(ctx, "start_print", {"file": "next_part.gcode"})
    assert res.ok and job()["state"] == "Printing"
    assert SCENES["print_bed"].final_checks_run(ctx, ["robot_clear"])[0].passed is True


def test_the_robot_notices_when_its_own_arms_press_on_each_other():
    import mujoco

    from homebot.scenes import SCENES, _no_self_contact

    ctx, env, _ = SCENES["print_bed"].setup(3, None)
    r, m, d = env.robot, env.model, env.data
    r.wait(0.3)
    assert r.self_contact == {} and _no_self_contact(ctx).passed is True  # folded arms do not touch
    # Arm joints from a recorded run (layout 4, 138.5 s): the left hand has just wiped the last
    # row and starts to lift, and its arm is under the parked right wrist.
    q = [1.0014, 0.2249, 0.8589, 1.1005, -0.0159, 0.1303, 0.8122, -1.549, -0.1761, 1.7093, -0.0055, -0.0003]
    c = r.ctrl
    for k, (adr, aid) in enumerate(zip(c.qadr["r"] + c.qadr["l"], c.aids["r"] + c.aids["l"])):
        d.qpos[adr] = d.ctrl[aid] = q[k]
    mujoco.mj_forward(m, d)
    r.move_joint_targets({"left": np.array(q[6:]) + [0.04, 0, 0, 0, 0, 0]}, 0.6)  # lift the left arm 4 cm more
    hit = [v for v in r.self_contact.values() if v["parts"][0] == "left arm"]
    assert hit and {v["parts"][1] for v in hit} <= {"right arm", "right gripper"}
    worst = max(hit, key=lambda v: v["peak_n"])
    assert worst["peak_n"] > 5 and worst["links"][0] == "link_l3"
    assert worst["first_s"] <= worst["peak_s"] <= worst["last_s"] and 0 < worst["contact_s"] <= 0.61
    chk = _no_self_contact(ctx)
    assert chk.passed is False and chk.value[0]["parts"][0] == "left arm" and chk.source == "sim_state"
    r.self_contact.clear()
    r.self_contact[("link_r3", "link_r7r")] = {"parts": ["right arm", "right gripper"], "links": ["link_r3", "link_r7r"],
                                               "first_s": 1.0, "last_s": 1.1, "peak_n": 0.4, "peak_s": 1.0, "contact_s": 0.1}
    chk = _no_self_contact(ctx)  # a brush fails the run too
    assert chk.passed is False and chk.value[0]["peak_n"] == 0.4


def test_the_robot_notices_what_it_presses_on_besides_its_work():
    import mujoco

    from homebot.scenes import SCENES, _no_stray_contact

    ctx, env, _ = SCENES["print_bed"].setup(5, None)
    r, m, d = env.robot, env.model, env.data
    r.wait(0.3)
    assert r.other_contact == {} and _no_stray_contact(ctx).passed is True  # wheels on the floor do not count
    # Base pose and arm commands from a recorded run (layout 5, 13.0 s): reaching for the sheet's tabs,
    # with the part of the left hand below the fingers against the table's front edge.
    for j, v in zip(("base_x", "base_y", "base_yaw"), (0.1003, -0.2701, 1.2722)):
        d.qpos[m.joint(j).qposadr[0]] = v
    q = [0.6876, 0.4994, 1.0464, 1.3673, -0.0001, 1.5708, 0.6898, 0.433, -1.1045, 2.2921, 0.0001, -1.5708]
    c = r.ctrl
    for k, (adr, aid) in enumerate(zip(c.qadr["r"] + c.qadr["l"], c.aids["r"] + c.aids["l"])):
        d.qpos[adr] = d.ctrl[aid] = q[k]
    mujoco.mj_forward(m, d)
    r.wait(0.4)
    hit = r.other_contact[("link_l6", "table")]
    assert hit["part"] == "left arm" and hit["at"] == "table_top" and hit["peak_n"] > 2.0
    assert hit["first_s"] <= hit["peak_s"] <= hit["last_s"] and 0 < hit["contact_s"] <= 0.41
    chk = _no_stray_contact(ctx)
    assert chk.passed is False and chk.value[0]["touched"] == "table" and chk.source == "sim_state"
    # Fingers on a thing the robot handles are its work. The same thing under an arm link is not,
    # and neither are fingers on a machine.
    r.other_contact.clear()
    row = {"part": "left gripper", "link": "link_l7l", "touched": "sheet_l", "at": "sheet_l", "first_s": 1.0, "last_s": 9.0,
           "peak_n": 40.0, "peak_s": 2.0, "contact_s": 8.0}
    r.other_contact[("link_l7l", "sheet_l")] = dict(row)
    chk = _no_stray_contact(ctx)
    assert chk.passed is True and chk.value == []
    r.other_contact[("link_l6", "sheet_l")] = dict(row, part="left arm", link="link_l6")
    assert _no_stray_contact(ctx).passed is False
    r.other_contact[("link_l6", "sheet_l")]["peak_n"] = 0.4  # a brush is listed, but does not fail the run
    chk = _no_stray_contact(ctx)
    assert chk.passed is True and [v["link"] for v in chk.value] == ["link_l6"]
    r.other_contact[("link_l7l", "printer")] = dict(row, touched="printer", at="z_left", peak_n=11.2)
    assert _no_stray_contact(ctx).passed is False


def test_planning_and_moving_keep_the_robots_own_parts_apart(monkeypatch):
    import robot.aharobot.grasping as g
    from homebot.robot import CLEARANCE, CLOSE_SPEED, SELF_GUARD, SelfContactRefused, rot_about, tcp_frame
    from homebot.scenes import SCENES
    from homebot.skills import manipulation as M

    ctx, env, _ = SCENES["print_bed"].setup(3, None)
    r, m, d = env.robot, env.model, env.data
    r.wait(0.3)
    assert r.self_room() == (2 * CLEARANCE, None)  # folded arms: no two parts of the robot within 4 cm of each other

    # The wrist sits 7 cm to one side of the fingers, so which way a hand is rolled decides where the arm behind
    # it goes. For a two-hand grasp the hands are rolled so that both wrists are on the outer side.
    off = {h: r.wrist_offset(h) for h in r.hands}
    assert all(v == pytest.approx([0.072, 0.0, -0.19], abs=0.002) for v in off.values())
    pts = {"left": M.grasp_tcp(ctx, "steel_sheet", "tab_left"), "right": M.grasp_tcp(ctx, "steel_sheet", "tab_right")}
    out = M.wrists_apart(ctx, pts)
    gap = lambda poses: float(np.linalg.norm(poses["left"][0] + poses["left"][1] @ off["left"]  # noqa: E731
                                             - poses["right"][0] - poses["right"][1] @ off["right"]))
    assert np.allclose(out["left"][1], pts["left"][1]) and not np.allclose(out["right"][1], pts["right"][1])
    assert np.allclose(out["right"][1][:, 2], pts["right"][1][:, 2])  # same approach direction, rolled half a turn
    assert gap(out) == pytest.approx(gap(pts) + 0.144, abs=0.005)  # the wrists end up 14 cm further apart

    # The last line of defence: an arm command that would fold the forearm into its own shoulder is refused.
    r._guard({"right": r._home("right")})
    with pytest.raises(SelfContactRefused):
        r._guard({"right": np.array([1.0, 0.236, 1.5, -2.75, 0.0, 0.0])})
    assert r.refused["between"] == ["link_r2", "link_r4"] and r.refused["room_mm"] < SELF_GUARD * 1000
    asked = []
    with monkeypatch.context() as mp:  # and every pose move_hands commands goes through that check
        mp.setattr(r, "_guard", lambda qs: asked.append(sorted(qs)))
        p, R = r.tcp_pose("right")
        r.move_hands({"right": (p + [0.0, 0.0, 0.02], R)}, 0.3)
    assert asked and asked[0] == ["right"]

    # Planning: two poses can each be fine while the straight move between them is not.
    b = r.base_pose()
    Rb, pb = rot_about([0, 0, 1], b[2]), np.array([b[0], b[1], 0.0])

    def pose(x, y, z, yaw):
        return pb + Rb @ np.array([x, y, z]), Rb @ rot_about([0, 0, 1], yaw) @ tcp_frame([1, 0, 0], [0, 0, 1])

    A, B = pose(0.44, -0.13, 0.93, 0.3), pose(0.49, 0.16, 1.20, 0.8)
    assert r.reachable_here({"right": [A, B]}) is not None
    real, spot = r.self_room, {"at": (A[0] + B[0]) / 2}

    def crowded(dd=None):  # as if the right hand had 1 mm of room within 4 cm of one spot
        if dd is not None and np.linalg.norm(g.tcp_pose(m, dd, "r")[0] - spot["at"]) < 0.04:
            return 0.001, ("link_r5", "link_l6")
        return real(dd)

    with monkeypatch.context() as mp:
        mp.setattr(r, "self_room", crowded)
        assert r.reachable_here({"right": [A]}) is not None and r.reachable_here({"right": [B]}) is not None
        assert r.reachable_here({"right": [A, B]}) is None  # the spot is half way between the two
        assert r.last_unreachable.startswith("path: self_room on the way to pose 1")
        # How the hand gets to its first pose is the skill's business, unless it says it goes straight there.
        spot["at"] = (r.tcp_pose("right")[0] + B[0]) / 2
        assert r.reachable_here({"right": [B]}) is not None
        assert r.reachable_here({"right": [B]}, straight_in=True) is None
        assert r.last_unreachable.startswith("path: self_room on the way to pose 0")
    far = (A[0] + Rb @ np.array([0.3, 0.0, 0.0]), A[1])  # out of reach from here: the base has to move
    assert r.reachable_here({"right": [far]}) is None
    plan = r.plan({"right": [far]}, near=far[0][:2], radii=(0.46,), yaw_offsets=(0,), facing=b[2])
    assert plan is not None and plan.travel > 0.1 and r.path_to(*plan.base) is not None

    # The gripper closes at a limited speed. Commanded shut in one step the fingers reach 1 m/s, which is 2 mm
    # per physics step: enough to end up inside the sheet's 1.2 mm tab and be thrown out again with over 1 kN.
    dof, fastest, prev = m.joint("joint_l7r").dofadr[0], [0.0], r.ctrl.on_step

    def watch(mm, dd):
        prev(mm, dd)
        fastest[0] = max(fastest[0], abs(float(dd.qvel[dof])))

    r.ctrl.on_step = watch
    r.set_gripper("left", 0.07)
    fastest[0] = 0.0
    r.close_gripper("left")
    assert 0.5 * CLOSE_SPEED < fastest[0] < 1.5 * CLOSE_SPEED and r.gripper_opening("left") < 0.001


def test_a_parked_arm_only_folds_in_when_its_way_is_clear():
    import mujoco

    import robot.aharobot.grasping as g
    from homebot.core import run_skill
    from homebot.robot import rot_about
    from homebot.scenes import SCENES

    ctx, env, _ = SCENES["print_bed"].setup(2, None)
    r, m, d = env.robot, env.model, env.data
    r.wait(0.3)
    assert r.park("right") and r.parked == {"right"} and r.can_unpark("right") and r.can_unpark("left")
    # Stand in front of the printer, a little to the right of its middle: nothing is within 2 cm of the robot, but
    # the printer's frame is in the way of the parked arm's swing back to the front (layout 2 of the task, where
    # the arm used to be swung in regardless and jammed against the frame).
    loc = ctx.tools.get("prusa_mk3s")["location"]
    yaw_p = np.radians(loc["yaw_deg"])
    spot = np.array(loc["pos"]) + rot_about([0, 0, 1], yaw_p) @ [0.1, -0.4, 0.0]
    base = (float(spot[0]), float(spot[1]), float(yaw_p + np.pi / 2))
    back = (base[0] - 0.1 * np.cos(base[2]), base[1] - 0.1 * np.sin(base[2]), base[2])
    assert r.near_things(base) == {} and not r.can_unpark("right", base) and r.can_unpark("right", back)
    g._set_base(m, d, *base)
    mujoco.mj_forward(m, d)
    r.wait(0.2)
    err = r.retract()  # folds what it can and leaves the blocked arm where it is, touching nothing
    assert r.parked == {"right"} and err["right"] > 1.0 and err["left"] < 0.05 and r.self_contact == {}
    res = run_skill(ctx, "tuck_arms", {})  # the skill backs the base away until the arm has room, then folds it
    assert res.ok and r.parked == set() and r.self_contact == {}
    assert res.checks[0].name == "parked_arms_folded_in" and res.checks[0].value == pytest.approx(0.1)
    assert np.hypot(r.base_pose()[0] - base[0], r.base_pose()[1] - base[1]) == pytest.approx(0.1, abs=0.015)
    assert all(c.passed for c in res.checks) and {c.name for c in res.checks} >= {"left_joint_error", "right_joint_error"}
    res = run_skill(ctx, "tuck_arms", {})  # nothing parked: no extra check, no driving
    assert res.ok and [c.name for c in res.checks] == ["left_joint_error", "right_joint_error"]


def test_recorder_logs_what_touched_what_and_films_two_views(tmp_path):
    from homebot.core import SkillResult
    from homebot.scenes import SCENES

    ctx, env, rec = SCENES["print_bed"].setup(3, tmp_path / "run")
    r, m = env.robot, env.model
    assert r.describe_body(m.body("link_l7l").id) == "left gripper" and r.describe_body(m.body("link_r3").id) == "right arm"
    assert r.describe_body(m.body("base_link").id) == "base" and r.describe_body(m.body("sheet_l").id) is None
    rec.step_begin("rest", "wait", {})
    r.wait(0.4)
    rec.step_end("rest", SkillResult(True))
    assert rec.contacts.get("rest", []) == []  # the sheet resting on the bed and the pad on its stand are not news
    rec.step_begin("drop", "wait", {})  # put the wiping pad in the air over the bed and let it fall
    j = m.body("wipe_pad").jntadr[0]
    env.data.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 3] = ctx.world.seat_pose("heatbed_seat")[0] + [0.0, 0.0, 0.06]
    env.data.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0.0
    r.wait(0.6)
    rec.step_end("drop", SkillResult(True))
    hit = [c["between"] for c in rec.contacts["drop"]]
    assert hit and all("wipe_pad" in pair for pair in hit)  # only the new contacts, named readably
    assert max(c["peak_n"] for c in rec.contacts["drop"]) > 0.1  # with the largest force seen (N)
    assert any(set(pair) & {"sheet_l", "sheet_r", "print0"} for pair in hit)
    assert all(0.3 < c["t"] <= float(env.data.time) for c in rec.contacts["drop"])
    # how hard each arm motor works, as a share of its limit: nothing is near its limit at rest
    eff = r.joint_effort()
    assert list(eff)[:2] == ["right lift", "right shoulder"] and len(eff) == 12 and "left wrist pitch" in eff
    assert all(abs(v) < 0.5 for v in eff.values()) and abs(eff["right lift"]) > 0.01  # the lift carries the arm
    assert rec.effort == {"rest": [], "drop": []}
    out = rec.finish()
    z = np.load(tmp_path / "run" / "traces.npz")
    assert len(z["video_t"]) >= 3 and list(z["step_names"]) == ["rest", "drop"]
    assert z["effort"].shape == (len(z["t"]), 12) and list(z["effort_names"]) == list(eff)
    if out.get("video") == "video.mp4":  # with ffmpeg: one file per video camera, the same number of frames
        import imageio.v2 as imageio

        assert out["videos"] == {"overview": "video.mp4", "printer_cam": "video_printer_cam.mp4"}
        n = [imageio.get_reader(tmp_path / "run" / f).count_frames() for f in out["videos"].values()]
        assert n[0] == n[1] == len(z["video_t"])


def test_motors_near_their_limit_are_listed_with_how_long():
    from homebot.recorder import TRACE_HZ, effort_near_limit

    t = np.arange(50) / TRACE_HZ
    eff = np.zeros((50, 3))
    eff[:, 0] = 0.5  # works, never near its limit
    eff[10:35, 1] = -1.0  # at its limit for a second, pushing the other way
    eff[20, 2] = 0.95  # one sample: a quick move
    out = effort_near_limit(["a", "b", "c"], t, eff)
    assert [e["motor"] for e in out] == ["b", "c"]  # longest first; "a" is not listed
    assert out[0] == {"motor": "b", "peak_share": 1.0, "peak_s": 0.4, "seconds_near_limit": 1.0}
    assert out[1]["seconds_near_limit"] == 0.04 and out[1]["peak_s"] == 0.8
    assert effort_near_limit(["a"], [], np.zeros((0, 1))) == []


def test_a_hand_pushed_off_by_its_own_fingers_closing_fails_the_grasp():
    from types import SimpleNamespace

    from homebot.skills.manipulation import after_closing_checks

    where = {"left": np.array([0.1, 0.2, 0.9]), "right": np.array([0.3, 0.2, 0.9])}
    ctx = SimpleNamespace(robot=SimpleNamespace(tcp_pose=lambda h: (where[h], np.eye(3))))
    goals = {"left": [0.1, 0.2, 0.9005], "right": [0.3, 0.2233, 0.9]}  # 0.5 mm and 23.3 mm away
    left, right = after_closing_checks(ctx, goals)
    assert (left.name, left.passed, left.value, left.threshold) == ("left_tcp_error_after_closing_mm", True, 0.5, 4.0)
    assert right.passed is False and right.value == 23.3 and right.source == "robot"
    # both grasp skills measure it
    import inspect

    from homebot.skills import manipulation

    for fn in (manipulation.two_hand_grasp, manipulation.pick_tool):
        src = inspect.getsource(fn)
        assert src.index("close_gripper") < src.index("after_closing_checks")


def test_chassis_keep_out_is_an_exact_overlap_test():
    sys.path.insert(0, str(REPO / "sim" / "print_bed"))
    from print_bed import scene

    lay = scene.layout(2)  # the layout where the base clipped the turned bin
    assert scene.chassis_blocked(lay, -0.444, -0.866, 1.468)  # where it stalled; a 25-point test called this clear
    assert not scene.chassis_blocked(lay, *lay.start_base)
    assert scene.chassis_blocked(lay, 0.0, 0.2, np.pi / 2)  # under the table
    # agrees with brute force on a dense grid of footprint points
    rng = np.random.default_rng(1)
    (x0, x1), (y0, y1) = scene.CHASSIS
    pts = np.array([[a, b] for a in np.linspace(x0, x1, 40) for b in np.linspace(y0, y1, 40)])
    wrong = 0
    for _ in range(400):
        x, y, yaw = rng.uniform(-1.5, 1.0), rng.uniform(-1.6, 0.3), rng.uniform(-3.2, 3.2)
        c, s_ = np.cos(yaw), np.sin(yaw)
        w = np.stack([x + c * pts[:, 0] - s_ * pts[:, 1], y + s_ * pts[:, 0] + c * pts[:, 1]], 1)
        m = 0.03
        table = np.any((w[:, 1] > scene.TABLE_Y[0] - m) & (w[:, 0] > scene.TABLE_X[0] - m) & (w[:, 0] < scene.TABLE_X[1] + m))
        cb, sb = np.cos(lay.bin_yaw), np.sin(lay.bin_yaw)
        dx, dy = w[:, 0] - lay.bin_xy[0], w[:, 1] - lay.bin_xy[1]
        bin_ = np.any((np.abs(cb * dx + sb * dy) < scene.BIN["w"] / 2 + m) & (np.abs(-sb * dx + cb * dy) < scene.BIN["d"] / 2 + m))
        wrong += bool(table or bin_) != scene.chassis_blocked(lay, x, y, yaw)
    assert wrong <= 4  # only grazing cases, which the point grid misses


def test_routes_are_checked_with_the_robots_real_shape_and_stop_instead_of_pushing():
    from homebot.scenes import SCENES

    ctx, env, rec = SCENES["print_bed"].setup(2, None)
    r, lay = env.robot, env.layout
    start = r.base_pose()
    assert r.near_things(start) == {}  # nothing within the clearance where it starts
    assert r.route_clear([(start[0], start[1] - 0.2, start[2])])[0]  # backing off is free
    # a straight line through the bin is not, and the reason names what is in the way
    beyond = (lay.bin_xy[0] - 0.9, lay.bin_xy[1], start[2])
    through = [(lay.bin_xy[0] + 0.5, lay.bin_xy[1], start[2]), beyond]
    ok, why = r.route_clear(through)
    assert not ok and "bin" in why["between"]
    # path_to goes around it: every leg is a pure turn or a pure straight move, and the whole route is clear
    path = r.path_to(*beyond)
    assert path is not None and r.route_clear(path)[0]
    pts = [start] + path
    for a, b in zip(pts, pts[1:]):
        moved, turned = np.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6, abs(b[2] - a[2]) > 1e-6
        assert not (moved and turned)
    # a goal under the table has no route: the base does not move and says why
    assert r.drive_to(0.0, 0.2, np.pi / 2) is False
    assert r.last_drive["stopped"] == "no clear route" and np.allclose(r.base_pose(), start, atol=1e-3)
    # a short clear drive arrives
    assert r.drive_to(start[0], start[1] - 0.15, start[2]) is True and r.last_drive["arrived"]


def test_wipe_area_keeps_the_pad_off_the_locating_pins():
    sys.path.insert(0, str(REPO / "sim" / "print_bed"))
    from print_bed import scene

    db = ToolDB()
    f = db.feature("steel_sheet", "surface")
    rear_edge_of_wipe_area = f["center"][1] + f["half_size"][1]  # sheet frame
    pin_front = (scene.SHEET_FRONT + scene.SHEET_D - scene.NOTCH_D / 2 - scene.PIN_R) - scene.SHEET_CENTER[1]
    assert pin_front - rear_edge_of_wipe_area >= 0.008
    assert SKILLS["wipe_area"].describe()["params"]["margin"]["default"] == 0.0  # no overrun past the surface


# ---------------------------------------------------------------------------- MCP tools
def test_mcp_tools_through_a_client(tmp_path, monkeypatch):
    mcp = pytest.importorskip("mcp")
    if not hasattr(mcp, "Client"):
        pytest.skip("needs mcp >= 2 for the in-memory client")
    import homebot.mcp_server as ms

    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(ms, "RUNS_DIR", runs)
    (tmp_path / "candidates").mkdir()
    monkeypatch.setattr(skill_lib, "HERE", tmp_path)
    monkeypatch.setattr(ms, "REPO", tmp_path)
    a = fake_run(runs, "20261229-000001_clear_print_bed_s0", 0, True)
    b = fake_run(runs, "20261229-000002_clear_print_bed_s1", 1, False, failed=("over_bin",), effort=False)

    async def go():
        async with mcp.Client(ms.server) as c:
            async def call(tool_name, **args):
                return await c.call_tool(tool_name, args)

            def data(r):
                assert not r.is_error, r.content[0].text
                return json.loads(r.content[0].text) if len(r.content) == 1 else [json.loads(x.text) for x in r.content]

            names = sorted(t.name for t in (await c.list_tools()).tools)
            assert names == sorted([
                "list_skills", "describe_skill", "propose_skill", "find_house_tools", "get_house_tool",
                "update_house_tool_location", "list_scenes", "list_tasks", "get_task", "validate_task", "save_task",
                "start_runs", "run_status", "list_runs", "get_report", "get_frames", "get_video_frames",
                "get_trace_plot", "get_trace_stats", "judgement_schema", "submit_judgement", "compare_runs"])
            assert "promote" not in " ".join(names)  # promotion is a person's command, not a tool

            r = await call("describe_skill", name="hold_over")
            assert "inset" in data(r)["params"]
            r = await call("describe_skill", name="teleport")
            assert r.is_error and "unknown skill 'teleport'" in r.content[0].text  # the reason reaches the model
            r = await call("validate_task", task={"name": "x", "scene": "print_bed", "steps": [
                {"id": "a", "skill": "teleport", "args": {}}], "success": []})
            assert data(r)["ok"] is False and "unknown skill" in data(r)["errors"][0]
            r = await call("get_house_tool", item_id="wipe_pad")
            assert data(r)["grasp_points"]["side"]["approach"] == [0, 1, 0]

            for bad in ("../..", "/etc", "nope"):
                r = await call("get_report", run_id=bad)
                assert r.is_error and "unknown run" in r.content[0].text
            r = await call("get_report", run_id=b.name)
            assert "Measured result: FAILED" in r.content[0].text
            r = await call("get_report", run_id=b.name, step_id="over_bin")
            attempt = json.loads(r.content[0].text)["attempts"][0]
            assert attempt["failure"] == "x:y" and attempt["contacts"][0]["between"] == ["bin_rim", "steel_sheet"]
            r = await call("get_frames", run_id=a.name, step_id="over_bin")
            assert [x.type for x in r.content] == ["text", "image"] and r.content[1].mime_type == "image/png"
            r = await call("get_trace_plot", run_id=a.name)
            assert r.content[1].type == "image"
            st = data(await call("get_trace_stats", run_id=a.name, step_id="over_bin"))["over_bin"]
            assert st["left_tracking_error_mm"]["max"] == pytest.approx(1.7, abs=0.1) and st["left_holding_fraction"] == 1.0
            assert "left_end_distance_to_goal_mm" not in st  # no move goal recorded in the fake traces
            assert (st["from_s"], st["to_s"]) == (1.0, 2.0) and 1.0 <= st["left_tracking_error_mm"]["worst_at_s"] <= 2.0
            assert st["base_moved_m"] == pytest.approx(0.1, abs=0.02)
            # which motor worked hardest, and which were at their limit and for how long
            assert st["highest_motor_effort"] == {"motor": "right wrist pitch", "share_of_limit": 1.0,
                                                  "at_s": st["highest_motor_effort"]["at_s"]}
            assert 1.0 < st["highest_motor_effort"]["at_s"] < 2.0
            near = st["motors_near_limit"]
            assert [e["motor"] for e in near] == ["right wrist pitch"] and near[0]["seconds_near_limit"] > 0.5
            st = data(await call("get_trace_stats", run_id=a.name, step_id="wipe"))["wipe"]
            assert st["highest_motor_effort"]["share_of_limit"] == 0.2 and st["motors_near_limit"] == []
            st = data(await call("get_trace_stats", run_id=b.name, step_id="over_bin"))["over_bin"]
            assert "highest_motor_effort" not in st  # a run recorded before motor effort was traced
            if (a / "video.mp4").exists():  # frames from the middle of a step, by simulated time
                r = await call("get_video_frames", run_id=a.name, times_s=[1.1, 2.4])
                assert [x.type for x in r.content] == ["text", "image", "text", "image"]
                assert r.content[0].text == "t = 1.00 s:" and r.content[2].text == "t = 2.50 s:"
                r = await call("get_video_frames", run_id=a.name, times_s=[])
                assert r.is_error and "at least one time" in r.content[0].text
                r = await call("get_video_frames", run_id=a.name, times_s=[0.4], camera="printer_cam")
                assert [x.type for x in r.content] == ["text", "image"] and r.content[0].text == "t = 0.50 s:"
                r = await call("get_video_frames", run_id=a.name, times_s=[0.4], camera="../x")
                assert r.is_error and "it has: ['overview', 'printer_cam']" in r.content[0].text
            (runs / "running").mkdir()  # a trial that has started but not finished
            r = await call("get_video_frames", run_id="running", times_s=[1.0])
            assert r.is_error and "has not finished" in r.content[0].text
            (runs / "running").rmdir()

            r = await call("submit_judgement", run_id=a.name, judgement=GOOD_JUDGEMENT, judge="unit test / model x")
            assert data(r)["agree_on_outcome"] is False and data(r)["steps_flagged_by_judge_only"] == ["over_bin"]
            assert (a / "judgements" / "unit_test___model_x.json").exists()
            r = await call("submit_judgement", run_id=a.name, judgement={"verdict": "success"}, judge="x")
            assert r.is_error and "does not match the schema" in r.content[0].text
            cmp = data(await call("compare_runs", run_ids=[a.name, b.name]))
            assert cmp["measured_successes"] == 1 and cmp["steps"]["over_bin"]["ok"] == 1
            runs_listed = data(await call("list_runs"))
            assert [x["run_id"] for x in runs_listed] == [b.name, a.name] and runs_listed[1]["judgements"]

            r = await call("propose_skill", name="wave", code=GOOD_SKILL)
            assert data(r)["status"] == "candidate" and data(r)["runnable_now"] is False
            r = await call("propose_skill", name="bad", code="import os\n")
            assert r.is_error and "import os not allowed" in r.content[0].text

            r = await call("start_runs", task="clear_print_bed", seeds=[0, 1, 2, 3, 4, 5, 6])
            assert r.is_error and "at most" in r.content[0].text  # no stampede on the LAN computer
            r = await call("start_runs", task="clear_print_bed", seeds=[0], overrides={"nope": {"a": 1}})
            assert r.is_error and "no such step id" in r.content[0].text

    asyncio.run(go())


def test_slerp_between_poses_that_differ_only_by_rounding():
    from homebot.robot import _slerp, rot_about

    R = rot_about([0.3, -0.5, 0.8], 1.1)
    for eps in (1e-12, 1e-10):  # not quite a rotation any more, and no axis to turn about
        out = _slerp(R, R * (1 - eps), 0.5)
        assert np.isfinite(out).all() and np.allclose(out, R, atol=1e-6)
    half = _slerp(np.eye(3), rot_about([0, 0, 1], 0.8), 0.5)
    assert np.allclose(half, rot_about([0, 0, 1], 0.4))


def test_magnet_lets_go_of_a_peeled_sheet():
    from print_bed.env import PrintBedEnv

    env = PrintBedEnv(0)
    a, q = env.model.actuator("magnet").id, env.model.joint("sheet_free").qposadr[0]
    assert env.data.ctrl[a] > 0.9  # flat on the bed
    import mujoco

    env.data.qpos[q + 2] += scene_half_depth_sin(12)
    w = np.radians(12) / 2
    mujoco.mju_mulQuat(env.data.qpos[q + 3:q + 7], env.data.qpos[q + 3:q + 7].copy(), np.array([np.cos(w), -np.sin(w), 0, 0]))
    mujoco.mj_kinematics(env.model, env.data)
    env._update_magnet()
    assert 0.02 < env.data.ctrl[a] < 0.12


def scene_half_depth_sin(deg):
    from print_bed import scene

    return scene.SHEET_D / 2 * np.sin(np.radians(deg))


def test_a_step_that_crashed_fails_the_run_though_the_task_went_on(tmp_path, monkeypatch):
    from types import SimpleNamespace as Like

    from homebot import core, scenes, tasks

    def crash(ctx):
        """Crash."""
        raise NameError("play")

    def fine(ctx):
        """Work."""
        return core.SkillResult(True, [])

    for f in (crash, fine):
        monkeypatch.setitem(core.SKILLS, f.__name__, core.Skill(f.__name__, f, "", "", "", "", "any", "tested", ()))
    env = Like(data=Like(time=0.0), robot_name="x")
    scene = Like(setup=lambda *a: (core.Context(robot=Like(), world=None, tools=None), env, None), final_checks={"calm": None}, proxies=[],
                 final_checks_run=lambda ctx, names: [core.Check("calm", True)])
    monkeypatch.setitem(scenes.SCENES, "nowhere", scene)
    monkeypatch.setattr(tasks, "validate", lambda t: [])

    def run(*steps, n=iter(range(9))):
        return tasks.run_task(dict(name="t", scene="nowhere", steps=list(steps), success=["calm"]), run_dir=tmp_path / str(next(n)), record=False)

    play, tuck = dict(id="play", skill="crash", on_fail="continue"), dict(id="tuck", skill="fine")
    r = run(play, tuck)
    assert not r["success"] and r["failed_steps"] == ["play"] and r["steps"][0]["failure"].startswith("exception:NameError") and r["steps"][1]["ok"]
    assert run(play, {**tuck, "recovers": ["play"]})["success"]
    assert run(tuck)["success"]
