"""robot/aharobot/self_check.py: the robot touching itself fails a run, and tools/batch.py: stopping early and grouping failures."""
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot/aharobot"), str(ROOT / "tools")]
import batch  # noqa: E402
import failures  # noqa: E402
import variants  # noqa: E402
from aharobot_utils import Controller  # noqa: E402
from self_check import GUARD, TooClose, TouchedItself  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return variants.attach("<mujoco><worldbody><geom type='plane' size='5 5 .1'/></worldbody></mujoco>", "tall_onepost").compile()


def sweep(m, monkeypatch, mode, change, side="r", log=None):
    """Take one arm from home to other joints in 2 s, without asking anyone."""
    monkeypatch.setenv("HOMEBOT_SELF_CHECK", mode)
    if log:
        monkeypatch.setenv("HOMEBOT_FAIL_LOG", str(log))
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost")
    c = Controller(m, d)
    c.run(0.1)
    c.self_check.step = "swing"
    a = d.ctrl[c.aids[side]].copy()
    b = a.copy()
    for k, v in change.items():
        b[k] = v
    try:
        for k in range(1000):
            d.ctrl[c.aids[side]] = a + (b - a) * min(1, k / 800)
            c.step()
    except (TooClose, TouchedItself) as e:
        return c, e
    return c, None


INTO_CARRIAGE = {1: 1.5, 2: 1.5, 3: 2.6}


def test_an_ordinary_move_is_clean(model, monkeypatch):
    c, e = sweep(model, monkeypatch, "refuse", {1: 0.6, 4: 0.3})
    assert e is None and c.self_check.summary()["ok"] and not c.self_check.refused


def test_record_goes_on(model, monkeypatch):
    c, e = sweep(model, monkeypatch, "record", INTO_CARRIAGE)
    assert e is None and ("link_r1", "link_r4") in c.self_check.touched and c.self_check.refused
    row = c.self_check.touched["link_r1", "link_r4"]
    assert row["peak_n"] > 2 and row["contact_s"] <= row["last_s"] - row["first_s"] + 0.01


def test_stop_ends_at_the_first_touch_and_keeps_the_end(model, monkeypatch, tmp_path):
    log = tmp_path / "seed_0/failures.jsonl"
    log.parent.mkdir()
    c, e = sweep(model, monkeypatch, "stop", INTO_CARRIAGE, log=log)
    assert isinstance(e, TouchedItself) and len(c.self_check.touched) == 1
    with pytest.raises(TouchedItself):  # a chore that swallows the first one gets no further
        c.step()
    note, = [json.loads(x) for x in log.read_text().splitlines()]
    assert note["check"] == "no_self_contact" and note["step"] == "swing" and note["parts"] == ["link_r1", "link_r4"]
    failures.save()  # as at the end of the program
    m, t, q, _ = failures.load(log.parent, note["motion"])
    assert m.nq == model.nq and len(t) > 10 and len(q) == len(t) and abs(t[-1] - note["at_s"]) < 0.1


def test_motion_is_only_kept_for_scenes_with_a_failure(model, monkeypatch, tmp_path):
    log = tmp_path / "seed_0/failures.jsonl"
    log.parent.mkdir()
    sweep(model, monkeypatch, "stop", {1: 0.6}, log=log)
    failures.save()
    assert not list(log.parent.iterdir())


def test_refuse_stops_before_touching(model, monkeypatch):
    c, e = sweep(model, monkeypatch, "refuse", INTO_CARRIAGE)
    assert isinstance(e, TooClose) and not c.self_check.touched
    told = mujoco.MjData(model)
    told.qpos[:] = c.d.qpos
    told.qpos[c.qadr["r"]] = c.d.ctrl[c.aids["r"]]
    assert c.self_check.gap(told)[0] >= GUARD - 0.001


@pytest.mark.parametrize("side, way", [("r", -1), ("l", 1)])
def test_wrist_against_gripper_is_seen_though_the_model_leaves_it_out(model, monkeypatch, side, way):
    c, e = sweep(model, monkeypatch, "stop", {4: way * 1.2, 5: -1.0}, side)
    assert isinstance(e, TouchedItself) and (f"link_{side}4", f"link_{side}6") in c.self_check.touched
    c, e = sweep(model, monkeypatch, "stop", {4: way * 0.4, 5: -1.0}, side)  # bent less: free, as the detailed meshes are
    assert e is None


def test_hopeless():
    assert batch.hopeless(3, 3, 50, 0.9) and not batch.hopeless(2, 3, 50, 0.9)
    assert batch.hopeless(6, 10, 50, 0.9) and not batch.hopeless(2, 10, 50, 0.9)
    assert "can't be reached" in batch.hopeless(2, 3, 10, 0.9)


def test_batch_stops_groups_and_names_runs_to_look_at(tmp_path):
    chore = tmp_path / "chore.py"
    chore.write_text(f"import sys\nsys.path.insert(0, {str(ROOT / 'robot/aharobot')!r})\nimport failures\ns = int(sys.argv[1])\n"
                     "if s % 2:\n    failures.note('dropped', 'to rack', ['mug'], at_s=s)\n    sys.exit(1)\nsys.exit(3 if s == 4 else 0)\n")

    env = {**os.environ, "HOMEBOT_TALLY": str(tmp_path / "tally"), "HOMEBOT_SHARED": str(tmp_path)}

    def go(*more):
        return subprocess.run([sys.executable, str(ROOT / "tools/batch.py"), "--out", str(tmp_path / "o"), *more, "--", sys.executable, str(chore), "{seed}"], capture_output=True, text=True, env=env)

    r = go("--seeds", "0-49", "--jobs", "4")
    assert r.returncode == 1 and "**4 of 10 passed, 40 of 50 not run**" in r.stdout
    assert "| dropped | to rack | mug | 5 | 1 3 5 7 9 |" in r.stdout
    assert "seed 4 (no reason noted)" in r.stdout and "seed 1 (failed: dropped, to rack)" in r.stdout and "seed 0 (passed)" in r.stdout
    assert "5 &times; dropped" in (tmp_path / "failures_o.html").read_text()
    t = subprocess.run([sys.executable, str(ROOT / "tools/batch.py"), "--tally"], capture_output=True, text=True, env=env).stdout
    assert "| dropped | mug | 5 | o |" in t
    assert go("--seeds", "0,2,6", "--target", "1").returncode == 0
    assert "the test itself may be wrong" in go("--seeds", "1,3,5").stdout


def steps(*those):
    return [dict(id=i, ok=ok, failure=None if ok else "x") for i, ok in those]


@pytest.mark.parametrize("ran, lost", [
    ([("play", False), ("tuck", True)], ["play"]),
    ([("play", False), ("play", True)], []),
    ([("play", True), ("play", False)], ["play"]),
    ([("tidy.mug.pick", False), ("tidy.mug.2.pick", True)], []),
    ([("tidy.mug.pick", False), ("tidy_again.sock.pick", True)], ["tidy.mug.pick"]),
    ([("tidy.mug.pick", False), ("check", False), ("tidy_again.mug.pick", True)], []),
    ([("check", False), ("tidy_again.mug.pick", True), ("tidy_again.mug.put", False)], ["check", "tidy_again.mug.put"]),
    ([("check", False)], ["check"]),
])
def test_a_failed_step_counts_unless_something_later_made_up_for_it(ran, lost):
    assert [s["id"] for s in failures.unrecovered(steps(*ran), {"tidy_again": ["tidy", "check"]})] == lost


@pytest.mark.parametrize("log, notes, ok, passed", [
    ("fine\n", "", None, True),
    ("seed 21: SUCCESS | back_off:ok play:FAIL tuck:ok | calm=PASS | x\n", "", None, False),
    ("seed 21: SUCCESS | play:FAIL play:ok | calm=PASS | x\n", "", None, True),
    ("play False exception:NameError: x 3.0 s simulated, 2 s to run\n", "", None, False),
    ("Traceback (most recent call last):\n  File x\n    y\nNameError: y\ndone\n", "", "done", False),
    ("Exception ignored in: <f>\nTraceback (most recent call last):\n  File x\n    y\nEGLError: y\ndone\n", "", None, True),
    ("done\n", '{"check": "dropped"}', None, False),
    ("done\n", '{"check": "dropped"}', "done", True),
    ("done\n", '{"check": "no_self_contact"}', "done", False),
])
def test_exit_code_0_is_not_enough_to_pass(tmp_path, log, notes, ok, passed):
    (tmp_path / "log").write_text(log)
    if notes:
        (tmp_path / "failures.jsonl").write_text(notes + "\n")
    got = batch.verdict(tmp_path, 0, ok)
    assert got["passed"] is passed and (got["why"] is None) is passed


def test_a_task_is_grouped_by_the_first_step_that_stayed_failed(monkeypatch):
    from homebot import tasks

    def step(name, ok, end, **args):
        return dict(id=name, ok=ok, failure=None if ok else "x:why", checks=[] if ok else [dict(name=name + "_check", passed=False, detail="")], args=args, sim_s=2.0, end_s=end)

    steps = [step("grasp", False, 2.0), step("grasp", True, 4.0), step("flex", False, 6.0, item="sheet", hand="left"), step("look", False, 9.0)]
    got = tasks.note_failure(dict(steps=steps, aborted_at="look", final_checks=[dict(name="clean", passed=False, value=None)]))
    assert (got["check"], got["step"], got["parts"], got["from_s"], got["then"]) == ("flex_check", "flex", ["link_l6", "sheet"], 4.0, ["look", "clean"])
    touch = dict(name="no_self_contact", passed=False, value=[dict(links=["link_l1", "link_l6"], first_s=3.0, peak_n=5.0)])
    assert tasks.note_failure(dict(steps=steps, aborted_at="look", final_checks=[touch]))["step"] == "grasp"
