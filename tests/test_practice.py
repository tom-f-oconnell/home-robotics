"""Practice sessions (homebot/practice). PRACTICE_SLOW=1 adds sessions with the simulated stand-in, on two robot designs."""

import json
import os

import numpy as np
import pytest

from homebot.practice import choose, record, review
from homebot.practice.robot_api import OnlySensors

ROBOTS = ("tall_stock_gripper", "pitch")


# ---------------------------------------------------------------- without a simulator
def make(root, n, outcome="moved", flags=(), session="s0", strategy="random", task="laundry", depth=0.02, item=None, **more):
    d = root / session / f"{n:04d}"
    (d / "stills").mkdir(parents=True)
    for f in ("depth_head.npz", "head.mp4", "traces.npz", "stills/00_before_head.png", "stills/01_lifted_head.png"):
        (d / f).write_bytes(b"x" * 1000)
    a = dict(id=f"{session}/{n:04d}", task=task, item=item, robot="pitch", strategy=strategy, outcome=outcome, flags=list(flags), evidence={},
             considered=[dict(features=dict(depth=depth, opening=0.1)), dict(features=dict(depth=0.05, opening=0.08))], chosen=0, **more)
    record.write_json(d / "attempt.json", a)
    return d


def test_session_cannot_reach_the_simulator():
    class Sim:
        d = "the truth"
        name = "x"

        def look(self, camera):
            return camera

    r = OnlySensors(Sim())
    assert r.look("head") == "head"
    for hidden in ("d", "m", "sim", "planner"):
        with pytest.raises(AttributeError):
            getattr(r, hidden)


def test_trim_keeps_problems_and_asks_first(tmp_path):
    good = [make(tmp_path, k) for k in range(30)]
    bad = make(tmp_path, 40, "slipped")
    near = make(tmp_path, 41, flags=["losing_grip"])
    labelled = make(tmp_path, 42, label=dict(outcome="moved"))
    record.trim(tmp_path, 1.0)
    assert all((d / "head.mp4").exists() for d in good)  # without apply nothing goes
    log = record.trim(tmp_path, 1.0, apply=True)
    assert "short_by_gb" in log[-1]
    for d in (bad, near, labelled):
        assert len(list(d.rglob("*.*"))) == 6
    kept = [d for d in good if (d / "head.mp4").exists()]
    assert 1 <= len(kept) <= 8
    for d in good:
        assert (d / "attempt.json").exists() and (d / "stills/00_before_head.png").exists()


def test_trim_takes_the_bulky_parts_first(tmp_path):
    for k in range(10):
        make(tmp_path, k)
    record.trim(tmp_path, 3000 / 1e9, apply=True)
    assert len(list(tmp_path.rglob("depth_head.npz"))) == 7
    assert len(list(tmp_path.rglob("*.mp4"))) == 10


def test_learning_prefers_what_worked(tmp_path, monkeypatch):
    monkeypatch.setattr(choose, "HERE", tmp_path / "strategies")
    rng = np.random.default_rng(0)
    for k in range(80):
        depth = rng.uniform(0, 0.05)
        make(tmp_path / "data", k, "moved" if depth + rng.normal(0, 0.006) > 0.025 else "missed", session=f"s{k % 4}", depth=depth)
    st, _ = review.learn(tmp_path / "data", "v1", "laundry", save=False)
    st.save(tmp_path / "strategies")
    assert st.data["left_out"]["auc"] > 0.85
    p = st.chances([dict(depth=0.045, opening=0.1), dict(depth=0.005, opening=0.1)])
    assert p[0] > 0.7 > 0.3 > p[1]
    with pytest.raises(FileExistsError):
        st.save(tmp_path / "strategies")
    old = review.retest(tmp_path / "data", "v1")
    assert old and all(r["outcome"] == "missed" for r in old)
    assert np.mean([r["best_chance"] > r["chance_of_what_failed"] for r in old]) > 0.8


def test_a_persons_label_wins(tmp_path):
    d = make(tmp_path, 0)
    review.label(d, "slipped", "caught a seam")
    a = json.loads((d / "attempt.json").read_text())
    assert record.is_problem(a) and record.label_of(a) == "slipped"


def test_compare_needs_shared_sessions(tmp_path):
    for k in range(40):
        make(tmp_path, k, "moved" if k % 2 else "missed", strategy="new" if k % 2 else "random")
    (tmp_path / "s0" / "session.json").write_text(json.dumps(dict(strategies=["random", "new"])))
    assert review.compare(tmp_path, "random", "new")["verdict"] == "use the new one"
    (tmp_path / "s0" / "session.json").write_text(json.dumps(dict(strategies=["new"])))
    assert "no session" in review.compare(tmp_path, "random", "new")["verdict"]


# ---------------------------------------------------------------- with the stand-in
@pytest.mark.skipif("PRACTICE_SLOW" not in os.environ, reason="takes minutes: set PRACTICE_SLOW=1")
@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("task", ("laundry", "dishes"))
def test_session_on_the_stand_in(tmp_path, task, robot):
    from homebot.practice.run import main

    s = main([task, "--robot", robot, "--attempts", "3", "--data", str(tmp_path), "--name", "t", "--no-video"])
    assert len(s.results) == 3
    picked = [a for a in s.results if a["outcome"] not in ("out_of_reach", "stopped")]
    assert picked, "nothing was ever grasped"
    for a in s.results:
        assert (a["outcome"] == "moved") == a["truth"]["worked"] or "doubtful" in a["flags"]
        assert (s.dir / a["id"].split("/")[1] / "traces.npz").exists()
