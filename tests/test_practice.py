"""Practice sessions (homebot/practice). PRACTICE_SLOW=1 adds sessions with the simulated stand-in, on four robot designs."""

import json
import os

import numpy as np
import pytest

from homebot.practice import choose, record, review
from homebot.practice.robot_api import OnlySensors

ROBOTS = ("tall_stock_gripper", "pitch", "tall_onepost", "pitch_onepost")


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


def test_smears_beside_the_arm_are_not_cloth():
    """Matching two pictures puts false depth next to the arm; cloth further out still counts."""
    from homebot.practice import see

    depth, own = np.full((360, 640), 1.0), np.zeros((360, 640), bool)
    own[100:200, 300:340] = True
    down = np.diag([1.0, -1.0, -1.0])  # looking straight down from 1.5 m
    smear = depth.copy()
    smear[100:200, 340:347] = 0.6
    cloth = smear.copy()
    cloth[120:180, 355:380] = 0.6
    hand = np.array([0.0, 0.0, 1.0])
    n = [see.hanging(see.Frame(np.zeros((360, 640, 3), np.uint8), d, 300.0, np.array([0, 0, 1.5]), down), hand, 0.7, own=o)
         for d, o in ((smear, None), (smear, own), (cloth, own))]
    assert n[0] > 100 and n[1] == 0 and n[2] > 1000


@pytest.mark.parametrize("seen, gap_mm, held", [(500, 5.0, True), (0, 0.1, False), (500, 0.1, None), (0, 5.0, None)])
def test_camera_and_fingers_have_to_agree(monkeypatch, seen, gap_mm, held):
    from types import SimpleNamespace as N

    from homebot.practice import see
    from homebot.practice.laundry import Laundry

    robot = N(hand_pose=lambda h: (np.array([0, 0, 1.0]), np.eye(3)), opening=lambda h: (gap_mm - 0.7) / 1000, outline=lambda c: None)
    task = Laundry(N(stations={"bag": None, "bed": None}), robot)
    task.maps, task.empty_mm = {}, {"right": -0.7}
    monkeypatch.setattr(see, "hanging", lambda *a, **k: seen)
    assert task.in_hand(None, N(hand="right"), robot, {}, "lifted")[0] is held


def test_asking_for_help_is_not_an_attempt(tmp_path, monkeypatch):
    from types import SimpleNamespace as N

    from homebot.practice.session import Limits, NeedsPerson, Session

    calls = []

    def attempt(self, n):
        calls.append(n)
        if len(calls) == 2:
            raise NeedsPerson("the mug fell")
        return dict(outcome="moved")

    monkeypatch.setattr(Session, "attempt", attempt)
    robot, task = N(name="x", now=lambda: 0.0, rest=lambda: None), N(name="dishes", home=N(name="h"), reset=lambda: None)
    s = Session(robot, task, tmp_path, [N(name="random")], Limits(attempts=3), name="t", ask=lambda m: True)
    s.run()
    assert len(s.results) == 3 and calls == [0, 1, 1, 2]


def test_putting_back_never_drops_what_is_held(tmp_path):
    """The hand opens only where it picked the dish up, and leaves the way it came."""
    from types import SimpleNamespace as N

    from homebot.practice.session import Grasp, NeedsPerson, Session

    done = []

    class Robot:
        name, arrives, off = "x", True, 0.0

        def drive(self, base):
            done.append("drive")
            return self.arrives

        def move(self, hand, pose, seconds):
            done.append(pose)
            return self.off if pose == "pick" else 0.0

        def open_hand(self, hand, opening):
            done.append("open")

    robot = Robot()
    s = Session(robot, N(name="dishes", home=N(name="h"), seconds=dict(down=1)), tmp_path, [N(name="random")], name="t")
    grasp = Grasp("left", ["high", "beside", "pick"], "lift", ["over", "put"], 0.1, {}, bases=[(0, 0, 0), (1, 0, 0)])
    s._put_back(grasp)
    assert done == ["drive", "lift", "pick", "open", "beside", "high"]
    for robot.arrives, robot.off in ((False, 0.0), (True, 0.1)):
        done.clear()
        with pytest.raises(NeedsPerson):
            s._put_back(grasp)
        assert "open" not in done


def test_laundry_that_slides_by_itself_was_not_moved(monkeypatch):
    from types import SimpleNamespace as N

    from homebot.practice.standin import LaundryReferee

    now = dict(bed=1.0, z=0.52, held=0.02, hand=(0.0, 0.0))
    monkeypatch.setattr(LaundryReferee, "where", lambda self: {"cloth0": ("bed" if now["bed"] > 0.5 else "bag", [now["bed"], 0, 0], dict(bed=now["bed"], bag=1 - now["bed"]))})
    monkeypatch.setattr(LaundryReferee, "height", lambda self: {"cloth0": now["z"]})
    monkeypatch.setattr(LaundryReferee, "near", lambda self, p: {"cloth0": now["held"]})
    robot = N(every=lambda hz, f: None, hand_pose=lambda hand: (np.r_[now["hand"], 0.8], None))
    bag = N(inside=lambda p: p[0] > 0.5)
    # slides by itself; carried; falls on the way and lands there; let go over the bed but falls into the bag
    for carried, held, x in ((False, 0.3, 1.0), (True, 0.02, 1.0), (True, 0.3, 1.0), (True, 0.02, 0.0)):
        now.update(bed=1.0, z=0.52)
        ref = LaundryReferee(robot, N(stations=dict(bag=bag)))
        if carried:
            now["z"] = 0.75
            ref.watch()
        now.update(held=held, hand=(x, 0.0))
        robot.on_open("left")
        now.update(bed=0.2, z=0.33)
        ref.watch()
        out = ref(dict(move=dict(src="bed", dst="bag")))
        worked = carried and held < 0.1 and x > 0.5
        assert out["worked"] is worked and out["fell_there"] is (carried and not worked) and out["moved"] == ["cloth0"]


@pytest.mark.parametrize("gap_mm, held", [(85, True), (118, None), (10, False)])
def test_mug_held_across_its_handle_is_doubtful(monkeypatch, gap_mm, held):
    """118 mm for an 80 mm mug: it fell over when let go, and lying down it still looked right."""
    from types import SimpleNamespace as N

    from homebot.practice import dishes as D

    task = object.__new__(D.Dishes)
    task.item, task.spec, task.kind = "mug", D.ITEM_TYPES["mug"], "hollow"
    task.robot = N(max_opening=0.12, opening=lambda hand: gap_mm / 1000, hand_pose=lambda hand: (np.zeros(3), np.eye(3)))
    monkeypatch.setattr(D, "agrees", lambda *a, **k: (0.9, 5))
    assert task.in_hand(None, N(hand="right", info=dict(rel=[np.zeros(3), np.eye(3)])), task.robot, {}, "lifted")[0] is held


@pytest.mark.parametrize("outcome, came, rise, verdict, doubtful", [
    ("moved", 4.0, 60.0, "moved", False),
    ("moved", 0.9, -17.0, "moved", True),
    ("moved", -0.42, -1.3, "misplaced", True),  # a piece half on the bed already, really moved
    ("stuck_to_hand", 4.36, 103.6, "stuck_to_hand", True),  # had fallen off by the time the arm was folded
    ("stuck_to_hand", 0.0, 0.0, "stuck_to_hand", False),
    ("dropped", 0.54, -2.5, "dropped", False),
    ("dropped", 1.7, 26.0, "dropped", True),
])
def test_laundry_verdict_when_hand_and_goal_disagree(monkeypatch, outcome, came, rise, verdict, doubtful):
    from types import SimpleNamespace as N

    from homebot.practice import laundry as L

    st = {n: N(name=n, heights=lambda f: None, index=lambda p: (0, 0)) for n in ("bag", "bed")}
    task = L.Laundry(N(stations=st), N(hands=["left", "right"]))
    task.h_src, task.h_dst = "src", "dst"
    volumes = iter([1.0, 1.0, 5.0 + came, 5.0])
    monkeypatch.setattr(L.see, "volume", lambda s, h: next(volumes))
    monkeypatch.setattr(L.see, "gained", lambda *a: rise / 1000)
    flags = set()
    g = N(place=[(np.zeros(3), None)])
    assert task.settle(outcome, None, None, g, L.Move("bag", "bed"), {}, flags) == verdict
    assert ("doubtful" in flags) is doubtful


# ---------------------------------------------------------------- with the stand-in
@pytest.mark.skipif("PRACTICE_SLOW" not in os.environ, reason="takes minutes: set PRACTICE_SLOW=1")
@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("task", ("laundry", "dishes"))
def test_session_on_the_stand_in(tmp_path, task, robot):
    from homebot.practice.run import main

    s = main([task, "--robot", robot, "--attempts", "3", "--data", str(tmp_path), "--name", "t", "--no-video"])
    assert len(s.results) == 3
    assert any("opening_lifted_mm" in a["evidence"] for a in s.results), "the hand never closed on anything"
    for a in s.results:
        assert (a["outcome"] == "moved") == a["truth"]["worked"] or "doubtful" in a["flags"]
        if a["chosen"] is not None:  # else nothing moved, and there is nothing to trace
            assert (s.dir / a["id"].split("/")[1] / "traces.npz").exists()
