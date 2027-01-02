"""Heavy work on another computer (robot/compute): the same answers, and no stop when that computer is gone."""

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("ompl")
pytest.importorskip("cloudpickle")
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "robot"), str(REPO / "robot" / "aharobot"), str(REPO / "tests")]
import grasping as g  # noqa: E402
import test_planning as tp  # noqa: E402
from compute import wire  # noqa: E402

fm = sys.modules["compute.farm"]
KEY = b"a key for the tests"


@pytest.fixture()
def clean(monkeypatch):
    f = fm.farm
    f.remote.clear(), f.spare.clear(), f.log.clear()
    yield monkeypatch
    f.remote.clear(), f.spare.clear()


@pytest.fixture()
def helper(clean, tmp_path):
    """A helper in a process of its own, as it would be on the desktop."""
    (tmp_path / "key").write_bytes(KEY)
    clean.setattr(sys.modules["compute.helper"] if "compute.helper" in sys.modules else __import__("compute.helper", fromlist=["x"]), "KEY", tmp_path / "key")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(REPO / "robot/compute/helper.py"), "--host", "127.0.0.1", "--port", str(port)],
                         env=os.environ | {"HOMEBOT_HELPER_KEY": str(tmp_path / "key")}, stdout=subprocess.PIPE, text=True)
    assert "listening" in p.stdout.readline()
    clean.setenv("HOMEBOT_HELPER", f"127.0.0.1:{port}")
    p.port = port
    yield p
    p.kill()


def ask(stats=None, wall=-0.10):
    m, d, ctrl = tp.setup("tall_stock_gripper")
    R = g.tcp_frame([0, 0, -1], [1, 0, 0])
    poses = [(np.array([0.4, -0.3, 0.9]), R), (np.array([0.4, -0.3, 0.8]), R)]
    return dict(m=m, d=d, side="r", tcp_poses=poses, near=poses[0][0], stats=stats, keep_out=lambda x, y, yaw: y > wall)


def test_same_answers(helper):
    here, there = {}, {}
    a = g.plan_base.direct(**ask(here))
    b = g.plan_base(**ask(there))  # with a closure and a dict it writes to
    assert a is not None and a.base == b.base and np.array_equal(a.qs, b.qs) and here == there
    m, d, ctrl = tp.setup("tall_stock_gripper")
    q = tp.two_sides(m, d, ctrl)
    path = ctrl.planner.plan("r", q[1], q_start=q[0])
    assert ctrl.planner.last["how"] in ("over", "planned") and all(ctrl.planner.free(x) for x in path)
    assert [x["where"] for x in fm.farm.log] == ["helper"] * 2
    assert fm.farm.log[1]["bytes"] < 200_000  # the scene is sent once, not with every question


def test_settings_follow(helper):
    was = g.FINGERS["r"]
    try:
        g.FINGERS["r"] = ("no such body", was[1])
        with pytest.raises(Exception, match="no such body"):
            g.plan_base(**ask())
    finally:
        g.FINGERS["r"] = was
    assert g.plan_base(**ask()) is not None


def test_goes_on_without_the_helper(helper):
    g.plan_base(**ask())
    helper.kill()
    helper.wait()
    for p in fm.farm.remote.values():
        p.ch.close()  # its processes end with the connection
    seen = []
    fm.farm.while_waiting = lambda: seen.append(1)
    try:
        assert g.plan_base(**ask()) is not None
    finally:
        fm.farm.while_waiting = None
    assert fm.farm.log[-1]["where"] == "robot"
    assert len(seen) > 10 and not fm.farm.connected


def test_ahead(helper):
    g.plan_base(**ask())  # starts everything up
    j = g.plan_base.soon(**ask())
    time.sleep(3)
    t = time.time()
    assert j.result() is not None and time.time() - t < 0.1


def test_changes_to_the_scene_arrive(helper):
    """A chore changes friction or moves furniture in the model, and the planner's own copy differs again."""
    k = ask()
    a = g.plan_base(**k)
    k["m"].body_pos[k["m"].body("wall").id] = [a.base[0], a.base[1], 0.45]  # right where it wanted to stand
    b = g.plan_base(**k)
    assert b is None or b.base != a.base
    direct = g.plan_base.direct(**k)
    assert (direct is None) == (b is None) and (b is None or direct.base == b.base)
    k["m"].body_pos[k["m"].body("wall").id] = [0.42, -0.15, 0.45]
    assert g.plan_base(**k).base == a.base


def test_first_in_order(helper):
    from compute import first

    good, bad = ask(), ask(wall=-9)  # nowhere to stand
    k, plan = first((g.plan_base, x) for x in (bad, bad, good, bad, good))
    assert k == 2 and plan.base == g.plan_base.direct(**ask()).base
    assert first([(g.plan_base, bad)] * 3) is None


def test_strangers_are_refused():
    a, b = socket.socketpair()
    got = []

    def other(s, key):
        try:
            got.append(wire.Channel(s, key))
        except (PermissionError, wire.Lost) as e:
            got.append(e)
    t = [threading.Thread(target=other, args=x) for x in ((a, KEY), (b, b"another key"))]
    [x.start() for x in t], [x.join() for x in t]
    assert len(got) == 2 and all(isinstance(x, (PermissionError, wire.Lost)) for x in got)


def test_changed_messages_are_refused():
    a, b = socket.socketpair()
    ch = {}
    t = [threading.Thread(target=lambda s=s, n=n: ch.__setitem__(n, wire.Channel(s, KEY))) for s, n in ((a, "a"), (b, "b"))]
    [x.start() for x in t], [x.join() for x in t]
    ch["a"].send(b"stop")
    assert ch["b"].receive() == b"stop"
    sent = []
    ch["a"].sock = type("S", (), {"send": lambda self, x: sent.append(bytes(x)) or len(x)})()
    ch["a"].send(b"stop")
    a.sendall(sent[0])
    assert ch["b"].receive() == b"stop"
    a.sendall(sent[0])  # the same again
    with pytest.raises(wire.Lost):
        ch["b"].receive()


def test_nobody_can_read_along():
    a, b = socket.socketpair()
    ch = {}
    t = [threading.Thread(target=lambda s=s, n=n: ch.__setitem__(n, wire.Channel(s, KEY))) for s, n in ((a, "a"), (b, "b"))]
    [x.start() for x in t], [x.join() for x in t]
    sent = []
    ch["a"].sock = type("S", (), {"send": lambda self, x: sent.append(bytes(x)) or len(x)})()
    ch["a"].send(b"a picture of the kitchen" * 3)
    ch["a"].send(b"a picture of the kitchen" * 3)
    assert b"kitchen" not in b"".join(sent) and sent[0][8:] != sent[1][8:]


def test_linking_by_a_code(tmp_path, helper):
    """The robot gets the helper's key for a code that works once, and then reaches it."""
    from compute import link

    shown, done = [], []
    t = threading.Thread(target=lambda: done.append(link.let_in(KEY, "desktop", 0, at="127.0.0.1", seconds=20, show=shown.append)))
    t.start()
    while not shown:
        time.sleep(0.02)
    wrong = shown[0].replace("&s=", "&s=x")
    with pytest.raises(PermissionError):
        link.join(wrong, tmp_path / "no")
    with pytest.raises(ValueError):
        link.join("https://example.org", tmp_path / "no")
    got = link.join(shown[0], tmp_path / "robot.key")
    t.join()
    assert done == [True] and (tmp_path / "robot.key").read_bytes() == KEY and (tmp_path / "robot.key").stat().st_mode & 0o077 == 0
    assert got["id"] == link.name_of(KEY) and not (tmp_path / "no").exists()
    with pytest.raises(ConnectionError):
        link.join(shown[0], tmp_path / "no")
    there = link.reach(f"127.0.0.1:{helper.port}", KEY, test=True)
    assert there["ok"] and there["small_ms"] < 100 and there["mb_s"] > 1, there


def test_without_a_helper_nothing_changes(clean):
    clean.delenv("HOMEBOT_HELPER", raising=False)
    j = g.plan_base.soon(**ask())
    assert j.where == "here" and j.result() is not None


def test_through_bad_wifi(helper):
    """Slow and late, then silent without a word, then back: always the same answer, and never stuck."""
    sys.path.insert(0, str(REPO / "sim" / "compute"))
    import bad_wifi

    air = bad_wifi.Air(rate=3.0, delay=0.05, every=0, gone=0)
    port = bad_wifi.serve(("127.0.0.1", helper.port), 0, air)
    os.environ["HOMEBOT_HELPER"] = f"127.0.0.1:{port}"  # the fixture puts it back
    right = g.plan_base.direct(**ask())
    assert g.plan_base(**ask()).base == right.base and fm.farm.log[-1]["where"] == "helper"
    p = g.plan_base.soon(**ask())
    air.forced = True  # in the middle of it
    assert p.result().base == right.base
    assert g.plan_base(**ask()).base == right.base and fm.farm.log[-1]["where"] == "robot"
    assert not fm.farm.connected
    air.forced = False
    t0 = time.monotonic()
    while not fm.farm.connected and time.monotonic() - t0 < 20:
        time.sleep(0.1)
    assert g.plan_base(**ask()).base == right.base and fm.farm.log[-1]["where"] == "helper"


def test_enough_of_several(helper):
    """The first answers that come, whoever gives them; the rest is dropped."""
    from compute import as_done

    got = []
    for j in as_done([g.plan_base.soon(**ask(wall=w)) for w in (-0.10, -0.12, -0.14)]):
        got.append(j.result())
        if len(got) == 2:
            break
    assert all(x is not None for x in got)
    assert [x["where"] for x in fm.farm.log] == ["helper"] * 2


def test_racks_are_planned_on_the_helper_too(helper):
    sys.path.insert(0, str(REPO / "sim" / "dishwasher_cycle"))
    import run_cycle
    from cycle import Cycle
    from motions import Controller, Mover, scene, wd

    was = scene.DISHWASHER
    try:
        m, d, _ = run_cycle.build("tall_onepost", 0, dishes=False)
        ctrl = Controller(m, d)
        mc = wd.Machine(m, d).attach(ctrl)
        c = Cycle(Mover(ctrl, mc, "tall_onepost", log=lambda *a: None))
        plans = []
        c.mv.run = lambda side, pl, *a, **k: plans.append(pl) or False  # only the planning
        c.push_rack("lower")
    finally:
        scene.WORKING = False
        scene.use_dishwasher(was)
    assert plans and plans[0].option.touch and len(plans[0].qs) == len(plans[0].option.ways)
    assert {x["where"] for x in fm.farm.log if x["job"] == "_find_there"} == {"helper"}


def test_every_place_in_the_scene_arrives():
    """Also the camera's: without it, dishes were seen 5 mm off on the helper."""
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><light/><body name="a" pos="0 0 1"><freejoint/><geom size="0.1"/><site name="s"/>
        <camera name="c" pos="0.1 0 0"/><light pos="0 0 1"/></body></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    d.qpos[:] = 0.3, 0.2, 1.5, 0.6, 0.0, 0.8, 0.0
    mujoco.mj_forward(m, d)
    body, models = wire.pack(d)
    there = wire.unpack(body, {k: wire._Base(__import__("pickle").loads(raw), raw) for k, raw in models.items()})
    wrong = [k for k in dir(d) if ("xpos" in k or "xmat" in k or "xdir" in k or k in ("xquat", "xaxis", "xanchor")) and not np.array_equal(getattr(d, k), getattr(there, k))]
    assert not wrong and np.array_equal(d.qpos, there.qpos)


def test_own_helper_ends_with_the_robots_program():
    code = ("import sys; sys.path.insert(0, %r)\nfrom robot.compute.farm import farm\n"
            "farm._own_port(); print(farm.own[2].pid, flush=True); import time; time.sleep(60)" % str(REPO))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    own = int(p.stdout.readline())
    p.kill()
    p.wait()
    for _ in range(50):
        stat = f"/proc/{own}/stat"
        if not os.path.exists(stat) or open(stat).read().split()[2] == "Z":
            return
        time.sleep(0.1)
    raise AssertionError("the helper outlived the robot's program")
