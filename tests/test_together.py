"""Base and arm moving at the same time (robot/aharobot/together.py), and the routes a two-wheeled base can drive."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot" / "aharobot")]

import together as T  # noqa: E402

DT = 0.002
SLOT = lambda x, y, a: abs(x) < 0.33 and y > -0.8  # noqa: E731  (a door standing open)


def legal(way, speed=T.SPEED):
    """What two driven wheels can do: no sliding sideways, and within the limits."""
    v = np.diff(way, axis=0) / DT
    mid = (way[:-1, 2] + way[1:, 2]) / 2
    side = -np.sin(mid) * v[:, 0] + np.cos(mid) * v[:, 1]
    ahead = np.cos(mid) * v[:, 0] + np.sin(mid) * v[:, 1]
    assert np.abs(side).max() < 1e-6
    assert np.abs(ahead).max() < speed + 1e-6 and np.abs(v[:, 2]).max() < T.TURN + 1e-3
    assert np.abs(np.diff(ahead)).max() / DT < T.ACCEL * 1.05


@pytest.mark.parametrize("goal", [(1.0, -0.2, np.pi / 2), (-1.1, -0.3, 1.2), (1.0, -1.5, -3.0), (-0.9, -1.0, np.pi / 2)])
def test_routes_arrive_without_sliding(goal):
    start = (-0.9, -0.9, np.pi / 2)
    ways = list(T.way_there(start, goal, SLOT, DT))
    assert ways and all(len(a) <= len(b) for a, b in zip(ways, ways[1:]))
    for way in ways[:4]:
        assert np.allclose(way[0], start) and np.allclose(way[-1][:2], goal[:2], atol=1e-4)
        assert abs(T.wrap(way[-1][2] - goal[2])) < 1e-4
        assert not any(SLOT(*q) for q in way[::10])
        legal(way)


def test_corners_are_taken_at_a_roll():
    legs = [("go", 1.0), ("turn", np.pi / 2), ("go", 1.0)]
    stops = T.drive_along((0, 0, 0), legs, DT)
    rolls = T.without_stops((0, 0, 0), legs, lambda way: False, DT)
    assert len(rolls) < len(stops) - 0.8 / DT
    assert np.allclose(rolls[-1], (1, 1, np.pi / 2), atol=1e-4)
    legal(rolls)


def test_short_moves_take_no_longer_than_they_need():
    """A move of a few thousandths of a radian used to crawl along for up to 20 s."""
    pytest.importorskip("ompl")
    import variants
    from aharobot_utils import Controller
    from planning import ArmPlanner

    m = variants.make_spec("tall_onepost").compile()
    P = ArmPlanner(Controller(m, mujoco.MjData(m)))
    for size in (0.001, 0.01, 0.05):
        a = np.zeros(6)
        assert len(P.timed([a, a + size], corners=False)) * m.opt.timestep < 1.0


@pytest.fixture(scope="module")
def room():
    import variants
    from aharobot_utils import Controller

    s = variants.make_spec("tall_onepost")
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.worldbody.add_geom(name="floor_", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    s.worldbody.add_body(name="post", pos=[1.0, 0.75, 0.6]).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.6])
    m = s.compile()

    def fresh():
        d = mujoco.MjData(m)
        variants.set_home(m, d, "tall_onepost")
        mujoco.mj_forward(m, d)
        return Controller(m, d)
    return fresh


def test_base_and_arm_move_together_and_touch_nothing(room):
    ctrl = room()
    m, d = ctrl.m, ctrl.d
    hit = set()
    post = m.body("post").id
    ctrl.on_step = lambda m, d: hit.update(i for i in range(d.ncon) if post in m.geom_bodyid[d.contact[i].geom])
    q0 = d.qpos[ctrl.qadr["r"]].copy()
    q1, q2 = q0 + [0.1, 0.3, 0, 0, 0, 0], q0 + [0.2, -0.3, 0.4, 0, 0, 0]
    alone = len(next(T.way_there((0, 0, 0), (1.6, 0.0, 0.0), None, DT))) * m.opt.timestep
    t0 = d.time
    assert T.go(ctrl, (1.6, 0.0, 0.0), None, "r", q1, q2)
    assert d.time - t0 < alone + 1.0  # the arm's 4 s went by on the way
    at = [d.qpos[m.joint(j).qposadr[0]] for j in T.JOINTS]
    assert np.allclose(at, (1.6, 0, 0), atol=0.004)
    assert np.abs(d.qpos[ctrl.qadr["r"]] - q2).max() < 0.03
    assert not hit


def test_it_says_so_when_there_is_no_way(room):
    ctrl = room()
    before = ctrl.d.qpos.copy()
    assert not T.go(ctrl, (1.0, 0.0, 0.0), lambda x, y, a: x > 0.5, "r")
    assert np.array_equal(before, ctrl.d.qpos) and "why" in T.LOG[-1]


def test_it_gets_away_from_where_it_stands_a_little_too_near():
    wall = lambda x, y, a: y > -0.5  # noqa: E731
    way = next(T.way_there((0.0, -0.499, np.pi / 2), (1.0, -1.0, np.pi / 2), wall, DT), None)
    assert way is not None and way[:, 1].max() < -0.498
    assert T.reachable((0.0, -0.499, np.pi / 2), wall)(1.0, -1.0, np.pi / 2)
    assert not T.reachable((0.0, -0.6, np.pi / 2), wall)(1.0, -0.4, np.pi / 2)
