"""The motion planner (robot/aharobot/planning.py) on one robot of each kind."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("ompl")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "robot" / "aharobot"))
import grasping as g  # noqa: E402
import variants  # noqa: E402
from aharobot_utils import Controller  # noqa: E402
from planning import ArmPlanner, Bumps  # noqa: E402

# a wall the right hand has to go over, and a cup to hold
SCENE = """<mujoco><option integrator="implicitfast" timestep="0.002"/><worldbody>
<geom name="floor" type="plane" size="0 0 1"/>
<body name="wall" pos="0.42 -0.15 0.45"><geom type="box" size="0.18 0.01 0.45"/></body>
<body name="cup" pos="3 0 0.05"><freejoint/><geom type="cylinder" size="0.03 0.04" mass="0.1"/></body>
</worldbody></mujoco>"""
ROBOTS = ("tall_stock_gripper", "pitch")


def setup(robot):
    m = variants.attach(SCENE, robot).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot, lift=1.0)
    ctrl = Controller(m, d)
    ctrl.planner = ArmPlanner(ctrl)
    return m, d, ctrl


def two_sides(m, d, ctrl):
    """Arm poses with the hand pointing down on either side of the wall, below its top."""
    out = []
    for y in (-0.30, 0.0):
        q, err = ctrl.ik("r", [0.42, y, 0.75], down=True), 0
        out.append(q)
    return out


@pytest.mark.parametrize("robot", ROBOTS)
def test_goes_over_a_wall(robot):
    m, d, ctrl = setup(robot)
    a, b = two_sides(m, d, ctrl)
    ctrl.planner.begin("r", 0.005, None)
    assert ctrl.planner.free(a) and ctrl.planner.free(b)
    assert not ctrl.planner.segment_free(a, b)
    d.qpos[ctrl.qadr["r"]] = a
    for act, q in zip(ctrl.aids["r"], a):
        d.ctrl[act] = q
    mujoco.mj_forward(m, d)
    ctrl.on_step = bumps = Bumps(m, "r")
    ctrl.move_joints("r", b, 2.0)
    assert ctrl.planner.log[-1]["how"] in ("over", "planned")
    assert not bumps.pairs
    assert np.abs(d.qpos[ctrl.qadr["r"]] - b).max() < 0.02


@pytest.mark.parametrize("robot", ROBOTS)
def test_says_no_when_the_goal_is_inside_something(robot):
    m, d, ctrl = setup(robot)
    q = ctrl.ik("r", [0.42, -0.15, 0.6], down=True)
    before = d.qpos.copy()
    assert ctrl.planner.move("r", q) is False
    assert "wall" in ctrl.planner.log[-1]["why"]
    assert np.array_equal(before, d.qpos)


@pytest.mark.parametrize("robot", ROBOTS)
def test_line_is_straight(robot):
    m, d, ctrl = setup(robot)
    q0 = ctrl.ik("r", [0.45, -0.35, 1.1], down=True)
    d.qpos[ctrl.qadr["r"]] = q0
    for act, q in zip(ctrl.aids["r"], q0):
        d.ctrl[act] = q
    mujoco.mj_forward(m, d)
    p0 = g.tcp_pose(m, d, "r")[0]
    q1 = ctrl.ik("r", p0 + [0.0, -0.15, 0.0], down=True)
    track = []
    ctrl.on_step = lambda m, d: track.append(g.tcp_pose(m, d, "r")[0])
    assert ctrl.planner.line("r", q1, 1.0)
    p1 = g.tcp_pose(m, d, "r")[0]
    assert abs(p1[1] - p0[1] + 0.15) < 0.005
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    off = np.array(track) - p0
    assert np.linalg.norm(off - np.outer(off @ u, u), axis=1).max() < 0.008
