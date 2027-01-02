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


def test_arm_poses_keep_room_to_the_robot():
    """Of the ways to reach something, one with SELF_ROOM between the arm and the rest of the robot comes first."""
    m, d, ctrl = setup("tall_onepost")
    mujoco.mj_forward(m, d)
    assert g.self_gap(m, d, "r") == g.SELF_ROOM
    low, high = (m.jnt_range[m.joint(f"joint_r{k}").id] for k in (3, 4))
    gaps = []
    for a in np.linspace(*low, 9):
        for b in np.linspace(*high, 9):
            d.qpos[[m.joint("joint_r3").qposadr[0], m.joint("joint_r4").qposadr[0]]] = a, b
            gaps.append(g.self_gap(m, d, "r"))
    assert min(gaps) < 0 and max(gaps) == g.SELF_ROOM  # folded up it touches itself, stretched out it doesn't
    d.qpos[:] = m.qpos0
    variants.set_home(m, d, "tall_onepost", lift=1.0)
    at, R = np.array([1.5, 1.0, 0.9]), g.tcp_frame(np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    plan = g.plan_base(m, d, "r", [(at - [0, 0.1, 0], R), (at, R)], near=at, self_collide=True)
    assert plan is not None
    g._set_base(m, d, *plan.base)
    for q in plan.qs:
        d.qpos[ctrl.qadr["r"]] = q
        assert g.self_gap(m, d, "r") >= g.SELF_ROOM


def test_an_end_pose_where_it_touches_itself_is_refused():
    m, d, ctrl = setup("tall_onepost")
    mujoco.mj_forward(m, d)
    start, probe = d.qpos[ctrl.qadr["r"]].copy(), mujoco.MjData(m)
    low, high = (m.jnt_range[m.joint(f"joint_r{k}").id] for k in (3, 4))
    probe.qpos[:] = d.qpos
    gaps = {}
    for a in np.linspace(*low, 15):
        for b in np.linspace(*high, 15):
            probe.qpos[[m.joint("joint_r3").qposadr[0], m.joint("joint_r4").qposadr[0]]] = a, b
            gap = g.self_gap(m, probe, "r")
            if -0.010 < gap < -0.001:  # just touching: what a hand on a counter may do, but not two parts of the robot
                gaps[gap] = probe.qpos[ctrl.qadr["r"]].copy()
    assert gaps
    for q in list(gaps.values())[:3]:
        assert ctrl.planner.plan("r", q, q_start=start) is None
        assert ctrl.planner.last["why"].startswith("end pose hits")


def test_a_wrist_folded_into_its_own_housing_is_refused():
    """That pair has no collision shapes that meet, so it goes by the angles in self_check.py."""
    m, d, ctrl = setup("tall_onepost")
    bend, turn = (m.joint(f"joint_r{k}").qposadr[0] for k in (5, 6))
    for deg, touches in ((60, False), (95, False), (110, True)):
        d.qpos[bend], d.qpos[turn] = -np.radians(50), np.radians(50 - deg)
        mujoco.mj_forward(m, d)
        hits = [h for h in g.robot_collisions(m, d, self_collide=True) if set(h) == {"link_r4", "link_r6"}]
        assert bool(hits) == touches == (g.wrist_gap(m, d, "r") < 0)
        assert (g.self_gap(m, d, "r") < g.SELF_ROOM) == (deg > 90)


@pytest.mark.parametrize("planner", [False, True])
def test_an_unplanned_move_stops_short_of_the_robot_itself(planner):
    """Folding the elbow right up ends with the gripper on the upper arm: the arm stops before, and can go back out."""
    m, d, ctrl = setup("tall_onepost")
    if planner:
        ctrl.planner = ArmPlanner(ctrl)
    adr = ctrl.qadr["r"]
    start = d.qpos[adr].copy()
    lo, hi = m.jnt_range[ctrl.jids["r"]].T
    probe, into = mujoco.MjData(m), None
    for a in np.linspace(lo[2], hi[2], 9):
        for b in np.linspace(lo[3], hi[3], 9):
            q = start.copy()
            q[2:4] = a, b
            probe.qpos[:] = d.qpos
            probe.qpos[adr] = q
            if g.self_gap(m, probe, "r") < -0.005:
                into = q
    assert into is not None
    least = []
    ctrl.on_step = lambda m, d: least.append(g.self_gap(m, d, "r"))
    ctrl.move_joints("r", into, 1.5, transit=False)
    assert min(least) > 0.002 and not ctrl.self_check.touched
    ctrl.move_joints("r", start, 1.5, transit=False)
    assert np.abs(d.qpos[adr] - start).max() < 0.03
