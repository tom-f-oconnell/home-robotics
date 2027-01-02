"""The simulated model of our own robot (robot/own/model.py)."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "robot" / "own"), str(REPO / "robot" / "aharobot")]
import sizes  # noqa: E402
import variants  # noqa: E402


@pytest.fixture(scope="module")
def robot():
    m = variants.make_spec("own").compile()
    return m, mujoco.MjData(m)


def test_needs_no_file_of_the_earlier_robot(robot):
    files = {Path(f.file).resolve().parent for f in variants.make_spec("own").meshes if f.file}
    assert files <= {REPO / "robot" / "cad" / k / "sim" for k in ("arm", "belt_hand")}, files


def test_joints_are_where_the_sizes_say(robot):
    m, d = robot
    variants.set_home(m, d, "own", lift=0.0)
    for s in "rl":
        d.qpos[[m.joint(f"joint_{s}{k}").qposadr[0] for k in range(2, 7)]] = 0
    mujoco.mj_kinematics(m, d)
    for s in "rl":
        assert d.body(f"link_{s}2").xpos * 1000 == pytest.approx(sizes.shoulder(s), abs=0.1)
        elbow, wrist = d.body(f"link_{s}3").xpos, d.body(f"link_{s}4").xpos
        assert np.linalg.norm((elbow - d.body(f"link_{s}2").xpos)) * 1000 == pytest.approx(sizes.arm.upper)
        assert np.linalg.norm((wrist - elbow)[:2]) * 1000 == pytest.approx(sizes.arm.fore) and (elbow - wrist)[2] * 1000 == pytest.approx(sizes.arm.wrist_drop)


def test_its_parts_are_clear_of_each_other_in_the_ready_pose(robot):
    m, d = robot
    for lift in np.linspace(0.3, m.joint("joint_r1").range[1], 6):
        variants.set_home(m, d, "own", lift=lift)
        assert not [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon] if c.dist < 0]


def test_fingers_shut_and_open(robot):
    m, d = robot
    variants.set_home(m, d, "own")
    for want in (0.0, sizes.hand.open_each / 1000):
        d.actuator("r_gripper").ctrl[0] = d.actuator("l_gripper").ctrl[0] = want
        mujoco.mj_step(m, d, 800)
        for s in "rl":
            assert d.joint(f"joint_{s}7r").qpos[0] == pytest.approx(want, abs=5e-4) and d.joint(f"joint_{s}7l").qpos[0] == pytest.approx(-want, abs=5e-4)


def test_weighs_what_the_parts_add_up_to(robot):
    m, _ = robot
    k = sizes.mass
    on = {s: m.body_subtreemass[m.body(f"link_{s}1").id] for s in "rl"}
    arm = k.carriage + k.sensor_mount + k.bracket + k.upper_arm + k.forearm + k.wrist_4 + k.wrist_5 + k.hand
    assert on["r"] == pytest.approx(arm, abs=0.02) and on["l"] == pytest.approx(arm + k.post, abs=0.02)  # the sizes are rounded to 5 g each
    whole = variants.make_spec("own", cover=True).compile().body_subtreemass[1]
    assert whole == pytest.approx(k.base + sum(on.values()) + k.head, abs=1.0)
