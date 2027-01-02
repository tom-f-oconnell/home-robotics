"""The named robots (robot/aharobot/variants.py) load everywhere and keep the same names."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "robot" / "aharobot"))
import variants  # noqa: E402

SCENE = '<mujoco><option integrator="implicitfast"/><worldbody><geom name="floor" type="plane" size="0 0 1"/></worldbody></mujoco>'


def names(m, what, n):
    return [getattr(m, what)(i).name for i in range(n)]


@pytest.mark.parametrize("robot", variants.ROBOTS)
def test_same_names_and_holds_its_ready_pose(robot):
    stock = variants.make_spec("stock").compile()
    m = variants.attach(SCENE, robot).compile()
    assert sorted(names(m, "joint", m.njnt)) == sorted(names(stock, "joint", stock.njnt))
    assert names(m, "actuator", m.nu) == names(stock, "actuator", stock.nu)
    assert sorted(names(m, "camera", m.ncam)) == sorted(variants.CAMERAS)
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot, base=(0.5, -1, 1.57))
    before = d.site("r_tcp").xpos.copy()
    mujoco.mj_step(m, d, 500)
    assert np.linalg.norm(d.site("r_tcp").xpos - before) < 0.01


def test_tall_is_taller_and_opens_wider():
    m = variants.make_spec("tall").compile()
    assert m.joint("joint_r1").range[1] == pytest.approx(1.55)
    assert m.actuator("r_gripper").ctrlrange[1] == pytest.approx(0.09)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert variants.footprint(m, d)["height"] == pytest.approx(1.883, abs=0.002)
    assert variants.make_spec("tall", lift_extra=0.0, gripper="stock").compile().joint("joint_r1").range[1] == 1.2


@pytest.mark.parametrize("robot", variants.ROBOTS)
def test_files_match_the_model(robot, tmp_path):
    m = variants.make_spec(robot).compile()
    from_file = mujoco.MjModel.from_xml_path(str(variants.write_scene(robot, tmp_path / "mjcf")))
    assert from_file.nkey == 1 and from_file.nq == m.nq
    spec = mujoco.MjSpec.from_file(str(variants.write_urdf(robot, tmp_path / "urdf")))
    spec.compiler.fusestatic = False
    u = spec.compile()
    d, du = mujoco.MjData(m), mujoco.MjData(u)
    rng = np.random.default_rng(0)
    for j in range(u.njnt):
        q = rng.uniform(*u.jnt_range[j])
        du.qpos[u.jnt_qposadr[j]] = d.qpos[m.joint(u.joint(j).name).qposadr[0]] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_kinematics(u, du)
    for b in ("link_r7r", "link_l7l", "link_head_tilt"):
        assert np.allclose(d.body(b).xpos, du.body(b).xpos, atol=1e-5)
        assert np.allclose(d.body(b).xmat, du.body(b).xmat, atol=1e-5)


@pytest.mark.parametrize("robot", ["tall_onepost_tray", "pitch_onepost_tray", "own_tray"])
def test_tray_clears_the_arms_at_every_lift_height(robot):
    m = variants.attach(SCENE, robot).compile()
    d = mujoco.MjData(m)
    tray = {i for i in range(m.ngeom) if m.geom(i).name.startswith("tray_")}
    assert tray
    for lift in np.linspace(0.45, m.joint("joint_l1").range[1], 8):  # below that the stock ready pose is in the base anyway
        variants.set_home(m, d, robot, lift=lift)
        assert not [c for c in d.contact[: d.ncon] if (c.geom1 in tray) != (c.geom2 in tray)]


@pytest.mark.parametrize("gripper, least, most", [("wide_250", 0.0, 0.18), ("wide_low", 0.0, 0.18), ("far_tips", 0.06, 0.18)])
@pytest.mark.skipif(variants.OWN, reason="our own robot has one kind of hand")
def test_hands_that_go_round_a_bowl(gripper, least, most):
    """The pads stand as far apart as the gripper's command says."""
    m = variants.make_spec("tall_onepost", gripper=gripper).compile()
    d = mujoco.MjData(m)
    for q, want in ((0.0, least), (0.09, most)):
        for f, sgn in (("r", 1), ("l", -1)):
            j = m.joint(f"joint_r7{f}")
            d.qpos[j.qposadr[0]] = np.clip(sgn * q, *j.range)
        mujoco.mj_forward(m, d)
        gap = np.linalg.norm(d.geom("r_pad_r").xpos - d.geom("r_pad_l").xpos) - 2 * m.geom("r_pad_r").size[2]
        assert abs(gap - want) < 0.006


@pytest.mark.skipif(variants.OWN, reason="our own robot has one kind of hand")
def test_wide_low_leaves_the_high_hand_stock():
    m = variants.make_spec("tall_onepost", gripper="wide_low").compile()
    assert m.actuator("r_gripper").ctrlrange[1] == 0.09 and m.actuator("l_gripper").ctrlrange[1] == 0.06
    assert "l_pad_r" not in [m.geom(i).name for i in range(m.ngeom)]
