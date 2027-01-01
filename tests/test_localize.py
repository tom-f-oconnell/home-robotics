"""The robot's belief kept apart from the simulation (robot/aharobot/belief.py), and finding itself and the
furniture with its head camera (robot/vision/landmarks.py), on both robots."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "design_study"), str(ROOT / "robot")]
import unload_onepost as uo  # noqa: E402

import belief  # noqa: E402
from vision import landmarks  # noqa: E402

ROBOTS = ("tall_onepost", "pitch_onepost")
al, g = uo.al, uo.g


@pytest.fixture(params=ROBOTS)
def scene(request):
    uo.scene.use_dishwasher("simple")
    uo.scene.set_cupboard_height(1.55, 0.28)
    env = uo.build(request.param, 3, False, both=True, cutlery=True)
    return env.model, env.data


def test_poses():
    a, b = np.array([0.3, -0.2, 0.7]), np.array([-1.0, 0.4, 2.0])
    assert np.allclose(belief.compose(a, belief.inverse(a)), 0)
    p = np.array([0.1, 0.2, 0.3])
    assert np.allclose(belief.move(a, belief.move(b, p)), belief.move(belief.compose(a, b), p))


def test_drifts_and_the_copy_follows(scene):
    m, d = scene
    b = belief.Belief(m, d, seed=1, wheels=belief.Wheels(start=(0, 0, 0)))
    c = al.Controller(b.bm, b.bd)
    assert np.allclose(b.off(), 0)
    g.drive_base(c, -0.6, -1.2, np.pi / 2 + 0.3, clear_y=None)
    q = b.bd.qpos[b.base]
    assert np.hypot(q[0] + 0.6, q[1] + 1.2) < 0.01  # it thinks it has come there
    assert 0.001 < np.hypot(*b.off()[:2]) < 0.1  # but it hasn't quite
    # its hand, as it believes, is where the wrong base puts it
    p, real = g.tcp_pose(b.bm, b.bd, "r")[0], g.tcp_pose(m, d, "r")[0]
    assert np.allclose(belief.move(b.E, real), p, atol=1e-6)


def test_perfect_belief_changes_nothing(scene):
    m, d = scene
    b = belief.Belief(m, d, perfect=True)
    c = al.Controller(b.bm, b.bd)
    c.run(0.05)
    g.drive_base(c, 0.1, -1.1, np.pi / 2, clear_y=None)
    assert np.abs(b.off()).max() < 1e-9
    assert np.allclose(b.bd.xpos, d.xpos, atol=1e-9)


def test_a_thing_that_pushes_itself_keeps_its_force(scene):
    """A scene's own force, written to the real data only, holds and is seen in the copy. A script's goes through the copy."""
    m, d = scene
    b = belief.Belief(m, d, seed=1)
    own, door = 0, m.nv - 1
    for last in (False, True, False, True):
        d.qfrc_applied[own] += 0.01  # a hook, each step
        d.xfrc_applied[1, 2] += 0.01
        want = d.qfrc_applied[own]
        b.step(last)
        assert d.qfrc_applied[own] == want and d.xfrc_applied[1, 2] == want
    assert b.bd.qfrc_applied[own] == want and b.bd.xfrc_applied[1, 2] == want
    b.bd.qfrc_applied[door] = 0.02  # a script, once
    b.refresh()
    for last in (False, True):
        b.step(last)
        assert d.qfrc_applied[door] == 0.02 and d.qfrc_applied[own] == want
    b.bd.qfrc_applied[door] = 0.0  # and lets go again
    b.step()
    assert d.qfrc_applied[door] == 0.0 and b.bd.qfrc_applied[door] == 0.0


def test_shifted_things(scene):
    m, d = scene
    b = belief.Belief(m, d, perfect=True)
    knife = m.body("chef_knife_0").id
    rel = lambda D: D.xmat[m.body("knife_block").id].reshape(3, 3).T @ (D.xpos[knife] - D.xpos[m.body("knife_block").id])  # noqa: E731
    before = rel(d)
    b.shift_real("knife_block", 0.03, -0.02, 0.2, ["chef_knife_0"])
    assert np.allclose(rel(d), before, atol=1e-6) and np.allclose(rel(b.bd), before, atol=1e-6)
    assert np.allclose(b.off_body("knife_block"), [-0.03, 0.02, -0.2], atol=1e-6)
    b.believe("knife_block", 0.03, -0.02, 0.2, ["chef_knife_0"])
    assert np.allclose(b.bd.xpos, d.xpos, atol=1e-6)
    at = b.bd.qpos[m.joint("chef_knife_0_free").qposadr[0]:][:3]
    at += [0.1, 0, 0]
    b.take()  # what a script writes into the copy comes to pass
    assert np.allclose(d.xpos[knife], b.bd.xpos[knife], atol=1e-6) and np.allclose(b.off_body("knife_block"), 0, atol=1e-6)


@pytest.mark.parametrize("robot", ROBOTS)
def test_dishes_let_go_in_the_rack_stay_put_on_the_map(robot):
    """However wrong the robot is about its own place, what stands in a rack is where it is in the rack."""
    env = uo.build(robot, 18, False, both=True, cutlery=False)
    m, d = env.model, env.data
    b = belief.Belief(m, d, seed=18)
    b.shift_real("dishwasher", 0.004, 0.003, 0.003)
    names = [i.name for i in env.layout.items if i.type in ("dinner_plate", "side_plate", "bowl", "mug", "glass")]
    some = m.body(names[0]).id
    b.err[:] = b.E  # as if just let go of
    for _ in range(100):
        b.step()

    def rel(M, D, k):
        r = M.body("lower_rack").id
        return D.xmat[r].reshape(3, 3).T @ (D.xpos[k] - D.xpos[r])

    assert np.hypot(*b.off()[:2]) > 0.02
    for n in names:
        k = m.body(n).id
        assert np.allclose(rel(m, d, k), rel(b.bm, b.bd, k), atol=1e-6)
    b.believe("dishwasher", 0.002, 0.0, 0.0)  # and it moves along when the robot corrects where the dishwasher is
    b.refresh()
    assert np.allclose(rel(m, d, some), rel(b.bm, b.bd, some), atol=1e-6)


def test_works_out_how_its_camera_sits(scene):
    """From its own arms. Without this, all it sees was up to 2 cm beside where its hands went."""
    from vision.camera import Camera, _turn

    m, d = scene
    k = m.camera("head_cam").id
    R, p = d.cam_xmat[k].reshape(3, 3) * [1, -1, -1], d.cam_xpos[k]
    G = np.array([[x, y, z] for x in (-0.35, 0.35) for y in (-0.2, 0.2) for z in (0.8, 1.3)])
    cam, marks = Camera(m, "head_cam", depth="none"), landmarks.Landmarks(m)
    for dp, dr in (((0.004, -0.003, 0.002), (0.4, -0.3, 0.3)), ((-0.003, 0.004, -0.004), (-0.5, 0.3, 0.2))):
        cam.dp, cam.dr = np.array(dp), np.radians(dr)
        f = cam.see(d)
        shift, turn, share, second = marks.find_camera(d, [f])
        off = lambda p1, R1: np.linalg.norm(G @ R1.T + p1 - G @ R.T - p, axis=1).max()
        assert off(f.pos, f.R) > 0.008
        assert share > 0.5 and second > 1.01 and off(f.pos + f.R @ shift, f.R @ _turn(turn)) < 0.003
    cam.close(), marks.close()


def test_finds_itself_and_the_block(scene):
    m, d = scene
    d.qpos[[m.joint(j).qposadr[0] for j in belief.Belief.BASE]] = 1.1, -0.45, np.pi / 2
    mujoco.mj_forward(m, d)
    b = belief.Belief(m, d, perfect=True)
    b.shift_real("knife_block", 0.03, -0.03, np.radians(-12), ["chef_knife_0"])
    eyes = landmarks.Eyes(b)
    b.at = b.at + [0.02, -0.025, np.radians(1.2)]
    b.since = 1.0
    b.refresh()
    assert eyes(None)
    assert np.hypot(*b.off()[:2]) < 0.008 and abs(b.off()[2]) < np.radians(0.5)
    assert "head_cam" in b.learned
    b.bd.qpos[m.joint("joint_head_tilt").qposadr[0]] += eyes.aim("knife_block")  # nod, to have all of it in the picture
    d.qpos[m.joint("joint_head_tilt").qposadr[0]] = b.bd.qpos[m.joint("joint_head_tilt").qposadr[0]]
    mujoco.mj_forward(m, d)
    b.refresh()
    assert eyes.find("knife_block", ["chef_knife_0"]).sure
    miss = b.miss("knife_block")
    assert np.hypot(*miss[:2]) < 0.006 and abs(miss[2]) < np.radians(3.5)
    eyes.close()


def test_looks_round_when_unsure(scene):
    """Too far off for one picture (it isn't sure here, or sure and wrong): it turns its head and finds itself."""
    m, d = scene
    d.qpos[[m.joint(j).qposadr[0] for j in belief.Belief.BASE]] = 0.06, -0.8, 2.28
    mujoco.mj_forward(m, d)
    b = belief.Belief(m, d, perfect=True)
    eyes = landmarks.Eyes(b)
    b.at = b.at + [-0.03, -0.092, np.radians(-0.4)]
    b.unsure, b.since = np.array([0.035, 0.035, 0.03]), 1.0
    b.refresh()
    sure = landmarks.Landmarks.find
    landmarks.Landmarks.find = lambda self, d, takes, *a: None if len(takes) == 1 else sure(self, d, takes, *a)
    try:
        assert eyes(al.Controller(b.bm, b.bd))
    finally:
        landmarks.Landmarks.find = sure
    assert eyes.log[-1]["pictures"] == 4
    assert np.hypot(*b.off()[:2]) < 0.008
    eyes.close()


def test_finds_a_loose_thing():
    """A box that lies loose, where the robot has it in the wrong place: a look puts it right."""
    sub = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><light pos="0 0 3"/>
      <geom name="top" type="box" size=".6 .4 .02" pos="0 .7 .8" rgba=".8 .7 .6 1"/>
      <body name="can" pos=".05 .6 .88"><freejoint/><geom type="box" size=".05 .03 .06" rgba=".2 .4 .7 1"/></body>
      <body name="base_link" pos="0 0 1.5"><joint name="base_x" type="slide" axis="1 0 0"/><joint name="base_y" type="slide" axis="0 1 0"/>
        <joint name="base_yaw"/><geom size=".01" mass="1" contype="0" conaffinity="0"/>
        <camera name="head_cam" pos="0 0 0" xyaxes="1 0 0 0 .7 .7"/>""" + "".join(
        f'<body name="link_{k}"><geom size=".001" mass=".01" contype="0" conaffinity="0"/></body>' for k in ("r7l", "r7r", "l7l", "l7r")) + """</body></worldbody>
      <actuator><velocity name="base_x" joint="base_x"/><velocity name="base_y" joint="base_y"/><velocity name="base_yaw" joint="base_yaw"/></actuator></mujoco>""")
    from vision.camera import Camera

    e = mujoco.MjData(sub)
    mujoco.mj_forward(sub, e)
    b = belief.Belief(sub, e, perfect=True)
    b.believe("can", 0.02, -0.015, np.radians(8))
    assert np.hypot(*b.off_body("can")[:2]) > 0.02
    b.mounts["head_cam"] = np.zeros(3), np.zeros(3)  # finding the thing only
    cam, marks = Camera(b.bm, "head_cam", depth="none"), landmarks.Landmarks(b.bm)
    fix = marks.find_thing(b.bd, cam.see(b.bd), "can", (0.02, 0.02, np.radians(8)))
    assert fix.sure
    b.believe("can", fix.x, fix.y, fix.turn)
    off = b.off_body("can")
    assert np.hypot(*off[:2]) < 0.004 and abs(off[2]) < np.radians(2)
    # so few edges that it vanishes whenever it's drawn again where it seemed to be
    drawn, turns = marks.expect, 5
    for last in (turns, turns + 4):
        left = iter([True] * last)
        marks.expect = lambda *a, **k: drawn(*a, **k) if next(left, False) else (np.zeros((0, 3)), np.zeros((0, 3)))
        assert marks.find_thing(b.bd, cam.see(b.bd), "can", (0.02, 0.02, np.radians(8))) is None
    cam.close(), marks.close()
