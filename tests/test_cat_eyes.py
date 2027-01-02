"""Following the cat, and finding the wand, in pictures with faults and mounting error (homebot/cat_eyes.py, wand_eyes.py)."""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "household"), str(REPO / "robot")]
warnings.filterwarnings("ignore")
os.environ.setdefault("MUJOCO_GL", "egl")

import cat_wand as cw  # noqa: E402
import mujoco  # noqa: E402
from cat import Cat  # noqa: E402

from homebot.animals import CREEP, CatGuard  # noqa: E402
from homebot.cat_eyes import CatSight, FloorEyes  # noqa: E402
from homebot.simple_env import OPTION, SimpleEnv, make_context  # noqa: E402
from homebot.wand_eyes import WandFinder, aim_head, head_angles  # noqa: E402

FLOOR = ('<light pos="0 0 3" diffuse="0.7 0.7 0.7"/><light pos="3 0 3" diffuse="0.5 0.5 0.5"/><light pos="0 0 4" dir="0 0 -1" directional="true" diffuse="0.5 0.5 0.5"/><geom name="floor" type="plane" size="6 6 0.1" rgba="0.6 0.5 0.4 1"/>'
         '<body name="box" pos="2.2 -0.9 0.3"><geom type="box" size="0.2 0.3 0.3" rgba="0.5 0.3 0.2 1"/></body>'
         '<body name="wall" pos="4 0 1"><geom type="box" size="0.05 4 1" rgba="0.8 0.8 0.8 1"/></body>')
ROBOTS = ("tall_onepost", "pitch_onepost")


def make(robot, xy, seed=1):
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{FLOOR}{Cat.mjcf(xy)}</worldbody></mujoco>", robot=robot, eyes=True, seed=seed)
    cat = Cat(env.model, env.data, seed=0, mood="still")
    ctx = make_context(env)
    ctx.world.believe_joint("cat_z", -5.0)
    watch = CatSight(FloorEyes(ctx.world, ("cat",)), env.robot)
    env.robot.guard = CatGuard(watch, env.robot)
    return ctx, env, cat, watch


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_cat_is_found_by_camera_and_kept_in_the_picture(robot):
    _, env, cat, watch = make(robot, (1.9, 0.5))
    assert watch.xy is None
    assert watch.eyes.inside_furniture(np.array([[2.2, -0.9], [1.0, 0.0], [0.0, 0.0]])).tolist() == [True, False, False]
    env.robot.wait(1.0)
    assert watch.age < 0.6 and np.linalg.norm(watch.xy - cat.pos[:2]) < 0.20
    pan = float(env.robot.d.actuator("head_pan").ctrl[0])
    env.data.qpos[env.model.joint("cat_y").qposadr[0]] -= 0.6  # to the right: the head has to follow
    env.robot.wait(1.2)
    assert watch.age < 0.6 and np.linalg.norm(watch.xy - cat.pos[:2]) < 0.25
    assert env.robot.d.actuator("head_pan").ctrl[0] > pan + 0.1


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_low_camera_sees_the_cat_and_the_free_floor(robot):
    ctx, env, cat, _ = make(robot, (1.9, 0.3))
    low = FloorEyes(ctx.world, ("cat",), cam="base_cam")
    found = low.look()
    assert len(found) == 1 and np.linalg.norm(found[0][0] - cat.pos[:2]) < 0.25
    assert low.clear(np.array([[1.9, 0.3], [1.2, -0.05], [-1.0, 0.0]])).tolist() == [False, True, False]  # cat, floor, behind it
    env.data.qpos[env.model.joint("cat_z").qposadr[0]] = -4.0  # gone
    mujoco.mj_forward(env.model, env.data)
    assert low.look() == []


@pytest.mark.parametrize("robot", ROBOTS)
def test_out_of_sight_the_base_creeps_over_seen_floor_only(robot):
    _, env, _, watch = make(robot, (-2.0, 0.0))  # behind the robot, where the head can't look
    guard = env.robot.guard
    env.robot.wait(0.3)
    assert watch.age == float("inf")
    assert guard.base_speed((-0.1, 0.0)) == 0.0  # backwards, unseen
    for _ in range(12):
        ahead = guard.base_speed((0.1, 0.0))
        if ahead:
            break
        env.robot.wait(0.3)
    assert ahead == CREEP
    assert guard.base_speed((-0.1, 0.0)) == 0.0


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_wand_is_found_in_its_holder(robot):
    at = (1.3, 0.4, 0.9 + cw.BLOCK_H + 0.004)
    shelf = '<body name="shelf" pos="1.4 0.4 0.45"><geom type="box" size="0.2 0.6 0.45" rgba="0.7 0.7 0.7 1"/></body>'
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{FLOOR}{shelf}{cw.mjcf(at)}</worldbody><tendon>{cw.TENDON}</tendon></mujoco>",
                    robot=robot, eyes=True, seed=2)
    item = dict(id="cat_wand", sim_body="cat_wand", attached_bodies=["cat_toy"], location=dict(pos=list(at), known=True),
                features=dict(tip=dict(pos=[0, 0, cw.LENGTH]), string_m=cw.STRING, toy="cat_toy",
                              rod=dict(colour=[0.15, 0.35, 0.75], radius=0.004, **{"from": cw.HANDLE_L})))
    ctx = make_context(env, [item])
    w = ctx.world
    env.robot.wait(0.3)
    p, R = w.pose("cat_wand")
    w.place("cat_wand", p + [0.02, 0.12, 0], R)
    w.finders["cat_wand"] = WandFinder(w, "cat_wand", "wand_cup")
    w.marks().calibrate()
    w.b.since = max(w.b.since, 1.0)
    assert w.arrived()  # its own place first, as find_by_camera does: the wand's place on the map is no better than that
    aim_head(w, w.pose("cat_wand")[0] + [0, 0, 0.45])
    assert w.miss("cat_wand")[0] > 80
    assert w.look("cat_wand", turn=False)["cat_wand"]
    assert w.miss("cat_wand")[0] < 30  # 18 to 26 mm, depending on the noise
    p, R = w.pose("cat_wand")  # a later look starts from there, and isn't led astray when a hand hides the handle
    w.place("cat_wand", p + [0.02, -0.02, 0], R)
    see = w.finders["cat_wand"]
    import homebot.wand_eyes as we
    whole = we.of_colour
    we.of_colour = lambda rgb, c, **k: whole(rgb, c, **k) & (np.arange(len(rgb))[:, None] < np.nonzero(whole(rgb, c, **k))[0].mean())
    try:
        w.look("cat_wand", turn=False)
    finally:
        we.of_colour = whole
    assert see.found and w.miss("cat_wand")[0] < 35


@pytest.mark.parametrize("robot", ROBOTS)
def test_head_angles_point_the_camera(robot):
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{FLOOR}</worldbody></mujoco>", robot=robot, eyes=False)
    r = env.robot
    for goal in ((1.5, 0.8, 0.1), (1.0, -1.2, 0.9)):
        r.d.actuator("head_pan").ctrl[0], r.d.actuator("head_tilt").ctrl[0] = head_angles(r.m, r.d, r.base_pose()[2], goal)
        r.wait(1.0)
        c = r.m.camera("head_cam").id
        v = np.array(goal) - r.d.cam_xpos[c]
        assert -r.d.cam_xmat[c].reshape(3, 3)[:, 2] @ v / np.linalg.norm(v) > np.cos(np.radians(6))


def test_the_held_rods_turn_is_worked_out_over_several_pictures():
    """Drawn pictures: a rod that turned 17 degrees between the fingers, pointing partly away from the camera."""
    import cv2
    from types import SimpleNamespace as NS

    from vision.camera import Frame

    from homebot.skills.manipulation import rot_about
    from homebot.wand_eyes import WandInHand

    w = WandInHand.__new__(WandInHand)
    w.rod, w.tip, w.k, w.item, w.rng = {"colour": [0.15, 0.35, 0.75], "from": 0.3}, 1.0, 1, 0, np.random.default_rng(0)
    now = {}
    w.w = NS(pose=lambda i: now["believed"], b=NS(grip={1: ("r",)}, _hand=lambda s: now["hand"], put=lambda k, p, R: now.update(believed=(p, R))))
    cam, down = np.array([0.0, 0, 1.4]), np.radians(35)
    look = np.array([[0, -np.sin(down), np.cos(down)], [-1, 0, 0], [0, -np.cos(down), -np.sin(down)]])  # x right, y down, z ahead
    used = 0
    for k in range(12):
        H = rot_about([0, 0, 1.0], 0.5 - 0.1 * k) @ rot_about([0, 1.0, 0], 0.9 + 0.03 * k)  # the arm swings round
        c = np.array([0.7, 0.0, 1.0])
        if k == 0:
            now["believed"] = c, H
        now["hand"] = c, H
        ax = (H @ rot_about([0, 1.0, 0], 0.30))[:, 2]
        f = Frame(np.full((720, 1280, 3), 150, np.uint8), np.zeros((720, 1280)), 514.0, cam, look)
        a, b = f.project(c + np.outer([0.3, 1.0], ax)).round().astype(int).tolist()
        cv2.line(f.rgb, a, b, (38, 89, 191), 4)
        used += w._rod(f)
    p, R = now["believed"]
    assert used >= 8 and np.degrees(np.arccos(R[:, 2] @ ax)) < 3.0


@pytest.mark.parametrize("turned,lean", [(0, 0), (40, 0), (-35, 15)])
def test_a_big_turn_of_the_held_rod_is_found_by_a_survey(turned, lean):
    """Drawn pictures: a tug turned the rod far between the fingers, or not at all, and the robot still believes the old angle."""
    import cv2
    from types import SimpleNamespace as NS

    from vision.camera import Frame

    from homebot.skills.manipulation import rot_about
    from homebot.wand_eyes import WandInHand

    w = WandInHand.__new__(WandInHand)
    w.rod, w.tip, w.k, w.item, w.rng = {"colour": [0.15, 0.35, 0.75], "from": 0.3}, 1.0, 1, 0, np.random.default_rng(0)
    now = {}
    w.w = NS(pose=lambda i: now["believed"], b=NS(grip={1: ("r",)}, _hand=lambda s: now["hand"], _places=lambda: None,
                                                  put=lambda k, p, R: now.update(believed=(p, R))))
    cam, down = np.array([0.0, 0, 1.4]), np.radians(35)
    look = np.array([[0, -np.sin(down), np.cos(down)], [-1, 0, 0], [0, -np.cos(down), -np.sin(down)]])
    w.frames = []
    for k in range(6):  # the arm swings round meanwhile
        H = rot_about([0, 0, 1.0], 0.9 - 0.12 * k) @ rot_about([0, 1.0, 0], 1.3)
        c = np.array([0.7, 0.0, 1.0])
        now["hand"] = c, H
        if k == 0:
            now["believed"] = c, H
            w._rod(Frame(np.full((720, 1280, 3), 150, np.uint8), np.zeros((720, 1280)), 514.0, cam, look))
        ax = H @ w._turned(np.radians(turned), np.radians(lean))[1][:, 2]
        f = Frame(np.full((720, 1280, 3), 150, np.uint8), np.zeros((720, 1280)), 514.0, cam, look)
        a, b = f.project(c + np.outer([0.3, 1.0], ax)).round().astype(int).tolist()
        cv2.line(f.rgb, a, b, (38, 89, 191), 4)
        w._rod(f)
    assert w.survey() and np.degrees(np.arccos(min(1.0, now["believed"][1][:, 2] @ ax))) < 4.0


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_camera_at_the_back_sees_the_cat_behind(robot, monkeypatch):
    monkeypatch.setenv("HOMEBOT_REAR_CAM", "1")
    monkeypatch.setattr(sys.modules[__name__], "FLOOR", FLOOR + '<body name="back" pos="-4 0 1"><geom type="box" size="0.05 4 1" rgba="0.8 0.8 0.8 1"/></body>')
    ctx, env, cat, watch = make(robot, (-2.2, 0.0))
    watch.low = (FloorEyes(ctx.world, ("cat",), cam="rear_cam"),)
    env.robot.wait(1.0)
    assert watch.age < 0.6 and np.linalg.norm(watch.xy - cat.pos[:2]) < 0.25
    assert env.robot.guard.base_speed((-0.1, 0.0)) >= CREEP  # backwards, with the cat in view over a metre away


@pytest.mark.parametrize("robot, cover", [*((r, "") for r in ROBOTS), ("tall_onepost", "axle")])
def test_a_cat_right_behind_the_base_stops_it_and_empty_floor_does_not(robot, cover, monkeypatch):
    """The back camera can't see the first 15 cm of floor behind the base, but it sees a cat sticking up there. With the cover it sits
    higher, and once saw too little floor to ever back up."""
    monkeypatch.setenv("HOMEBOT_COVER", cover)
    monkeypatch.setenv("HOMEBOT_REAR_CAM", "1")
    monkeypatch.setattr(sys.modules[__name__], "FLOOR", FLOOR + '<body name="back" pos="-4 0 1"><geom type="box" size="0.05 4 1" rgba="0.8 0.8 0.8 1"/></body>')
    ctx, env, cat, watch = make(robot, (3.0, 1.5))
    watch.low = (FloorEyes(ctx.world, ("cat",), cam="rear_cam"),)
    x, y, _ = env.robot.base_pose()
    jx, jy = (env.model.joint(j).qposadr[0] for j in ("cat_x", "cat_y"))
    for back, side, free in ((None, 0, True), (0.5, 0.0, False), (0.55, 0.3, False), (0.7, 0.0, False), (0.9, -0.3, False)):
        if back is not None:
            env.data.qpos[jx], env.data.qpos[jy] = x - 0.257 - back - (0.06 if cover else 0.0) - cat.origin[0], y + side - cat.origin[1]
            mujoco.mj_forward(env.model, env.data)
        watch.empty_at[:] = -1e9  # what it saw before doesn't count
        found = watch.low[0].look()
        clear = watch.low[0].clear(watch.cells)
        for xy, *_ in found:
            clear &= np.linalg.norm(watch.cells - xy, axis=1) > 0.3
        watch.empty_at[clear] = watch.clock()
        assert (watch.base_unseen((-0.3, 0.0)) > 0) == free, (back, side)


def test_the_made_up_cat_moves_the_same_whether_the_robot_uses_its_eyes_or_not(monkeypatch):
    """The cat pushes itself along with applied forces, and with eyes those come from the robot's copy of the scene."""
    sys.path.insert(0, str(REPO / "sim" / "cat_play"))
    monkeypatch.setenv("HOMEBOT_ROBOT", "tall_onepost")
    import cat_play
    went = []
    for eyes in ("", "1"):
        monkeypatch.setenv("HOMEBOT_EYES", eyes)
        ctx, env, _ = cat_play.setup(3, None)
        cat = env.props["cat"]
        env.robot.guard.watch.find = lambda: None  # not looking saves time
        a = cat.pos[:2].copy()
        env.robot.wait(6.0)
        went.append((float(np.linalg.norm(cat.pos[:2] - a)), float(cat.pos[2])))
    assert went[0][0] > 0.3 and abs(went[1][0] - went[0][0]) < 0.3 and abs(went[1][1]) < 0.05, went


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_head_keeps_clear_of_the_arms(robot):
    """It once turned after the cat and hit the raised upper arm with 130 N."""
    from types import SimpleNamespace

    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{FLOOR}</worldbody></mujoco>", robot=robot)
    r, m = env.robot, env.robot.m
    sight = CatSight(SimpleNamespace(inside_furniture=lambda cells: None), r)
    rng, near = np.random.default_rng(0), 0
    arm = [j for j in range(m.njnt) if m.joint(j).name.startswith("joint_r")]

    def gap(pan):
        s = sight._spare
        s.qpos[:] = r.d.qpos
        s.qpos[sight._hq] = pan, -0.2
        mujoco.mj_kinematics(m, s)
        return min(mujoco.mj_geomDistance(m, s, h, a, 0.1, None) for h in sight._hg for a in sight._ag)

    for _ in range(1500):
        for j in arm:
            r.d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
        want = rng.uniform(-1.5, 1.5)
        got, _ = sight._clear_of_arms(want, -0.2)
        if gap(want) < 0.015:
            near += 1
            assert gap(got) >= min(0.02, max(gap(p) for p in np.linspace(-1.5, 1.5, 21)) - 1e-6)
        else:
            assert gap(want) < sight.HEAD_ROOM or got == want
    assert near
