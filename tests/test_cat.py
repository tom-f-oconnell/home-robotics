"""The stand-in cat and the cat guard: the robot stands still by the time the cat gets to it."""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "household")]
warnings.filterwarnings("ignore")
os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported, for tests that render later in the same run

import mujoco  # noqa: E402
import cat as cat_module  # noqa: E402
from cat import Cat, WhoPushes  # noqa: E402

from homebot.animals import CatGuard, CatInTheWay, CatWatch, SkirtSwitches  # noqa: E402
from homebot.robot import tcp_frame  # noqa: E402
from homebot.simple_env import OPTION, SimpleEnv  # noqa: E402

FLOOR = '<geom name="floor" type="plane" size="6 6 0.1" friction="0.8 0.005 0.0001"/>'
ROBOTS = ("tall_onepost", "pitch_onepost")


def make(robot, xy, mood="still", guard=True, seed=0):
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{FLOOR}{Cat.mjcf(xy)}</worldbody></mujoco>", robot=robot)
    m, d = env.model, env.data
    cat = Cat(m, d, seed=seed, mood=mood)
    env.hooks.append(cat.step)
    if guard:
        env.robot.guard = CatGuard(CatWatch(lambda: cat.pos[:2], lambda: float(d.time), seed=seed), env.robot, patience=3.0)
    env.robot.wait(0.4)
    return env, cat


@pytest.mark.parametrize("robot", ROBOTS)
def test_base_drives_when_far_and_stops_short_of_a_near_cat(robot):
    env, _ = make(robot, (-3.5, 2.0))
    assert env.robot.drive_to(0.6, 0.0, 0.0)
    assert env.robot.guard.log["base_held_s"] == 0.0
    env, _ = make(robot, (0.85, 0.0))
    assert not env.robot.drive_to(0.4, 0.0, 0.0)
    assert env.robot.last_drive["stopped"] in ("cat in the way", "no clear route")
    assert env.robot.base_gap((0.85, 0.0)) > 0.60  # it may creep up to 70 cm from the cat, then stops (it looks 10 times a second)


@pytest.mark.parametrize("robot", ROBOTS)
def test_base_is_still_or_creeping_when_a_running_cat_arrives(robot):
    """The cat bolts at the driving robot at 3 m/s from the worst moment on."""
    for start in (2.2, 2.8, 3.6):
        env, cat = make(robot, (start + 0.4, 0.0))
        m, d, dof = env.model, env.data, env.model.joint("base_x").dofadr[0]
        hit = []

        def bolt(m, d):
            d.qvel[cat.v[0]] = -3.0 if not hit else 0.0
            if not hit and env.robot.base_gap(cat.pos[:2]) < 0.45:  # nose 20 cm from the base, before it bumps into anything
                hit.append(abs(d.qvel[dof]))

        go = [False]
        env.hooks.append(lambda m, d: bolt(m, d) if go[0] else go.__setitem__(0, d.qvel[dof] > 0.2 or d.time > 6))
        env.robot.drive_to(1.0, 0.0, 0.0)
        assert hit and hit[0] <= 0.105, (start, hit)


@pytest.mark.parametrize("robot", ROBOTS)
def test_arm_holds_while_the_cat_is_at_it(robot):
    env, cat = make(robot, (-3.0, 0.0))
    r = env.robot
    p, R = r.tcp_pose("right")
    q = np.array([env.data.ctrl[a] for a in r.ctrl.aids["r"]])
    r.move_joint_targets({"right": q + [0.1, 0, 0, 0, 0, 0]}, 0.8)  # cat far away: moves
    assert r.tcp_pose("right")[0][2] - p[2] > 0.07
    cat.d.qpos[cat.q[0]] = p[0] - cat.origin[0]
    cat.d.qpos[cat.q[1]] = p[1] - cat.origin[1]
    cat.d.qpos[cat.q[3]] = np.pi / 2  # side on, or its tail is in the base
    r.wait(0.6)
    with pytest.raises(CatInTheWay):
        r.move_joint_targets({"right": q}, 0.8)
    assert r.guard.log["arms_held_s"] > 2.5


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_cat_under_the_other_arm_does_not_hold_up_the_one_that_moves(robot):
    env, cat = make(robot, (-3.0, 0.0))
    r = env.robot
    other = r.tcp_pose("left")[0]
    cat.d.qpos[cat.q[0]], cat.d.qpos[cat.q[1]] = other[0] + 0.15 - cat.origin[0], other[1] + 0.15 - cat.origin[1]
    r.wait(0.6)
    assert r.guard.arm_speed() == r.guard.arm_speed(("left",)) == 0.0 < r.guard.arm_speed(("right",))


def test_the_made_up_cat_comes_back_in_through_the_doorway():
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "cat_play"))
    import cat_play

    room = SimpleNamespace(length=4.4, door=(0.3, 0.9))
    me, goal = np.array([-2.9, -1.5]), np.array([-1.0, -1.5])  # outside, with the wall in between
    for _ in range(200):
        to = cat_play.through_the_door(room, me, goal)
        step = np.asarray(to) - me
        new = me + step * min(1.0, 0.05 / max(np.linalg.norm(step), 1e-9))
        if (me[0] < -2.2) != (new[0] < -2.2):
            assert abs(new[1] - 0.3) < 0.45 - 0.1
        me = new
    assert np.linalg.norm(me - goal) < 0.01


def test_an_unseen_cat_stops_the_robot():
    env, _ = make("tall_onepost", (-3.0, 0.0))
    env.robot.guard.watch.miss = 1.1
    env.robot.wait(1.5)
    assert env.robot.guard.base_speed() == 0.0  # nothing seen for a while


def test_guard_is_off_by_default():
    env, _ = make("tall_onepost", (-3.0, 0.0), guard=False)
    assert env.robot.guard is None


@pytest.mark.parametrize("robot", ROBOTS)
def test_an_arm_line_keeps_one_arm_shape_and_arm_to_gets_there(robot):
    """Straight lines without the arm swinging over to another shape, and a planned way back home."""
    env, _ = make(robot, (-3.5, 2.0))
    r = env.robot
    R = tcp_frame([0, 0, -1], [0, 1, 0])
    s = r.shoulder("right")
    a, b = np.array([s[0] + 0.32, s[1], 0.8]), np.array([s[0] + 0.40, s[1], 0.8])
    line = r.arm_line("right", [(a, R), (b, R)])
    assert line is not None, r.last_unreachable
    qs = line[0] + line[1]
    assert max(np.abs(q - p)[1:].max() for p, q in zip(qs, qs[1:])) <= 0.35
    assert r.arm_to("right", qs[0]), r.last_unreachable
    r.follow_line("right", line[1], 1.0, (b, R))
    assert np.linalg.norm(r.tcp_pose("right")[0] - b) < 0.01
    assert r.arm_to("right", r._home("right")) and not r.self_contact


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_switch_behind_the_skirt_stops_a_base_that_cannot_see_the_cat(robot, monkeypatch):
    """The cat sits behind the base and the cameras say the way is free. Without switches the base creeps on, pushing it along."""
    monkeypatch.setenv("HOMEBOT_COVER", "1")
    pushed = {}
    for with_switches in (False, True):
        env, cat = make(robot, (-1.0, 0.0))  # its side is turned to the robot's back
        m, d, r = env.model, env.data, env.robot
        r.guard.watch = type("Blind", (CatWatch,), {"base_unseen": lambda self, v: 0.1})(lambda: None, lambda: float(d.time))
        r.guard.patience = 2.0
        switches = SkirtSwitches(m, d)
        assert switches.fitted
        if with_switches:
            r.guard.pressed = switches
        f6 = np.zeros(6)
        cover, cat_g, n = set(switches.parts), {i for i in range(m.ngeom) if m.geom_bodyid[i] == cat.bid}, [0.0]

        def meter(m, d):
            touch = False
            for i, c in enumerate(d.contact[:d.ncon]):
                if cover & {c.geom1, c.geom2} and (c.geom1 in cat_g or c.geom2 in cat_g):
                    mujoco.mj_contactForce(m, d, i, f6)
                    touch |= abs(f6[0]) > 1.0  # N: fur just touched is no push
            n[0] += m.opt.timestep * (touch and abs(d.ctrl[m.actuator("base_x").id]) > 0.03)

        env.hooks.append(meter)
        why = r._drive_leg(-0.9, 0.0, 0.0)
        pushed[with_switches] = n[0]
        if with_switches:
            assert why == "cat in the way"
            assert r._drive_leg(0.2, 0.0, 0.0) is None  # away from it is allowed
            assert r.guard.log["touched_s"] > 0
    assert pushed[False] > 1.0 and pushed[True] < 0.3, pushed


def hit(robot, creep, speed, wall=False, seconds=1.6):
    """(largest force on the cat, largest part of it that counts as the robot's), N over 0.1 s, when a cat runs at the back of the base, or sits
    behind it with a wall at its other side (speed 0), and the base backs up at `creep` m/s."""
    block = '<geom name="wall" type="box" size="0.05 1 0.5" pos="-1.25 0 0.5"/>' if wall else ""
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{FLOOR}{block}{Cat.mjcf((-1.06 if wall else -1.3 if speed else -1.0, 0.0), yaw=90 if wall else 0)}</worldbody></mujoco>", robot=robot)
    m, d = env.model, env.data
    cat = Cat(m, d, seed=0, mood="still")
    who = WhoPushes(m, d, cat)
    if speed:
        cat.state, cat.goal = "visit", np.zeros(3)
    of_robot = {i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]] == m.body_rootid[m.body("base_link").id]}
    base, f6, mean, top, v = m.actuator("base_x").id, np.zeros(6), np.zeros(2), np.zeros(2), 0.0
    for _ in range(int(seconds / m.opt.timestep)):
        v += np.clip(-creep - v, -0.5 * m.opt.timestep, 0.5 * m.opt.timestep)
        d.ctrl[base] = v
        who.step()
        cat.step(m, d)
        mujoco.mj_step(m, d)
        now = np.zeros(2)
        for i in range(d.ncon):
            c = d.contact[i]
            on = [m.geom_bodyid[g] == cat.bid for g in (c.geom1, c.geom2)]
            o = c.geom2 if on[0] else c.geom1
            if on[0] != on[1] and o in of_robot:
                mujoco.mj_contactForce(m, d, i, f6)
                now += abs(f6[0]), who.robots(o, i, abs(f6[0]), c.frame[:3] * (-1.0 if on[0] else 1.0))
        mean += (now - mean) * m.opt.timestep / 0.1
        top = np.maximum(top, mean)
    return top


@pytest.mark.parametrize("robot", ROBOTS)
def test_what_the_robot_adds_to_a_hit_is_what_it_is_worse_than_standing_still(robot, monkeypatch):
    monkeypatch.setenv("HOMEBOT_COVER", "1")
    for speed in (1.0, 2.0):
        monkeypatch.setattr(cat_module, "TROT", speed)
        still, none = hit(robot, 0.0, speed)
        assert still > 20 and none == 0.0
        for creep in (0.1, 0.3):
            force, its = hit(robot, creep, speed)
            print(robot, speed, creep, round(still, 1), round(force, 1), round(its, 1))
            assert abs(its - (force - still)) < 5.0 and its > force - still - 1.0
    force, its = hit(robot, 0.1, 0.0, seconds=4.0)  # a sitting cat pushed along
    assert its > 0.9 * force > 2.0
    force, its = hit(robot, 0.1, 0.0, wall=True, seconds=5.0)  # trapped against a wall, the base stalls but goes on pushing
    print("wall", force, its)
    assert force > 50 and its > 0.9 * force


@pytest.mark.parametrize("robot", ROBOTS)
def test_with_the_plan_a_standing_base_keeps_its_place_and_lets_go_to_drive(robot, monkeypatch):
    """35 N on a rear corner, as of a cat that leans on it, and then the same base pushing on a wall."""
    monkeypatch.setenv("HOMEBOT_PLAN", "1")
    env = SimpleEnv(f'<mujoco>{OPTION}<worldbody>{FLOOR}<geom name="wall" type="box" size="0.05 2 0.5" pos="1.2 0 0.5"/></worldbody></mujoco>', robot=robot)
    m, d, r = env.model, env.data, env.robot
    r.wait(0.5)
    b, was = m.body("base_link").id, np.array(r.base_pose())
    lean = lambda m, d: mujoco.mj_applyFT(m, d, np.array([0.0, 35.0, 0.0]), np.zeros(3), d.xpos[b] + [-0.6, 0.0, 0.2], b, d.qfrc_applied)  # noqa: E731
    def hook(m, d):
        d.qfrc_applied[:] = 0
        lean(m, d)
    env.hooks.append(hook)
    r.wait(5.0)
    now = np.array(r.base_pose())
    assert np.hypot(*(now - was)[:2]) < 0.01 and abs(now[2] - was[2]) < 0.02
    env.hooks.clear()
    d.qfrc_applied[:] = 0
    assert r.drive_to(-0.4, 0.0, 0.0)  # and it lets go to drive
    x = m.actuator("base_x").id
    assert m.actuator_forcerange[x][1] == 175.0 and m.dof_frictionloss[m.joint("base_x").dofadr[0]] in (0.0, 150.0)


@pytest.mark.parametrize("cat_seen", (None, 1.0))
def test_holding_the_rod_out_to_look_at_it_swings_it_there_and_back(cat_seen, monkeypatch):
    """Only done by camera, so the runs with exact positions never get to these lines."""
    from types import SimpleNamespace

    from homebot.skills import play
    from vision import aim

    monkeypatch.setattr(aim, "turn_head", lambda *a: None)
    import homebot.wand_eyes as wand_eyes
    monkeypatch.setattr(wand_eyes, "head_angles", lambda *a: (0.0, 0.0))
    asked, went = [], []
    guard = None if cat_seen is None else SimpleNamespace(arm_speed=lambda hands=None: asked.append(hands) or cat_seen)
    robot = SimpleNamespace(guard=guard, m=None, d=None, ctrl=None, tcp_pose=lambda h: (np.zeros(3), np.eye(3)), base_pose=lambda: (0, 0, 0), wait=lambda s: None)
    ctx = SimpleNamespace(robot=robot, world=SimpleNamespace(pose=lambda i: (np.zeros(3), np.eye(3))))
    W = SimpleNamespace(hand="right", item="cat_wand", tip_len=1.0, axis_h=None, look=lambda: None)
    watch = SimpleNamespace(on_frame=SimpleNamespace(survey=lambda: True, unsure=False, frames=None, settled=False), _clear_of_arms=lambda *a: a)
    assert play._look_held_out(ctx, W, watch, lambda az, el, z: went.append((az, el)), 0.2, 1.5, 0.9) == "held out"
    assert min(e for _, e in went) == pytest.approx(np.radians(45)) and went[-1] == pytest.approx((0.2, 1.5))
    assert set(asked) == (set() if guard is None else {("right",)})
