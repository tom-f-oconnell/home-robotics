"""Water in a carried container, dry food pieces, and the pouring geometry (no full run: that
is sim/cat_feeding/film.py)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is loaded: the camera tests draw pictures

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim")]

from homebot import skills  # noqa: E402
from homebot.amounts import height, volume  # noqa: E402
from homebot.scenes import SCENES  # noqa: E402
from homebot.simple_env import OPTION  # noqa: E402
from homebot.skills.candidates import pouring  # noqa: E402
from homebot.tasks import load_task, validate  # noqa: E402
from household import dry_food  # noqa: E402


@pytest.fixture(scope="module", params=["tall_onepost", "pitch_onepost"])
def scene(request):
    mp = pytest.MonkeyPatch()
    mp.setenv("HOMEBOT_ROBOT", request.param)
    yield request.param, *SCENES["cat_feeding"].setup(0, None)[:2]
    mp.undo()


def test_task_is_valid():
    skills.load_candidates()
    assert not validate(load_task("refill_cat_water_and_food"))


def test_water_has_weight_and_stays_in(scene):
    _, ctx, env = scene
    w, m = env.props["water"], env.model
    b, before = m.body("decanter").id, float(m.body_subtreemass[0])
    w.ml = 600.0
    env.robot.wait(0.2)
    assert m.body_mass[b] == pytest.approx(0.79, abs=0.005)
    assert m.body_subtreemass[b] == pytest.approx(m.body_mass[b])  # if not, a held decanter spins out of the hand
    assert m.body_subtreemass[0] - before == pytest.approx(0.6, abs=0.005)
    assert w.ml == pytest.approx(600) and w.spilled == 0


def test_water_runs_out_as_it_tips(scene):
    w = scene[2].props["water"]
    left = [w.ml_left_at(np.radians(a)) for a in (30, 60, 80, 90, 100)]
    assert left == sorted(left, reverse=True) and left[0] > 950 and left[1] > 750 and left[-1] < 20


def test_hand_turns_about_its_last_motor(scene):
    robot, ctx, env = scene
    r = env.robot
    p0, R0 = r.tcp_pose("right")
    want, _ = r._rolled("right", p0, R0, 0.5)
    r.roll_hand("right", 0.5, 0.8)
    r.wait(0.3)
    p1, _ = r.tcp_pose("right")
    assert np.linalg.norm(p1 - want) < 0.004
    assert (np.linalg.norm(p1 - p0) > 0.03) == (robot == "tall_onepost")  # AhaRobot's own wrist axis runs 7 cm beside the fingers


def test_kibble_stays_in_a_cup_and_pours_out():
    k = dry_food.kibble(40, (0, 0, 0.75)).replace('contype="0" conaffinity="0"', "").replace('gravcomp="1"', "")
    cup = dry_food.food_cup("cup", (0, 0, 0)).replace("<freejoint/>", "")
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco>{OPTION}<worldbody><geom type="plane" size="2 2 .1"/><body pos="0 0 0.9"><joint name="r" axis="1 0 0" damping="1"/>{cup}</body>{k}</worldbody>'
        '<actuator><position joint="r" kp="200" kv="10"/></actuator></mujoco>')
    m.opt.tolerance = m.opt.noslip_tolerance = 1e-13
    d = mujoco.MjData(m)
    high = lambda: sum(d.body(f"kibble{i}").xpos[2] > 0.7 for i in range(40))
    while d.time < 1.0:
        mujoco.mj_step(m, d)
    held = high()
    while d.time < 4.5:
        d.ctrl[0] = np.radians(120) * min(1, (d.time - 1) / 2)
        mujoco.mj_step(m, d)
    assert held >= 15 and high() == 0


# ------------------------------------------------------------ by camera (homebot/eyes.py)
def test_amounts_and_heights_agree():
    steps, top = [(0.006, 0.041), (0.1, 0.035)], 0.24
    for ml in (50, 400, 700):
        assert volume(steps, top, height(steps, top, ml)) == pytest.approx(ml, abs=1)


@pytest.fixture(scope="module", params=["tall_onepost", "pitch_onepost"])
def seen(request):
    mp = pytest.MonkeyPatch()
    mp.setenv("HOMEBOT_ROBOT", request.param)
    mp.setenv("HOMEBOT_EYES", "1")
    skills.load_candidates()
    yield SCENES["cat_feeding"].setup(3, None)[:2]
    mp.undo()


def test_things_are_found_by_camera(seen):
    """With the camera's mounting error, the robot's own place a few cm off and the things moved from where the map has them."""
    ctx, env = seen
    w = ctx.world
    wrong = {it: w.miss(it)[0] for it in ("decanter", "water_bowl", "food_bowl")}
    assert max(wrong.values()) > 15  # it really doesn't know before it looks
    for it in ("decanter", "dispenser", "food_cup", "water_bowl", "food_bowl"):
        assert pouring._find(ctx, it), it
        far = np.linalg.norm(w.b.bd.cam("head_cam").xpos[:2] - w.pose(it)[0][:2]) > 1.3
        # from across the kitchen a pixel up or down is a centimetre on the counter; the skills look again from close by and take up to 5 cm
        assert w.miss(it)[0] < (30 if far else 12), (it, far, w.miss(it))
    assert np.linalg.norm(env.belief.mounts["head_cam"][0]) > 1e-4  # the camera did sit wrong


def test_water_line_is_read_in_the_bowl(seen):
    ctx, env = seen
    bowl = env.props["water"].bowls["water_bowl"]
    assert pouring._find(ctx, "water_bowl")
    for ml in (150, 450):
        bowl["ml"] = ml
        env.robot.wait(0.1)
        ctx.memory["amounts"].summed.clear()
        got = ctx.world.read_level("water_bowl")
        assert got is not None and abs(got - ml) < 80, (ml, got)  # 80 ml is 5 mm of water
