"""Water in a carried container, dry food pieces, and the pouring geometry (no full run: that
is sim/cat_feeding/film.py)."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim")]

from homebot import skills  # noqa: E402
from homebot.scenes import SCENES  # noqa: E402
from homebot.simple_env import OPTION  # noqa: E402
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
