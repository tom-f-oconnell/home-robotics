"""Wet cat food: the simulated can, holder and pedal can behave as their notes say. The whole job takes
about seven minutes; run `python -m homebot.run serve_wet_food --candidates` for that."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim"), str(REPO / "sim" / "household"), str(REPO / "robot" / "aharobot")]

from homebot import core, skills  # noqa: E402
from household import food_can, pedal_can  # noqa: E402


@pytest.fixture(autouse=True)
def _roll_setting_back():
    """The kitchen scene asks for exact hand rolls, a setting that all simulated robots share."""
    from homebot.robot import Controller

    before = Controller.EXACT_ROLL
    yield
    Controller.EXACT_ROLL = before


def _can_alone(size="3oz"):
    c = food_can.can("can", size)
    xml = (f'<mujoco><compiler angle="degree"/><option timestep="0.002" cone="elliptic" impratio="10" noslip_iterations="10"/><asset>{c.assets}</asset>'
           f'<worldbody><geom type="plane" size="1 1 .1"/>{c.body}</worldbody>{c.extra}</mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    return c, m, mujoco.MjData(m)


@pytest.mark.parametrize("force, opens", [(30.0, False), (75.0, True)])
def test_lid_only_opens_above_the_set_pull(force, opens):
    """Pull the tab's far end straight up, with the can itself held still."""
    c, m, d = _can_alone()
    phys = food_can.CanPhysics(m, c)
    mujoco.mj_forward(m, d)
    tab = m.body(c.tab).id
    q0 = d.qpos[:7].copy()
    for _ in range(1500):
        d.xfrc_applied[tab] = 0
        ring = d.xpos[tab] + d.xmat[tab].reshape(3, 3) @ np.array([-c.dim["tab"], 0, 0])
        f = np.array([0, 0, force])
        d.xfrc_applied[tab] = np.r_[f, np.cross(ring - d.xipos[tab], f)]
        mujoco.mj_step(m, d)
        phys(m, d)
        d.qpos[:7], d.qvel[:6] = q0, 0  # a perfect holder
        if phys.opened:
            break
    assert phys.popped is opens


def test_task_file_uses_known_skills_and_items():
    skills.load_candidates()
    task = json.loads((REPO / "homebot" / "tasks" / "serve_wet_food.json").read_text())
    assert [s["skill"] for s in task["steps"] if s["skill"] not in core.SKILLS] == []
    steps = [s["id"] for s in task["steps"]]
    assert steps.index("open") < steps.index("loosen") < steps.index("turn_out") < steps.index("throw_away") < steps.index("serve")


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_base_opens_the_trash_can_with_its_wedge(robot, monkeypatch):
    monkeypatch.setenv("HOMEBOT_ROBOT", robot)
    from homebot.scenes import SCENES

    ctx, env, _ = SCENES["cat_wet_food"].setup(0, None)
    tc = ctx.tools.get("trash_can")
    q, Q = ctx.world.pose("trash_can")
    end, out = q + Q @ np.array(tc["pedal"]["end"]), Q @ np.array(tc["pedal"]["out"])
    r = env.robot
    r.retract()
    at = end[:2] + out[:2] * (0.129 + 0.06)
    assert r.drive_to(at[0], at[1], float(np.arctan2(-out[1], -out[0])))
    push = r.push_ahead(0.15, force=120.0, done=lambda: ctx.world.lid_open_deg("trash_can") > 74)
    assert ctx.world.lid_open_deg("trash_can") > 60, push
    r.push_ahead(0)
    r.push_ahead(-0.2)
    r.wait(0.8)
    assert ctx.world.lid_open_deg("trash_can") < 5


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_finds_the_can_and_its_tab_by_camera(robot, monkeypatch):
    """From a map that is centimetres out and a can turned any way: the head camera finds things well enough to go there,
    the camera on the wrist well enough to hook the tab. Both cameras sit a little differently than the robot believes."""
    monkeypatch.setenv("HOMEBOT_ROBOT", robot)
    monkeypatch.setenv("HOMEBOT_EYES", "1")
    from homebot import looking
    from homebot.scenes import SCENES
    from homebot.skills.candidates import cans

    skills.load_candidates()
    ctx, env, _ = SCENES["cat_wet_food"].setup(1, None)
    w = ctx.world
    assert w.miss("cat_food")[0] > 15 and w.miss("cat_food")[2] > 20
    ctx.robot.retract()
    assert ctx.robot.drive_to(1.25, -0.45, np.pi / 2)
    assert all(looking.head(ctx, "cat_food", "cat_food_2", "cat_dish").values())
    assert max(w.miss(i)[0] for i in ("cat_food", "cat_food_2", "cat_dish")) < 12
    assert cans._see_tab(ctx, "cat_food", "right", "top") is None
    assert w.miss("cat_food")[0] < 2 and w.miss("cat_food")[2] < 3
