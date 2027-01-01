"""Quick checks of the working dishwasher, and one robot step on each design."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_cycle  # noqa: E402
from motions import Controller, scene, wd  # noqa: E402


@pytest.fixture(autouse=True)
def defaults():
    yield
    scene.WORKING = False
    scene.BUTTON = "front"
    scene.use_dishwasher("simple")


def machine(robot="tall_onepost"):
    m, d, _ = run_cycle.build(robot, 0, dishes=False)
    ctrl = Controller(m, d)
    mc = wd.Machine(m, d).attach(ctrl)
    mc.set(lower=0.0, upper=0.0)
    return m, d, ctrl, mc


def push_door(d, mc, ctrl, tau, seconds):
    old = ctrl.on_step

    def step(m, d):
        old(m, d)
        d.qfrc_applied[mc.v["door_hinge"]] += tau

    ctrl.on_step = step
    ctrl.run(seconds)
    ctrl.on_step = old


def test_other_tasks_keep_the_fixed_door():
    assert not scene.WORKING
    m = mujoco.MjModel.from_xml_string(scene.build_mjcf(scene.sample_layout(0)))
    names = {m.joint(i).name for i in range(m.njnt)}
    assert "door_hinge" not in names and "pod_0_free" not in names


def test_door_stays_and_latches():
    _, d, ctrl, mc = machine()
    mc.set(door=0.8)
    ctrl.run(1.0)
    assert abs(mc.angle() - 0.8) < 0.03  # springs and friction hold it
    mc.set(door=0.1)
    push_door(d, mc, ctrl, -12.0, 1.0)
    assert not mc.door_shut  # too weak for the latch
    push_door(d, mc, ctrl, -28.0, 1.0)
    assert mc.door_shut
    ctrl.run(0.5)
    assert mc.door_shut


def test_only_two_presses_with_a_gap_start_it():
    _, d, ctrl, mc = machine()
    a = mc.q["start_button"]

    def press(gap):
        for q in (wd.BUTTON_TRAVEL, 0.0):
            d.qpos[a] = q
            mc._button()
            d.time += gap

    mc.set(door=0.0)
    press(0.05)
    press(0.05)
    assert mc.state == "awake"  # too quick: a bounce
    d.time += wd.MAX_GAP + 1
    mc._button()
    assert mc.state == "off"
    press(0.3)
    press(0.3)
    assert mc.state == "running"


def test_finished_wash_leaves_the_lid_open():
    _, _, ctrl, mc = machine()
    mc.set(lid_shut=True)
    ctrl.run(0.3)
    assert mc.lid_latched
    mc.finish_wash()
    ctrl.run(0.3)
    assert not mc.lid_latched and d_lid(mc) < -0.9 * wd.LID_TRAVEL


def d_lid(mc):
    return float(mc.d.qpos[mc.q["lid_slide"]])


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_robot_starts_a_shut_dishwasher(robot):
    pytest.importorskip("ompl")
    r = run_cycle.run(robot, 0, dishes=False, only="press")
    assert r["ok"] and r["machine"][-1][1].endswith("running")


def test_top_button_needs_the_door_shut_in_time():
    scene.BUTTON = "top"
    _, d, ctrl, mc = machine()
    a = mc.q["start_button"]
    for wait, state in ((wd.CLOSE_WITHIN + 1, "off"), (1.0, "running")):
        mc.set(door=0.4)
        for _ in range(2):
            for q in (wd.BUTTON_TRAVEL, 0.0):
                d.qpos[a] = q
                mc._button()
                d.time += 0.3
        assert mc.state == "shut me"
        d.time += wait
        mc._button()  # time passes with the door open
        mc.set(door=0.0)
        assert mc.state == state


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_robot_puts_a_stray_pod_back(robot):
    pytest.importorskip("ompl")
    from cycle import for_robot

    m, d, ctrl, mc = machine(robot)
    ctrl.run(0.5)
    c = for_robot(ctrl, robot)
    mouth, up = c.cup_frame()[0], c.cup_frame()[1][:, 1]
    a = m.joint("pod_0_free").qposadr[0]
    d.qpos[a:a + 7] = [*(mouth + [0.09, 0, 0] + 0.02 * up), 1, 0, 0, 0]
    ctrl.run(0.5)
    assert len(c.strays()) == 1
    assert c.step("clear stray pods", c.clear_door)
    assert not c.strays()


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_by_camera_press(robot):
    pytest.importorskip("ompl")
    r = run_cycle.run(robot, 0, dishes=False, only="press", camera=True)
    assert r["ok"] and r["machine"][-1][1].endswith("running")


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_by_camera_pod_in_the_cup(robot):
    """The wrist camera tells an empty cup from one with a pod in it, and the cup's rim gives the dishwasher's place."""
    pytest.importorskip("ompl")
    import sight

    scene.WORKING = True
    m, d, ctrl, mc = machine(robot)
    ctrl.run(0.5)
    _, s = sight.by_camera(m, d, robot, 0, 0, None, print, lambda b: run_cycle.shift(b, 0))
    s.look()
    assert s.look_at_cup()
    assert not s.seen.pod_in_cup()
    assert np.abs(s.b.miss("dishwasher")[:2]).max() < 0.004
    i, sh = m.body("dw_door_body").id, wd.shape()
    a = m.joint("pod_0_free").qposadr[0]  # a blue one
    p = d.xpos[i] + d.xmat[i].reshape(3, 3) @ [0.003, sh.inner - wd.CUP_DEPTH + wd.POD[2] + 0.0005, sh.cup_z]
    d.qpos[a:a + 7] = [*p, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    s.b.refresh()
    assert s.look_at_cup()
    assert s.seen.pod_in_cup()
