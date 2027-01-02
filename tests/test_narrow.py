"""Folding the arms to fit through a doorway (homebot/narrow.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path += [str(REPO), str(REPO / "sim/rooms"), str(REPO / "robot/aharobot")]
pytest.importorskip("mujoco")

import grasping as g  # noqa: E402
import room as rooms  # noqa: E402
from homebot import narrow  # noqa: E402
from homebot.nav import Navigator  # noqa: E402
from homebot.simple_env import SimpleEnv  # noqa: E402


def at_door(width, robot="tall_onepost"):
    room = rooms.make_room(0)
    room.door, room.furniture = (room.door[0], width), []
    L, W = room.length / 2, room.width / 2
    env = SimpleEnv(room.mjcf(), robot=robot, start=(-L - 0.75, room.door[0], 0.0), keep_out=room.keep_out)
    env.robot.navigator = Navigator(bounds=(-L - 0.95, L, -W, W), origin=(0.0, room.door[0]), door=(-L, room.door[0], 0.0))
    return env.robot, (-L + 0.9, room.door[0], 0.0)


def test_folds_its_arms_to_get_through_a_narrow_doorway():
    r, inside = at_door(0.76)
    arms = [r.d.qpos[r.ctrl.qadr[s]].copy() for s in "rl"]
    r.navigator.survey(r)
    assert np.isfinite(r.navigator.lower_bound(*inside))  # a chore that looks for places in the room finds them from out here
    least = []
    r._user_step = lambda m, d: least.append(min(g.self_gap(m, d, s) for s in "rl"))
    assert r.drive_to(*inside) and r.last_drive["arms_folded"]
    assert not r.ctrl.self_check.touched and not r.other_contact and min(least) > 0.005
    for s, q in zip("rl", arms):  # and out again
        assert np.abs(r.d.qpos[r.ctrl.qadr[s]] - q).max() < 0.05


def test_leaves_its_arms_alone_where_there_is_room():
    r, inside = at_door(1.4)
    assert r.drive_to(*inside) and "arms_folded" not in r.last_drive


def test_no_way_through_a_doorway_narrower_than_the_base():
    r, inside = at_door(0.55)
    assert not r.drive_to(*inside)


def test_arms_that_bend_upright_are_only_lowered():
    """An elbow of these arms is 2.0 m up with the lift where it usually is, which is too near the top of a doorway."""
    r, inside = at_door(1.0, "pitch_onepost")
    now = {h: r.d.qpos[r.ctrl.qadr[s]].copy() for h, s in narrow.SIDE.items()}
    for h, q in (narrow.shapes(r) or {}).items():
        assert q[0] < now[h][0] and np.allclose(q[1:], now[h][1:], atol=0.02)
    assert r.drive_to(*inside) and not r.other_contact


def test_what_is_near_is_never_left_out():
    """An arm within the clearance of a wall is always found: MuJoCo skips whole bodies first, by a margin of their own (grasping.see_from)."""
    import mujoco

    xml = """<mujoco><option integrator="implicitfast"/><worldbody><geom type="plane" size="9 9 .1"/><body name="wall" pos="2 0 1.2"><geom type="box" size=".05 2 1.2"/></body></worldbody></mujoco>"""
    r = SimpleEnv(xml, robot="tall_onepost", start=(0.0, 0.0, 0.0)).robot
    m, (_, dc) = r.m, r._checker()
    wall = next(i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name == "wall")
    arms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in r._robot_ids and m.geom_contype[i] and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
    rng, n = np.random.default_rng(0), 0
    for _ in range(600):
        near = r.near_things((float(rng.uniform(1.0, 1.6)), 0.0, float(rng.uniform(-3.1, 3.1))))
        real = {i for i in arms if 0 < mujoco.mj_geomDistance(m, dc, i, wall, 0.1, None) < 0.019}
        assert real <= {i for k in near for i in k}
        n += len(real)
    assert n > 20


def test_near_parts_of_the_robot_itself_are_never_left_out():
    import mujoco

    r, _ = at_door(1.4)
    d, rng, n = mujoco.MjData(r.m), np.random.default_rng(1), 0
    lo, hi = r.m.jnt_range[r.ctrl.jids["r"]].T
    for _ in range(600):
        d.qpos[:] = r.d.qpos
        d.qpos[r.ctrl.qadr["r"]] = rng.uniform(lo, hi)
        gap = g.self_gap(r.m, d, "r")
        pm = g._SELF["pm"]
        pm.body_margin[:] = 1.0  # nothing is skipped
        assert abs(gap - g.self_gap(r.m, d, "r")) < 1e-6
        g.see_from(pm, pm.geom_margin.copy())
        n += 0 <= gap < g.SELF_ROOM
    assert n > 20
