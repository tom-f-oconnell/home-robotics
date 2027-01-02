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
