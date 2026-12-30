"""Mopping: the room, the route planner and the mop. The whole task takes many minutes; run
sim/mopping/film.py for that."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "rooms"), str(REPO / "robot" / "aharobot")]

pytest.importorskip("scipy")
from room import make_room  # noqa: E402

from homebot import coverage  # noqa: E402

START = lambda room: (-room.length / 2 - 0.95, room.door[0], 0.0)  # noqa: E731


@pytest.fixture(scope="module")
def planned():
    room = make_room(1)
    planner = coverage.FloorPlanner(room)
    return room, planner, planner.plan(START(room), START(room), max_spots=8)


def test_plan_covers_some_floor_and_misses_furniture(planned):
    room, planner, plan = planned
    assert plan.spots and plan.done.sum() > 500
    assert not any(planner._base_blocked(s.base, 0.0) for s in plan.spots)


def test_wheels_never_cross_mopped_floor(planned):
    """Drive the plan with the wheels' real size and mark the floor as it gets wet."""
    room, planner, plan = planned
    wet = np.zeros(len(planner.cells), bool)
    for route, spot in [(s.route, s) for s in plan.spots] + [(plan.exit_route, None)]:
        for a, b in zip(route, route[1:]):
            turn = (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi
            for f in np.linspace(0, 1, 30):
                at = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * turn)
                for p, r in zip(coverage.wheel_points(at), coverage.WHEEL_R):
                    assert not wet[np.hypot(*(planner.cells - p).T) < r].any()
        for q in spot.strokes if spot else ():
            wet[planner.stroke_cells(spot.base, q)] = True


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_mop_stands_in_its_holder(robot, monkeypatch):
    monkeypatch.setenv("HOMEBOT_ROBOT", robot)
    from sim.mopping.scene import build

    env, _, item = build(0, robot)
    env.robot.wait(3.0)
    p, R = env.body_pose("wetjet")
    assert np.linalg.norm(p[:2] - np.array(item["location"]["pos"])[:2]) < 0.02
    assert 5 < np.degrees(np.arccos(R[2, 2])) < 14
