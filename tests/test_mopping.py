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


def test_chair_can_be_moved_and_the_room_knows():
    room = make_room(0)
    c = next(f for f in room.furniture if f.name == "chair_1")
    x, y, yaw = *c.xy, c.yaw
    at = (x - 0.3, y, 0.0)
    assert room.keep_out(*at)
    room.move("chair_1", (-3.5, -1.4), 0.0)
    assert not room.keep_out(*at, margin=0.0, outline=((-0.05, 0.05), (-0.05, 0.05)))
    assert len(room.without("chair_1").furniture) == len(room.furniture) - 1


def test_a_hand_that_misses_the_chair_tries_again(monkeypatch):
    monkeypatch.setenv("HOMEBOT_ROBOT", "tall_onepost")
    pytest.importorskip("ompl")
    from homebot import skills
    from homebot.core import Check, run_skill
    from homebot.scenes import SCENES
    from homebot.skills.candidates import move_furniture as mf

    skills.load_candidates()
    ctx, env, _ = SCENES["mop_room_chairs"].setup(1, None)
    before, tries, real = ctx.world.pose("chair_1")[0].copy(), [], mf.holding_checks
    misses = [2]  # how many times it is told that a hand missed

    def check(ctx, item, hands):
        tries.append(1)
        return [Check("left_holds_chair_1", False)] if len(tries) <= misses[0] else real(ctx, item, hands)

    monkeypatch.setattr(mf, "holding_checks", check)
    res = run_skill(ctx, "move_furniture", {"item": "chair_1", "spot": "hall"})
    assert not res.ok and len(tries) == 2 and not ctx.memory.get("held")
    assert np.hypot(*(ctx.world.pose("chair_1")[0] - before)[:2]) < 0.03  # let go, not dragged along
    tries.clear()
    misses[0] = 1
    res = run_skill(ctx, "move_furniture", {"item": "chair_1", "spot": "hall"})
    assert res.ok, res.failure
    assert not env.robot.self_contact


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_robot_takes_the_chair_out(robot, monkeypatch):
    monkeypatch.setenv("HOMEBOT_ROBOT", robot)
    pytest.importorskip("ompl")
    from homebot import skills
    from homebot.core import run_skill
    from homebot.scenes import SCENES

    skills.load_candidates()
    ctx, env, _ = SCENES["mop_room_chairs"].setup(1, None)
    res = run_skill(ctx, "move_furniture", {"item": "chair_1", "spot": "hall"})
    assert res.ok, res.failure
    assert not env.robot.self_contact


def test_goes_round_floor_that_got_wet():
    """The pad does not land exactly where the plan says, so the way is checked again before
    each drive."""
    room = make_room(None)
    p = coverage.FloorPlanner(room, strokes=False)
    a, b = (-room.length / 2 - 0.9, room.door[0], 0.0), (0.0, room.door[0], 0.0)
    way = p.route(a, b)
    wet = np.zeros(len(p.cells), bool)
    assert not p.crosses(way, wet)
    wheel = coverage.wheel_points(b)[1]  # a spill on the track of the right front wheel
    wet[np.hypot(*(p.cells - (wheel - [0.9, 0.0])).T) < 0.06] = True
    assert p.crosses(way, wet)
    other = p.route(a, b, wet)
    assert other and not p.crosses(other, wet)
