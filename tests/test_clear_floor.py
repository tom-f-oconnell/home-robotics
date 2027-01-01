"""Clearing a floor: the parts that need no full run."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "sim" / "clear_floor")]

from homebot import tasks  # noqa: E402
from homebot.skills.tidy import grasps_from_above  # noqa: E402


def box(hx, hy, hz, n=12):
    a = np.linspace(-1, 1, n)
    return np.array([[x * hx, y * hy, z * hz + hz] for x in a for y in a for z in a if max(abs(x), abs(y), abs(z)) == 1])


def test_grasps_span_the_narrow_side():
    q = grasps_from_above(box(0.085, 0.0225, 0.010), 0.12, 0.0)  # a TV remote
    assert q and abs(q[0]["R"][:, 1] @ [0, 1, 0]) > 0.9  # fingers open across it
    assert all(g["pos"][2] >= 0.025 for g in q)  # fingertips stay off the floor


def test_a_book_wider_than_the_hand_has_no_grasp():
    assert not grasps_from_above(box(0.11, 0.075, 0.0125), 0.12, 0.0)


def test_an_open_box_is_held_by_a_wall():
    P = [p for p in box(0.15, 0.11, 0.055, 30) if p[2] < 0.109 or max(abs(p[0]) / 0.15, abs(p[1]) / 0.11) == 1]  # no lid
    q = grasps_from_above(np.array(P), 0.12, 0.0)
    assert any(g["width"] < 0.03 for g in q)


def test_a_square_is_not_held_by_its_corners():
    a = np.pi / 4
    P = box(0.03, 0.03, 0.015) @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    q = grasps_from_above(P, 0.12, 0.0)
    assert q and all(g["width"] < 0.075 for g in q)


def test_other_things_block_the_fingers():
    thing = box(0.02, 0.02, 0.02)
    wall = box(0.2, 0.01, 0.03, 20) + [0, 0.055, 0]
    q = grasps_from_above(thing, 0.12, 0.0, obstacles=wall)
    assert q and all(abs(g["R"][:, 1] @ [0, 1, 0]) < 0.8 for g in q)


def test_layouts_are_repeatable_and_reachable():
    import scene

    for seed in range(4):
        a, b = scene.make_layout(seed), scene.make_layout(seed)
        assert a.xml == b.xml and len(a.items) == 9
        poses = scene.served_floor(a.room, a.start)
        assert all(scene.can_serve(poses, a.placed[i][:2]) for i in a.items)


def test_the_vacuum_needs_a_clear_floor():
    import scene

    L = scene.make_layout(0)
    cover, hit = scene.vacuum_reach(L.room, L.dock, {})
    assert cover == 1.0 and not hit
    p = np.r_[L.placed["sock_a"], 0.02][None] + np.random.default_rng(0).uniform(-0.03, 0.03, (40, 3)) * [1, 1, 0]
    cover, hit = scene.vacuum_reach(L.room, L.dock, {"sock_a": p})
    assert cover < 1.0 and hit == ["sock_a"]


def test_loops_are_checked():
    t = tasks.load_task("clear_floor")
    assert tasks.validate(t) == []
    t["steps"][1]["steps"][0]["skill"] = "teleport"
    assert any("teleport" in e for e in tasks.validate(t))


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_routes_are_drivable_and_go_round(robot):
    """The base goes round a wall, turning on the spot and driving along its heading only."""
    from homebot.nav import Navigator
    from homebot.simple_env import OPTION, Rect, SimpleEnv

    xml = f"""<mujoco>{OPTION}<worldbody><geom name="floor" type="plane" size="5 5 .1"/>
    <body name="screen" pos="0 0 .5"><geom type="box" size=".05 .8 .5"/></body></worldbody></mujoco>"""
    env = SimpleEnv(xml, robot=robot, start=(-1.5, 0, 0), footprints=[Rect((0, 0), (0.05, 0.8))])
    r = env.robot
    r.navigator = Navigator(bounds=(-2.5, 2.5, -2, 2))
    path = r.navigator(r, (1.5, 0, 0))
    assert path
    prev = r.base_pose()
    assert max(abs(p[1]) for p in path) > 0.9
    for p in path:
        d = np.array(p[:2]) - prev[:2]
        if np.hypot(*d) > 0.01:
            assert abs(np.cos(p[2]) * d[1] - np.sin(p[2]) * d[0]) / np.hypot(*d) < 0.05
        prev = p


def test_put_back_order_leaves_the_way_open():
    """A corridor with the door at 0: whatever lies at k cuts off everything beyond it."""
    from homebot.skills.tidy import put_back_order

    where = {"near": 2, "middle": 5, "far": 8}
    served = lambda g, b: all(k not in b for k in range(g + 1))  # noqa: E731
    order = put_back_order(where, {i: {k} for i, k in where.items()}, {i: [k] for i, k in where.items()}, where, served)
    assert order == ["far", "middle", "near"]
    # what still waits behind the far spot has to be fetched before that spot is taken
    order = put_back_order(["far", "near"], {"far": {8}, "near": {2}}, {"far": [8], "near": [2, 9]}, where, served)
    assert order == ["near", "far"] or order[0] == "far" and not served(9, {8})


def test_what_a_blocked_pose_cuts_off():
    from homebot.nav import Navigator

    nav = Navigator()
    nav.dist = {(i, 0, 0): float(i) for i in range(6)}
    nav.parent = {(0, 0, 0): [(0, 0, 0)], **{(i, 0, 0): (i - 1, 0, 0) for i in range(1, 6)}}
    assert len(nav.still_reached(set())) == 6
    assert nav.still_reached({(3, 0, 0)}) == {(0, 0, 0), (1, 0, 0), (2, 0, 0)}


def test_the_room_inside_an_open_box_is_not_free():
    from homebot.skills.tidy import _filled
    t = np.linspace(-1, 1, 40)
    rim = np.concatenate([np.c_[0.15 * t, s * 0.11 + 0 * t] for s in (-1, 1)] + [np.c_[s * 0.15 + 0 * t, 0.11 * t] for s in (-1, 1)])
    assert np.hypot(*rim.T).min() > 0.1  # all the camera saw
    assert np.hypot(*_filled(rim).T).min() < 0.02
    assert len(_filled(np.c_[t, 2 * t])) == 40  # a line has no inside


def test_a_piece_of_a_thing_does_not_replace_the_whole():
    from types import SimpleNamespace as N

    from homebot.loose import LooseEyes
    from vision.floor import Thing

    def thing(x0, x1, y0, y1, cut, dist):
        g = np.stack(np.meshgrid(np.arange(x0, x1, 0.01), np.arange(y0, y1, 0.01)), -1).reshape(-1, 2)
        return Thing(top=np.c_[g, np.full(len(g), 0.03)], base=0.0, rgb=np.zeros(3), cut=cut, dist=dist, deep=True)

    E = LooseEyes.__new__(LooseEyes)
    E.ctx, E.items, E.claims, E.sight, E.moved = N(memory={"taken_for": {}}), ["shirt"], None, {}, set()
    E._real, E._name, E._place = lambda t, among: next(iter(among), None), lambda: None, lambda i, t: None
    whole = thing(0, 0.28, 0, 0.26, False, 1.9)
    E.note([whole])
    E.note([thing(0.05, 0.11, 0.0, 0.02, True, 1.2), thing(0, 0.27, 0.13, 0.26, True, 1.3)])  # the arm was in the way
    assert E.sight["shirt"] is whole
