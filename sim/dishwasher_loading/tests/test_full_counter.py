"""The full counter that scripts/full_load.py starts from."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import full_load as fl  # noqa: E402

KIND = {t: s.kind for t, s in fl.al.ITEM_TYPES.items()}


@pytest.fixture(autouse=True)
def real_dishwasher():
    fl.scene.use_dishwasher("real")
    yield
    fl.scene.use_dishwasher("simple")


def counter(seed):
    lay = fl.al.loading_layout(seed)
    todo = fl.order(lay.items, lay.rack_targets)
    fl.on_the_counter(lay, todo, seed)
    return lay, todo


@pytest.mark.parametrize("seed", range(40))
def test_dishes_stand_apart_on_the_counter(seed):
    lay, _ = counter(seed)
    radius = {t: s.dims[0] if s.kind == "plate" else s.dims[1] for t, s in fl.al.ITEM_TYPES.items()} | {"bowl": 0.087}  # the widest scanned one
    round_ones = [i for i in lay.items if KIND[i.type] != "cutlery"]
    for k, a in enumerate(round_ones):
        foot = fl.al.ITEM_TYPES[a.type].dims[0]  # a bowl's rim may stick out over the counter's end
        assert -1.0 < a.pos[0] - foot and a.pos[0] + foot < 1.7
        for b in round_ones[k + 1:]:
            if KIND[a.type] == "plate" and a.type == b.type:
                continue  # in one pile
            assert np.linalg.norm((a.pos - b.pos)[:2]) > radius[a.type] + radius[b.type] + (0.001 if a.type == b.type == "bowl" else 0.005)


@pytest.mark.parametrize("seed", range(8))
def test_what_stands_in_front_goes_first(seed):
    lay, todo = counter(seed)
    before = sorted(tuple(np.round(t.pos, 4)) for t in lay.rack_targets.values())
    todo = fl.front_first(todo, lay.rack_targets)
    cups = [i for i in todo if KIND[i.type] == "hollow"]
    for k, a in enumerate(cups):
        assert not any(abs(b.pos[0] - a.pos[0]) < 0.12 and b.pos[1] < a.pos[1] - 0.05 for b in cups[k + 1:])
    assert sorted(tuple(np.round(t.pos, 4)) for t in lay.rack_targets.values()) == before
    piles = [i for i in todo if KIND[i.type] == "plate"]
    for t in ("dinner_plate", "side_plate"):
        z = [i.pos[2] for i in piles if i.type == t]
        assert z == sorted(z, reverse=True)  # from the top


def test_a_dish_taken_for_another_kind_gets_a_place_of_its_own():
    lay, todo = counter(4)
    places = {tuple(np.round(t.pos, 4)) for t in lay.rack_targets.values()}
    knife = next(i for i in todo if i.type == "table_knife")
    knife.type = "fork"
    fl.assign(todo, lay.rack_targets)
    assert {tuple(np.round(t.pos, 4)) for t in lay.rack_targets.values()} == places
    assert set(lay.rack_targets) == {i.name for i in todo}


def test_a_cup_is_only_set_down_where_it_will_stand():
    lay = fl.al.loading_layout(6)
    env = fl.al.make_env(lay, False, fl.al.WRIST_CONTROLLER, sleep=True)
    glass = next(i.name for i in lay.items if i.type == "glass")
    h = fl.al.ITEM_TYPES["glass"].dims[2]
    o, R = env.frame_pose("upper_rack")
    for i in lay.items:  # out of the way
        if i.name != glass:
            fl.put(env.model, env.data, i.name, [4.0 + 0.3 * lay.items.index(i), -4.0, 0.02], [1, 0, 0, 0])
    at = o + R @ lay.rack_targets[glass].pos
    at[2] = o[2] + fl.al.rack_floor_top() + h + 0.004
    turn = lambda deg: fl.g.rot_about(np.array([1.0, 0, 0]), np.pi + np.radians(deg))  # noqa: E731
    assert fl.al.stands(env, glass, at, turn(0))
    assert not fl.al.stands(env, glass, at + [0, 0, 0.03], turn(40))


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_a_dish_the_map_has_wrong_doesnt_rule_out_every_place(robot, monkeypatch):
    """A plate that the robot has 10 cm up in the air falls when it tries things out; that says nothing about the glass."""
    monkeypatch.setattr(fl.al, "VARIANT", robot)
    lay = fl.al.loading_layout(6)
    env = fl.al.make_env(lay, False, fl.al.WRIST_CONTROLLER, sleep=True)
    m, d = env.model, env.data
    glass = next(i.name for i in lay.items if i.type == "glass")
    plate = next(i.name for i in lay.items if i.type == "dinner_plate")
    for i in lay.items:
        if i.name != glass:
            fl.put(m, d, i.name, [4.0 + 0.4 * lay.items.index(i), -4.0, 0.1 if i.name == plate else 0.02], [1, 0, 0, 0])
    fl.al.keep_awake(m, d, [plate])
    o, R = env.frame_pose("upper_rack")
    at = o + R @ lay.rack_targets[glass].pos
    at[2] = o[2] + fl.al.rack_floor_top() + fl.al.ITEM_TYPES["glass"].dims[2] + 0.004
    down = fl.g.rot_about(np.array([1.0, 0, 0]), np.pi)
    loose = fl.al.restless(env, glass)
    assert m.body(plate).id in loose
    assert not fl.al.stands(env, glass, at, down)
    assert fl.al.stands(env, glass, at, down, ignore=loose)


@pytest.mark.parametrize("kind", ["simple", "real"])
def test_cutlery_in_a_slotted_basket_goes_to_an_empty_well_of_its_kind(kind, monkeypatch):
    from types import SimpleNamespace as NS

    scene, al = fl.scene, fl.al
    scene.use_dishwasher(kind)
    for k, v in dict(BASKET_SORTED=True, BASKET_WELLS=True, BASKET_INSERT=0.03).items():
        monkeypatch.setattr(scene, k, v)
    cells = scene.basket_cells()
    mine = [k for k in range(len(cells)) if scene.basket_kind(k) == "teaspoon"]
    assert len(mine) == 4
    names = ["teaspoon_1", "teaspoon_2", "fork_1"]
    wells = [None, mine[1], next(k for k in range(len(cells)) if scene.basket_kind(k) == "fork")]
    upright = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.0]])  # x, the handle's way, straight up
    at = lambda n, k: np.array([np.mean(cells[k][:2]), np.mean(cells[k][2:]), 0.03 + al.ITEM_TYPES[n[:-2]].dims[0] / 2])  # noqa: E731
    pos = [np.array([2.0, 0, 1])] + [at(n, k) for n, k in zip(names[1:], wells[1:])]
    env = NS(model=NS(body=lambda n: NS(id=names.index(n))), data=NS(xpos=np.array(pos), xmat=np.array([upright.ravel()] * 3)),
             frame_pose=lambda f: (np.zeros(3), np.eye(3)), _item_names=names, _item_type={n: n[:-2] for n in names},
             layout=NS(rack_targets={"teaspoon_1": NS(type="teaspoon", pos=at("teaspoon_1", mine[0]))}))
    assert [al.basket_cell(env, n) for n in names] == wells
    spots = al.free_spots(env, "teaspoon_1")
    assert len(spots) == 3
    assert all(np.hypot(*(s - pos[1])[:2]) > 0.02 for s in spots)


def test_slippery_fingers_pull_a_plate_by_its_far_edge(monkeypatch):
    """At friction 0.35 the fingertips skid over a plate (0.4 on what it lies on), however hard they press."""
    monkeypatch.setattr(fl.al.variants, "GRIP_MU", 0.35)
    monkeypatch.setattr(fl.al, "VARIANT", "tall_onepost")
    monkeypatch.setattr(fl.al, "GRIPPER", "flat_pads")
    monkeypatch.setattr(fl.al, "EYES", None)
    lay = fl.al.loading_layout(22)
    lay.items = [i for i in lay.items if i.type == "side_plate"][:2]
    lay.rack_targets = {i.name: lay.rack_targets[i.name] for i in lay.items}
    fl.on_the_counter(lay, lay.items, 22)
    env = fl.al.make_env(lay, False, fl.al.WRIST_CONTROLLER, sleep=False, glaze=True)
    ctrl = fl.al.Controller(env.model, env.data)
    ctrl.run(0.5)
    top, below = lay.items[0].name, lay.items[1].name
    was = env.data.body(below).xpos.copy()
    tr = fl.al.Trial(top, "side_plate")
    assert fl.al.slide_plate_out(ctrl, env, top, "side_plate", tr), tr.notes
    assert "pulled by its far edge" in tr.notes
    assert abs(env.data.body(below).xpos - was).max() < 0.02


@pytest.mark.parametrize("seed", range(22, 31))
def test_plates_go_in_from_left_to_right(seed):
    """Each settles leaning left: a dinner plate that goes in first closes the slot of the side plate to its left."""
    lay = fl.al.loading_layout(seed)
    x = [lay.rack_targets[i.name].pos[0] for i in fl.order(lay.items, lay.rack_targets) if KIND[i.type] == "plate"]
    assert x == sorted(x)
