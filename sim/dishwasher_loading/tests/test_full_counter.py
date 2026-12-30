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


@pytest.mark.parametrize("seed", range(8))
def test_dishes_stand_apart_on_the_counter(seed):
    lay, _ = counter(seed)
    radius = {t: s.dims[0] if s.kind == "plate" else s.dims[1] for t, s in fl.al.ITEM_TYPES.items()}
    round_ones = [i for i in lay.items if KIND[i.type] != "cutlery"]
    for k, a in enumerate(round_ones):
        foot = fl.al.ITEM_TYPES[a.type].dims[0]  # a bowl's rim may stick out over the counter's end
        assert -1.0 < a.pos[0] - foot and a.pos[0] + foot < 1.7
        for b in round_ones[k + 1:]:
            if KIND[a.type] == "plate" and a.type == b.type:
                continue  # in one pile
            assert np.linalg.norm((a.pos - b.pos)[:2]) > radius[a.type] + radius[b.type] + 0.01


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
