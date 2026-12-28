"""Fast checks (about a minute on CPU). The full scripted unload is in
scripts/run_oracle.py and is marked slow here.

    MUJOCO_GL=egl pytest sim/dish_unloading/tests -q            # fast
    MUJOCO_GL=egl pytest sim/dish_unloading/tests -q --runslow  # plus one full unload
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading import scene  # noqa: E402
from dish_unloading.env import DishUnloadingEnv  # noqa: E402
from dish_unloading.items import CUPBOARD_TYPES, CUTLERY  # noqa: E402
from dish_unloading.perception import (  # noqa: E402
    infer_storage_map_privileged,
    infer_storage_map_vision,
)


@pytest.fixture(scope="module")
def env():
    return DishUnloadingEnv()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scene_settles_with_items_where_they_started(env, seed):
    env.reset(seed=seed)
    env.settle(300)
    assert np.abs(env.data.qvel).max() < 0.5
    for it in env.layout.exemplars:
        assert env.zone_of_point(env.item_center(it.name)) == it.where, it.name
    for it in env.layout.to_unload:
        assert env.zone_of_point(env.item_center(it.name)) is None, it.name


def test_layout_is_shuffled_between_episodes():
    maps = {tuple(sorted(scene.sample_layout(s).type_to_zone.items())) for s in range(10)}
    assert len(maps) > 5


def test_nothing_counts_as_put_away_at_start(env):
    env.reset(seed=3)
    s = env.summary()
    assert s["put_away"] == 0 and s["n_items"] > 5


@pytest.mark.parametrize("seed", [0, 4, 7])
def test_storage_map_inference(env, seed):
    env.reset(seed=seed)
    for infer in (infer_storage_map_privileged, infer_storage_map_vision):
        acc = infer(env).accuracy(env.layout)
        assert acc["zones_correct"] == len(CUPBOARD_TYPES) + len(CUTLERY), (infer.__name__, acc)
        assert acc["conventions_correct"] == acc["conventions_total"], (infer.__name__, acc)


def test_moving_an_item_into_its_zone_counts(env):
    """Teleport one plate onto its shelf and check the success logic."""
    env.reset(seed=5)
    plate = next(i for i in env.layout.to_unload if i.type == "dinner_plate")
    z = env.zones[env.layout.type_to_zone["dinner_plate"]]
    m, d = env.model, env.data
    adr = m.joint(f"{plate.name}_free").qposadr[0]
    d.qpos[adr:adr + 3] = [(z.lo[0] + z.hi[0]) / 2, (z.lo[1] + z.hi[1]) / 2, z.hi[2] - 0.03]
    d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    d.qvel[m.joint(f"{plate.name}_free").dofadr[0]:][:6] = 0
    env.settle(600)
    res = {r.name: r for r in env.evaluate()}[plate.name]
    assert res.correct_zone and res.settled and res.oriented and res.success


@pytest.mark.slow
def test_scripted_unload(env):
    from dish_unloading.oracle import Oracle

    env.reset(seed=1)
    s = Oracle(env).run()
    assert s["success_rate"] >= 0.9, s
