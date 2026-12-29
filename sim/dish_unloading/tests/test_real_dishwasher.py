"""The "real" dishwasher option. Needs no network: without one it is drawn with boxes."""

import os
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading import real_dishwasher, scene  # noqa: E402
from dish_unloading.env import DishUnloadingEnv  # noqa: E402


@pytest.fixture
def real(monkeypatch):
    monkeypatch.setattr(real_dishwasher, "_files", {})  # boxes, so nothing is downloaded
    scene.use_dishwasher("real")
    yield
    scene.use_dishwasher("simple")


def test_switching_back_restores_the_simple_scene():
    before = scene.build_mjcf(scene.sample_layout(0))
    scene.use_dishwasher("real")
    scene.use_dishwasher("simple")
    assert scene.build_mjcf(scene.sample_layout(0)) == before


@pytest.mark.parametrize("seed", [0, 3, 6])
def test_dishes_stay_where_the_layout_puts_them(real, seed):
    env = DishUnloadingEnv()
    env.reset(seed=seed)
    env.settle(500)
    m, d = env.model, env.data
    for it in env.layout.to_unload:
        assert env.is_settled(it.name), it.name
        b = m.body(it.name).id
        p = env.to_frame("lower_rack" if it.where == "dishwasher_lower" else "upper_rack", d.xpos[b])
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, it.quat)
        cos = np.sum(R0.reshape(3, 3) * d.xmat[b].reshape(3, 3), axis=0)
        if "plate" in it.type or it.type in ("bowl", "mug", "glass"):
            assert cos[2] > 0.95 and np.abs(p - it.pos).max() < 0.03, (it.name, p - it.pos)
        else:  # cutlery slumps against the basket walls
            assert abs(d.xmat[b].reshape(3, 3)[2, 0]) > 0.7 or it.type == "chef_knife", it.name
