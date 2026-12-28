import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dishwasher_loading.env import DishLoadingEnv, loading_layout  # noqa: E402


def test_layout_moves_load_to_counter():
    lay = loading_layout(0)
    assert lay.items and all(i.where == "counter" for i in lay.items)
    assert set(lay.rack_targets) == {i.name for i in lay.items}


def test_reset_is_stable_and_nothing_loaded():
    env = DishLoadingEnv()
    env.reset(seed=1)
    m, d = env.model, env.data
    for it in env.layout.items:
        z = d.xipos[m.body(it.name).id][2]
        assert z > 0.85, f"{it.name} fell off the counter at reset"
    s = env.summary()
    assert s["loaded"] == 0


@pytest.mark.slow
def test_oracle_loads_most_items():
    from dishwasher_loading.oracle import LoadingOracle

    env = DishLoadingEnv()
    env.reset(seed=0)
    s = LoadingOracle(env).run()
    assert s["success_rate"] >= 0.7, s
