"""Shelves that already hold dishes (sim/design_study/first_shelf.py)."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "sim" / "design_study"))
import first_shelf as fs  # noqa: E402


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
@pytest.mark.parametrize("t", ["dinner_plate", "bowl", "mug", "glass"])
def test_shelved_dishes_stay_put_and_leave_room(robot, t, monkeypatch):
    monkeypatch.setattr(fs.al, "VARIANT", fs.ROBOTS[robot][0])
    monkeypatch.setattr(fs.al, "LIFT_EXTRA", fs.ROBOTS[robot][1])
    zone = fs.scene.make_zones()["shelf_0_0"]
    for seed in range(2):
        others = fs.shelved(t, zone, np.random.default_rng(seed))
        env, it = fs.al.build(0, t, others=others)
        m, d = env.model, env.data
        for _ in range(500):
            mujoco.mj_step(m, d)
        bodies = fs.shelved_bodies(m)
        assert len(bodies) == len(others) >= 1
        for b in bodies:
            assert d.xmat[b][8] > 0.98 and np.all(d.xpos[b] > zone.lo - 0.005) and np.all(d.xpos[b] < zone.hi)
        if t in ("mug", "glass"):
            spots = fs.free_spots(m, d, zone, t)
            assert spots
            r = fs.scene.ITEM_TYPES[t].dims[1]
            assert all(np.hypot(x - d.xpos[b][0], y - d.xpos[b][1]) > 2 * r for x, y in spots for b in bodies)
