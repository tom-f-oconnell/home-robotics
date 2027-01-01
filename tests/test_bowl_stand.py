"""The printed bowl stand (robot/cad/handheld/bowl_stand.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("build123d")
from robot.cad.handheld import bowl_stand as b  # noqa: E402


@pytest.mark.parametrize("rack", [{}, {"pitch": 32.0, "rows": 110.0, "front": -45.0, "lean": 10.0, "tine": 3.0}])
def test_parts_fit_together_and_on_the_tines(rack):
    assert b.check(b.Rack(**rack)) == []


def test_bowl_rests_where_the_simulated_rods_hold_it():
    from build123d import Vector
    parts = b.stand(b.Rack())
    for s in (-1, 1):       # a point 1 mm inside the simulated V's rod, half way up
        y, z = b.at(6.0, 68.0)
        assert parts["v"].solids()[0].is_inside(Vector(s * 57.5, y, z))
    for n, inside in ((-20, True), (-45, False)):       # the cradle's top is at u = 9.5
        for u, ok in ((8.5, True), (10.5, False)):
            if n == -20:
                y, z = b.at(n, u)
                assert parts["left side"].solids()[0].is_inside(Vector(-b.Rack().x, y, z)) == (inside and ok)
    assert np.isclose(b.at(0, 0)[1], b.REST)
