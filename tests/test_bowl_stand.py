"""The printed bowl stand (robot/cad/handheld/bowl_stand.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("build123d")
from robot.cad.handheld import bowl_stand as b  # noqa: E402


OTHER = {"pitch": 32.0, "tine": 3.0, "middle": 0.0, "rows": ((-45.0, 59.0, 10.0), (65.0, 59.0, 10.0))}


@pytest.mark.parametrize("rack", [{}, {"bowls": 2}, {"bowls": 1}, {"bowls": 1, **OTHER}])
def test_parts_fit_together_and_on_the_tines(rack):
    assert b.check(b.Rack(**rack)) == []


def test_pieces_fit_a_25_cm_bed():
    for n in (1, 2, 3):
        for name, p in b.pieces(b.Rack(bowls=n)).items():
            size = p.bounding_box().size
            assert size.Y <= 245 and size.Z <= 200, name


def test_bowls_are_where_the_simulation_puts_them():
    assert b.Rack().bowls == [-100.0, 30.0, 160.0]
    import ast
    text = (ROOT / "sim" / "bowl_placement" / "robot_bowls.py").read_text()
    stands = next(ast.literal_eval(n.value) for n in ast.parse(text).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "STANDS")
    assert sorted(round(1000 * s[2]) for s in stands) == b.Rack().bowls


def test_bowl_rests_where_the_simulated_rods_hold_it():
    from build123d import Vector
    r = b.Rack(bowls=1, middle=0.0)
    parts = b.stand(r)
    for s in (-1, 1):       # a point 1 mm inside the simulated V's rod, half way up
        y, z = b.at(6.0, 68.0)
        assert parts["v 1"].solids()[0].is_inside(Vector(s * 57.5, y, z))
    for n, inside in ((-20, True), (-45, False)):       # the cradle's top is at u = 9.5
        for u, ok in ((8.5, True), (10.5, False)):
            if n == -20:
                y, z = b.at(n, u)
                assert parts["left side"].solids()[0].is_inside(Vector(-r.x, y, z)) == (inside and ok)
    assert np.isclose(b.at(0, 0)[1], b.REST)
