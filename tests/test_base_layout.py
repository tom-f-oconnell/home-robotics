"""The battery, weights and electronics fit in the base (robot/cad/base_layout.py), and the robot stands."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("build123d")
pytest.importorskip("cad_build")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.cad import balance  # noqa: E402
from robot.cad import base_layout as layout  # noqa: E402


def test_fits():
    layout.check()


def test_cover_clears_everything():
    from robot.cad import robot_base
    assert robot_base.check_cover() == []


def test_hangers_are_strong_enough():
    assert layout.hanger_stress(2 * layout.PLATES * balance.PLATE_KG) < 250 / 2


def test_slope_of_a_block():
    """A weight 0.2 m behind the front wheels and 0.4 m up tips forwards at atan(0.2 / 0.4)."""
    import numpy as np
    _, tip = balance.margins(np.array([-0.2, 0, 0.4]), 0, "stock")
    assert tip == pytest.approx(np.degrees(np.arctan(0.5)), abs=0.1)


def test_weights_help_and_the_layout_is_the_best_found():
    none, one = balance.worst(balance.chosen(0))[0], balance.worst(balance.chosen(1))[0]
    assert one > none + 2
    assert one > balance.search(layout.PLATES)[0][0][0] - 0.3
