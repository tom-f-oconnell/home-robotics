"""The chosen post under the left arm (robot/cad/arm_post.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot.cad import arm_post as p  # noqa: E402


def test_tube_formulas():
    assert p.tube(40, 3)[0] == pytest.approx(10.2, abs=0.1)
    assert p.tube(40, 3)[1] == pytest.approx(15.2, abs=0.1)  # a grid solution of the same tube gave 15.8


def test_chosen_post_is_strong_and_stiff():
    n = p.numbers("square tube, 1-3/4 x 1/8 in", *p.load())
    assert n["crash stress"] * 5 < n["yield"]
    assert n["sway Hz"] > 10
