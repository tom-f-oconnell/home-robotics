"""The pivoting axle's brackets (robot/cad/rear_axle) fit, and match the simulated base."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("build123d")
pytest.importorskip("cad_build")
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "base_rolling")]
import wheeled as w  # noqa: E402

from robot.cad.rear_axle import build as b  # noqa: E402


def test_fits_and_stops():
    b.check()


def test_matches_the_simulation():
    axle = w.BASES["axle"]
    assert axle.x * 1000 == pytest.approx(b.AXIS_X, abs=1)
    assert axle.y * 1000 == pytest.approx(b.CASTER_Y)
    assert (axle.caster_r * 1000, axle.trail * 1000) == (b.CASTER_R, b.CASTER_TRAIL)


def test_strength_margins():
    assert all(limit / value > 1.8 for _, value, limit, _, _ in b.strength().rows)
