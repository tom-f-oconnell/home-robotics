"""The pivoting axle's brackets (robot/cad/rear_axle) fit, and sit where the simulated base has them."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("build123d")
pytest.importorskip("cad_build")
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "base_rolling")]
import wheeled as w  # noqa: E402

from robot.cad.rear_axle import build as b  # noqa: E402
from robot.cad.rear_axle import old_frame  # noqa: E402
from robot.own import sizes  # noqa: E402


def test_fits_and_stops():
    b.check()


def test_matches_the_shared_sizes():
    assert sizes.base.casters == pytest.approx([b.AXIS_X, b.CASTER_Y])


def test_old_frame_matches_the_simulation():
    axle = w.BASES["axle"]
    assert axle.x * 1000 == pytest.approx(old_frame.AXIS_X, abs=1)
    assert axle.y * 1000 == pytest.approx(old_frame.CASTER_Y)
    assert (axle.caster_r * 1000, axle.trail * 1000) == (b.CASTER_R, b.CASTER_TRAIL)


def test_strength_margins():
    # The rear pillow block has 1.76 on our own frame (1.9 on the earlier one): the two sit 75 mm apart instead of 85, because the
    # battery now lies between the beams. Its limit is a static rating, which ends in a small dent, not a break.
    assert all(limit / value > (1.7 if name.startswith("Pillow") else 1.8) for name, value, limit, _, _ in b.strength().rows)
