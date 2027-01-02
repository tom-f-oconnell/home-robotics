"""The sizes that our own robot's parts share fit together, and say the same as the parts' own drawings."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "robot" / "own")]
import sizes  # noqa: E402


def test_they_fit_together():
    assert sizes.problems() == []


def test_base_says_the_same():
    from robot.cad.mast import sizes as mast
    b = sizes.base
    assert (b.carriage_face_y, b.carriage_z0, b.lift_travel) == pytest.approx((mast.CARRIAGE_FACE, mast.CARRIAGE_Z0, mast.TRAVEL))
    assert (b.mast[0], b.mast[2], b.rear_x, b.deck_z) == pytest.approx((mast.TUBE, mast.TUBE_Z1, mast.RAIL_X0, mast.RAIL_Z1))
    assert b.wheel == pytest.approx([mast.WHEEL_D, mast.WHEEL_W, mast.WHEEL_Y])
    assert b.carriage_bolts["x"] == [-mast.ARM_X, mast.ARM_X]
    h = sizes.head
    assert (h.pan_x, h.tilt_x, h.camera_z, h.camera_x - h.tilt_x) == (mast.PAN_X, mast.TILT_X, mast.TILT_Z, mast.CAMERA_BACK + mast.CAMERA[0])
    assert h.tilt_range == list(mast.TILT_RANGE) and mast.PAN_RANGE[0] <= h.pan_range[0] < h.pan_range[1] <= mast.PAN_RANGE[1]
