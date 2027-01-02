"""Our own base, lifts and head (robot/cad/mast): the parts fit, hold, stand, and agree with the shared sizes."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO)]
from robot.cad.mast import sizes as S  # noqa: E402
from robot.cad.mast import stiffness, strength, tipping  # noqa: E402
from robot.own import sizes as own  # noqa: E402


def test_shared_sizes_agree():
    b, h = own.base, own.head
    assert (b.carriage_face_y, b.carriage_z0, b.lift_travel) == pytest.approx((S.CARRIAGE_FACE, S.CARRIAGE_Z0, S.TRAVEL))
    assert b.wheel == pytest.approx([S.WHEEL_D, S.WHEEL_W, S.WHEEL_Y])
    assert b.casters == pytest.approx([S.AXIS_X, S.CASTER_Y])
    assert (h.tilt_x, h.camera_z) == pytest.approx((S.TILT_X, S.TILT_Z))
    assert np.ravel(b.cover) == pytest.approx(np.ravel(S.OUTLINE))
    M, c = tipping.total(tipping.parts().values())
    assert M == pytest.approx(own.mass.base + own.mass.head, abs=0.2)
    assert c * 1000 == pytest.approx(own.mass.base_centre, abs=12)


def test_stands():
    assert min(falls for _, falls in tipping.table().values()) >= 13


def test_strong_enough():
    # The motor's own bearing has only 1.1: the front bearing beside the pulley is there for that reason.
    assert all(lim / v > (1.1 if what.startswith("Motor's bearing") else 1.5) for what, _, v, lim, _, _ in strength.rows())


def test_nothing_touches():
    pytest.importorskip("build123d")
    pytest.importorskip("cad_build")
    from robot.cad.mast import build, cover
    build.check()
    assert min(gap for gap, *_ in cover.room()) > 0


def test_left_arm_stays_up_with_any_one_part_gone_bad():
    """Motor 30% weak, or relay stuck, or brake worn out, with 1.5 kg in the hand and little friction."""
    from sim.safety import lift_own as q

    for fault in ({}, {"weak": 0.7}, {"stuck": True}, {"brake": 0.0}):
        *_, end = q.fall((q.LEFT + q.HAND, 3.0, 0.3, 1.49, {**q.BRAKED, **fault}))
        assert end < 0.3, fault
    assert q.LEFT == pytest.approx(own.on_carriage("l") + own.mass.carriage, abs=0.02) and q.RIGHT == pytest.approx(own.on_carriage("r") + own.mass.carriage, abs=0.02)
