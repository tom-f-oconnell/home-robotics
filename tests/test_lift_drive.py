"""sim/lift_drive/compare.py against hand calculation."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "lift_drive"))
import compare as c  # noqa: E402


def test_stepper_gives_its_holding_torque():
    i = c.amps(c.STEPPER, 3.0 / c.R)  # both windings at 4.2 A is an amplitude of 4.2 x sqrt 2
    assert abs(i - 4.2 * np.sqrt(2)) < 1e-6


def test_soft_motor_never_presses_harder_than_told_when_slow():
    f = c.press(0.01, 3.0, 0.5, 2000.0, floor=5.0, dt=1e-4)
    assert f[-1] < 5.0 + 2 * c.FRICTION  # what friction can hold on top


def test_heavier_rotor_hits_harder():
    light, heavy = (c.press(0.2, 3.0, r, 5000.0, floor=5.0, dt=1e-4).max() for r in (0.5, 20.0))
    assert heavy > light + 5
