"""The fastest base and arm that keep a trapped cat under 20 N over 0.1 s and 40 N at any moment, by the time a touch takes to reach the motor.

    python sim/safety/delays.py       # about 2 minutes; homebot/limits.py holds the result

The cat is the spring of worst.py, 2 and 5 N/mm, against a wall or on the floor.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import worst  # noqa: E402

LATE = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)  # s
WORKS = "everything works"


def gentle(trace):
    f = trace[:, 2]
    return np.convolve(f, np.ones(100) / 100, "valid").max() <= 20 and f.max() <= 40


def fastest(job):
    what, late, brake = job
    best = 0.0
    for v in np.arange(0.04 if what == "base" else 0.02, 0.34, 0.02):
        if what == "base":
            runs = (worst.base(worst.BASE_FAULTS[WORKS], v, k, dt=2e-4, late=late, brake=brake, brake_n=worst.WHEELS_N, seconds=1.2) for k in (2000, 5000))
        else:
            runs = (worst.arm(worst.ARM_FAULTS[WORKS], v, k, late=late, brake=brake, seconds=0.8 + 0.38 / v) for k in (2000, 5000))
        if not all(gentle(r) for r in runs):
            break
        best = v
    return round(float(best), 2)


if __name__ == "__main__":
    print("s from switch to motor  ", *(f"{x:6.3f}" for x in LATE))
    with ProcessPoolExecutor(4) as ex:
        for what, brake in (("base", 2.0), ("arm", 10.0), ("arm", 5.0), ("arm", 0.1)):
            print(f"{what:4} brakes at {brake:4} m/s2  ", *(f"{x:6.2f}" for x in ex.map(fastest, [(what, x, brake) for x in LATE])), " m/s", flush=True)
