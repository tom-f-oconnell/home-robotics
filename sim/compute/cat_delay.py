"""How long from light reaching a camera until the robot knows about the cat, for each computer, usual and bad case.

    python sim/compute/cat_delay.py

Every figure below is an ESTIMATE until speed_test.py and oak_cat.py have run on the real parts. Each step is (usual, 1 in 20, worst) ms.
What the motors then need is not in here: that is docs/safety.md.

Sources. Exposure and readout: indoor light, 30 pictures a second at most. Camera to computer: Luxonis gives 33 ms for 1080p colour over USB 3 and 7.5 to
25 ms for black and white (docs.luxonis.com/software/depthai/optimizing); people measure 40 to 100 ms for USB cameras in all. Detector in the OAK-D:
YOLOv6-nano takes 29 ms at 416 x 416 (docs.luxonis.com/hardware/platform/rvc/rvc2), this picture is 15% smaller, and depth runs on the same chip, so up to twice that.
Map comparison: speed_test.py --part watching on a cloud computer with all cores planning at a lower priority, times the board's speed from replay.py.
"""

from __future__ import annotations

import numpy as np
from replay import BOARDS

N = 20000
MISS = 0.15  # of looks that don't show a cat which is in view
TICK = 50  # ms between two times the speed limit is worked out
CAM_OAK = [(20, 35, 50), (33, 45, 85)]  # exposure and readout; to the computer
CAM_USB = [(20, 35, 50), (45, 70, 100)]
HEAD, HEAD_HALF, LOW = (74, 80, 84), (40, 47, 50), (68, 111, 118)  # map comparison, busy computer, before scaling
STEREO = (20, 26, 30)  # depth from two small pictures on the processor
DETECT, CUT = (30, 55, 80), (3, 10, 25)


def times(steps, k=1.0):
    return [tuple(k * x for x in s) for s in steps]


def options():
    pi, jet = BOARDS["Pi 4"]["core"], BOARDS["Jetson"]["core"]
    zoom = [*CAM_OAK, *times([CUT], 1.0), (5, 10, 20), DETECT, (5, 10, 30)]  # the whole picture is ready sooner; the zoomed one finds most
    return {  # name: (looks/s wanted, steps, which step keeps a core busy, so that the next look can't start)
        "Pi 4, OAK-D finds the cat": (10, zoom, None),
        "Pi 4, map, with the OAK-D's depth": (2, [*CAM_OAK, *times([HEAD_HALF], pi)], 2),
        "Pi 4, map, ordinary cameras": (2, [*CAM_USB, *times([STEREO, HEAD_HALF], pi)], 3),
        "Pi 4, map, a camera on the base": (2, [*CAM_USB, *times([LOW], pi)], 2),
        "Jetson, map, with the OAK-D's depth": (5, [*CAM_OAK, *times([HEAD], jet)], 2),
        "Jetson, map, a camera on the base": (5, [*CAM_USB, *times([LOW], jet)], 2),
        "Jetson, OAK-D finds the cat": (10, zoom, None),
    }


def draw(rng, step, n):
    usual, late, worst = step
    return np.interp(rng.random(n), (0, 0.5, 0.95, 1), (0.8 * usual, usual, late, worst))


def run(rng, rate, steps, core):
    parts = [draw(rng, s, N) for s in steps]
    delay = sum(parts)
    period = np.full(N, 1e3 / rate)
    if core is not None:
        period = np.maximum(period, parts[core])
    hit = rng.random(N) > MISS
    taken = np.cumsum(period)
    known = np.maximum.accumulate(taken + delay)
    # following it: how old the newest sighting is just before the next one arrives
    k = np.flatnonzero(hit)
    old = known[k[1:]] - taken[k[:-1]] + rng.random(len(k) - 1) * TICK
    # a cat that comes into view at a random moment counts once two looks in a row, near enough, have shown it
    first = np.flatnonzero(hit[:-1] & hit[1:]) + 1
    at = rng.random(4000) * taken[-50]
    j = first[np.searchsorted(taken[first - 1], at)]
    new = known[j] - at + rng.random(len(at)) * TICK
    return delay, old, new, 1e3 / period.mean()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    q = lambda x: "/".join(f"{np.percentile(x, p) / 1e3:.2f}" for p in (50, 95, 99.9))  # noqa: E731
    print(f"{'s: usual / 1 in 20 / 1 in 1000':40} {'looks/s':>8}  {'picture to answer':20} {'age before the next':20} {'comes into view to known'}")
    for name, (rate, steps, core) in options().items():
        delay, old, new, got = run(rng, rate, steps, core)
        print(f"{name:40} {got:8.1f}  {q(delay):20} {q(old):20} {q(new)}")
