"""The robot has arrived somewhere before the litter box: does it work out exactly where it stands and which way it faces?

    python sim/houses/line_up.py --house 5 --robot tall_onepost [--times 8]

It is put at random places it could have driven to, 0.5 to 1.2 m from the box, and told a place for the box that is off as much as
the map's is. Scored against where the box really is, in the robot's own frame.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping"), str(HERE.parents[1] / "robot")) if p not in sys.path]
import house as hs  # noqa: E402
from arrive import looks  # noqa: E402
from shape import Shape  # noqa: E402
from sim_base import SimBase, free_start  # noqa: E402
from slam import compose, inverse, wrap  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--house", type=int, default=5)
    a.add_argument("--robot", default="tall_onepost")
    a.add_argument("--times", type=int, default=8)
    a.add_argument("--off", type=float, default=0.07, help="error of the rough place, m, 1 sigma each way")
    a.add_argument("--loose", action="store_true", help="the box in the middle of the room, turned any way, looked at from any side")
    a = a.parse_args()
    h = hs.make_house(a.house, a.robot, 0, 12)
    t = next(t for t in h.things if t.name == "litter box")
    m = h.m
    k = m.body(t.body).id
    shape = Shape.of_bodies(m, [t.body], front=(0, -1), opening=(0.11, 0.125, 0.32))
    rng = np.random.default_rng(5)
    b = SimBase(h, np.zeros(3), seed=40)
    if a.loose:
        at = free_start(h, None, rng, clear=0.95)
        m.body_pos[k][:2] = at[:2]
        m.body_quat[k] = [math.cos(at[2] / 2), 0, 0, math.sin(at[2] / 2)]
    mujoco.mj_kinematics(m, h.d)
    R, p = h.d.xmat[k].reshape(3, 3), h.d.xpos[k]
    real = np.array([p[0], p[1], math.atan2(R[1, 0], R[0, 0])])
    rows = []
    for _ in range(4000):
        if len(rows) >= a.times:
            break
        r, w = rng.uniform(0.75, 1.5), rng.uniform(-math.pi, math.pi)
        at = np.array([real[0] + r * math.cos(w), real[1] + r * math.sin(w), w + math.pi + rng.uniform(-0.3, 0.3)])
        if h.truth.room_of(*at[:2]) != h.truth.room_of(*real[:2]) or b._hit(at):
            continue
        b.true, b.odom = at.copy(), np.zeros(3)
        b._place(at)
        true = compose(inverse(at), real)
        fit = shape.fit(looks(b, b.odom, true), true[:2] + np.clip(rng.normal(0, a.off, 2), -0.17, 0.17))
        side = math.degrees(wrap(w - (real[2] - math.pi / 2)))  # 0: before its entrance
        rows.append((100 * math.hypot(*(fit.pose - true)[:2]), abs(math.degrees(wrap(fit.pose[2] - true[2]))), fit.sure))
        print(f"from {side:5.0f} deg, {r:.1f} m: {rows[-1][0]:5.1f} cm {rows[-1][1]:6.1f} deg  score {fit.score:.2f} rival {fit.rival:.2f} {'sure' if fit.sure else 'not sure'}", flush=True)
    sure = [r for r in rows if r[2]]
    print(f"sure {len(sure)} of {len(rows)}; of those {sum(r[0] < 3 and r[1] < 8 for r in sure)} within 3 cm and 8 degrees")


if __name__ == "__main__":
    main()
