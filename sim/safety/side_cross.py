"""Crossing thresholds: what push it takes, and how hard the jolts pull on the shoulder and elbow servos and on the arms' mounts.

    python sim/safety/side_cross.py        # about a minute
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "base_rolling"))
import crossings as c  # noqa: E402
import wheeled as w  # noqa: E402

BASE = "both"  # bigger casters on a pivoting rear axle
R = w.BASES[BASE].front_r


def run(job):
    name, shape, newton, speed = job
    seen, real = [], mujoco.mj_step

    def step(m, d, *a):
        real(m, d, *a)
        if d.time > 0.5:
            seen.append([d.actuator_force[m.actuator(f"{s}{i}").id] for s in "rl" for i in (2, 3)] + [d.qfrc_actuator[m.joint(f"joint_{s}1").dofadr[0]] for s in "rl"])

    mujoco.mj_step = step
    try:
        res = c.cross("tall_onepost", BASE, shape, speed=speed, torque=newton * R / 2)
    finally:
        mujoco.mj_step = real
    x = np.array(seen)
    n = int(0.01 / 0.001)
    smooth = np.apply_along_axis(lambda q: np.convolve(q, np.ones(n) / n, "valid"), 0, x)
    swing = np.abs(smooth - np.median(smooth, 0)).max(0)
    return name, newton, speed, res, swing


if __name__ == "__main__":
    shapes = {"flat floor": c.saddle(1e-4, 0.05, 0.01), **{k: c.THRESHOLDS[k] for k in list(c.THRESHOLDS)[:5]}}
    jobs = [(k, s, n, 0.2) for k, s in shapes.items() for n in (60, 100, 150, 200)]
    with ProcessPoolExecutor(4) as ex:
        for name, n, v, res, swing in ex.map(run, jobs):
            r = res if not isinstance(res, dict) else res.get("result", res)
            print(f"{name:28} {n:3} N  {str(r)[:60]:60} shoulder and elbow up to {swing[:4].max():4.1f} N·m, lift {swing[4:].max():4.0f} N", flush=True)
