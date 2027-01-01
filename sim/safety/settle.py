"""Can a cat that lands on the base stay there? With and without the cover (variants.make_spec(cover=True)).

    python sim/safety/settle.py

A limp, soft 4.5 kg body in the stand-in cat's shape is let go from 15 cm above the base, at 60 places and headings per case.
Limp is the easy case for "gets off by itself" and the hard one for "falls into a gap": a real cat would also jump off, or cling.
"""

import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
import variants  # noqa: E402

warnings.filterwarnings("ignore")

CAT = """<body name="cat" pos="3 0 0.5"><freejoint name="cat"/>
 <geom type="capsule" size="0.075" fromto="-0.12 0 0 0.13 0 0" mass="4" friction="{mu} 0.005 0.0001" priority="2" solref="0.03 1" condim="4"/>
 <geom type="sphere" size="0.05" pos="0.24 0 0.06" mass="0.5" friction="{mu} 0.005 0.0001" priority="2" solref="0.03 1"/></body>"""
SCENE = """<mujoco><option integrator="implicitfast" timestep="0.002"/><worldbody><geom type="plane" size="5 5 .1"/>{cat}</worldbody></mujoco>"""


def run(robot, cover, mu, n=60, seconds=4.0, lift=0.6):
    m = variants.attach(SCENE.format(cat=CAT.format(mu=mu)), robot, cover=cover).compile()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    q = m.joint("cat").qposadr[0]
    stayed, where = 0, []
    for _ in range(n):
        mujoco.mj_resetData(m, d)
        variants.set_home(m, d, robot, lift=lift)
        x, y, a = rng.uniform(-0.55, 0.03), rng.uniform(-0.25, 0.25), rng.uniform(-np.pi, np.pi)
        z = 0.20
        if cover:
            z = max(z, variants.ROOF_RIDGE - 1.15 * abs(y)) if x < variants.ROOF_FRONT else z
        elif robot.endswith("tray"):
            z = variants.TRAY_Z
        d.qpos[q:q + 7] = [x, y, z + 0.24, np.cos(a / 2), 0, 0, np.sin(a / 2)]
        while d.time < seconds:
            mujoco.mj_step(m, d)
        p = d.qpos[q:q + 3]
        if p[2] > 0.15:
            stayed += 1
            where.append((round(float(p[0]), 2), round(float(p[1]), 2)))
    return stayed, where


if __name__ == "__main__":
    for mu in (0.3, 0.8):
        for label, robot, cover in (("bare", "tall_onepost", False), ("tray", "tall_onepost_tray", False), ("cover", "tall_onepost", True)):
            k, w = run(robot, cover, mu)
            front = sum(x > variants.ROOF_FRONT - 0.05 for x, _ in w)
            print(f"friction {mu}: {label:6} {k} of 60 stayed on the base ({front} of them beside or in front of the lifts)", flush=True)
