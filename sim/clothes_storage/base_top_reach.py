"""Where over its own base, and in front of it, can each hand of a robot work, pointing down?

    python sim/clothes_storage/base_top_reach.py --robot tall_onepost,pitch_onepost

The base stays put. For a grid of spots at each height: can the right hand, the left hand, get its grasp
point there with the fingers straight down (or leaning up to 30 degrees) without the robot touching itself?
x is forward, y left, from the base's centre of turning. An enclosure's top is added as a thin slab at the height
asked about, behind the column, so the arms have to stay above it.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "dish_unloading", HERE.parent / "dishwasher_loading", HERE.parent / "design_study", HERE.parents[1] / "robot" / "aharobot"):
    sys.path.insert(0, str(p))
import first_shelf as fs  # noqa: E402
import variants  # noqa: E402

g, al = fs.g, fs.al
X, Y, Z = np.eye(3)
XS = {"behind": np.round(np.arange(-0.55, -0.09, 0.09), 2), "front": np.round(np.arange(0.15, 0.80, 0.09), 2)}
YS = np.round(np.arange(-0.36, 0.37, 0.09), 2)


def job(a):
    robot, side, where, height = a
    slab = f'<geom name="top" type="box" size="0.255 0.28 0.005" pos="-0.325 0 {height - 0.005}"/>' if where == "behind" else ""
    m = variants.attach(f'<mujoco><worldbody><geom type="plane" size="3 3 .1"/><body name="deck">{slab}</body></worldbody></mujoco>', robot).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot, base=(0, 0, 0))
    c = al.Controller(m, d)
    other = "l" if side == "r" else "r"
    d.qpos[c.qadr[other][0]] = m.jnt_range[c.jids[other][0], 1]  # out of the way
    ok = np.zeros((len(XS[where]), len(YS)), bool)
    d2 = mujoco.MjData(m)
    for i, x in enumerate(XS[where]):
        for j, y in enumerate(YS):
            for lean_x, lean_y in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)):
                z = np.array([np.sin(lean_x), np.sin(lean_y), -1.0])
                z /= np.linalg.norm(z)
                for o in (X, Y):
                    if ok[i, j]:
                        break
                    q, e = c._ik_search(side, np.array([x, y, height + 0.03]), g.tcp_frame(z, o), 100, 0.004)
                    if e > 0.008:
                        continue
                    d2.qpos[:] = d.qpos
                    d2.qpos[c.qadr[side]] = q
                    mujoco.mj_forward(m, d2)
                    ok[i, j] = not g.robot_collisions(m, d2, touch_ok=g.FINGERS[side], self_collide=True)
    return a, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost")
    ap.add_argument("--heights", default="0.35,0.55,0.75,0.95")
    a = ap.parse_args()
    jobs = [(r, s, w, float(h)) for r in a.robot.split(",") for w in XS for h in a.heights.split(",") for s in "rl"]
    with ProcessPoolExecutor(4) as ex:
        got = dict(ex.map(job, jobs))
    for r in a.robot.split(","):
        for w in XS:
            for h in map(float, a.heights.split(",")):
                R, L = got[r, "r", w, h], got[r, "l", w, h]
                print(f"\n{r}, {w} the column, surface at {h} m: right hand {R.sum()}, left {L.sum()}, either {(R | L).sum()}, both {(R & L).sum()} of {R.size} spots")
                print("        y (left to right) " + " ".join(f"{100 * y:4.0f}" for y in YS[::-1]))
                for i in range(len(XS[w]))[::-1]:
                    print(f"  x {100 * XS[w][i]:4.0f} cm             " + " ".join(f"{'both' if R[i, j] and L[i, j] else 'R' if R[i, j] else 'L' if L[i, j] else '.':>4s}" for j in range(len(YS))[::-1]))


if __name__ == "__main__":
    main()
