"""How hard a sideways push on the arm gets before the shoulder or elbow servo can notice it. A few seconds.

    python sim/safety/side_feel.py

The stock arm's shoulder and elbow both turn about upright axes, so gravity and what the hand carries don't load them while it is still. A level push F
at a point shows as F x (how far its line passes from the joint's axis). Straight along the arm it passes through both axes and shows nowhere.
For every arm pose with the hand beyond the cover, and a push straight back at elbow, mid-forearm, hand or the end of a 20 cm thing in the hand:
the N at which shoulder or elbow feels `feel` N·m more than expected. Nothing is measured: what a real servo can tell is a guess, 1 to 3 N·m of 6.8.
"""

import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
warnings.filterwarnings("ignore")
import variants  # noqa: E402

FRONT, SIDE, MOST = 0.091, 0.298, 6.8  # m, the cover for the rear axle; N·m two servos on a joint give


def poses():
    m = variants.make_spec("tall_onepost").compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", lift=0.05)
    j2, j3 = m.joint("joint_r2"), m.joint("joint_r3")
    for a in np.linspace(*j2.range, 41):
        for b in np.linspace(*j3.range, 41):
            d.qpos[j2.qposadr[0]], d.qpos[j3.qposadr[0]] = a, b
            mujoco.mj_kinematics(m, d)
            sh, el, wr = (d.xanchor[m.joint(f"joint_r{i}").id][:2].copy() for i in (2, 3, 4))
            tip = d.site("r_tcp").xpos[:2].copy()
            out = (tip - wr) / max(np.hypot(*(tip - wr)), 1e-6)
            yield sh, el, {"elbow": el, "forearm": (el + wr) / 2, "hand": tip, "held": tip + 0.2 * out}


def off(p, axis, way):
    r = p - axis
    return abs(r[0] * way[1] - r[1] * way[0])


def main():
    P = list(poses())
    print("push against the robot's movement; share of poses in which the servos feel it before 20 N, and the median N")
    for name, way_of in (("drives forwards", lambda p: np.array([1.0, 0])), ("drives backwards", lambda p: np.array([-1.0, 0])),
                         ("turns on the spot", lambda p: np.array([-p[1], p[0]]) / np.hypot(*p))):
        for where in ("elbow", "forearm", "hand", "held"):
            arms = []
            for sh, el, pts in P:
                p = pts[where]
                way = way_of(p)
                lead = p[0] > FRONT if name == "drives forwards" else p[0] < -0.69 if name == "drives backwards" else p[1] < -SIDE or p[0] > FRONT
                if lead:
                    arms.append(max(off(p, sh, way), 0 if where == "elbow" else off(p, el, way)))
            if not arms:
                print(f"{name:18} {where:8} never outside the cover")
                continue
            arms = np.maximum(np.array(arms), 1e-3)
            print(f"{name:18} {where:8}", "  ".join(f"{t:g} N·m: {100 * (t / arms <= 20).mean():3.0f}%, {np.median(t / arms):3.0f} N" for t in (1, 2, 3)))
    print("so the push's line has to pass the shoulder's or elbow's axis by at least", ", ".join(f"{100 * t / 20:.0f} cm for {t} N·m" for t in (1, 2, 3)))


if __name__ == "__main__":
    main()
