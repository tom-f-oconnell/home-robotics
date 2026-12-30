"""Where on or around its own base can each hand set down (or pick up) a detergent jug?

    python sim/carrying_tray/reach_map.py --robot tall_onepost,pitch_onepost

The base stays put. The jug (jug.py) hangs from one hand by its top handle, fingers straight down, and stands
on a spot at each height. Counted if the arm gets there and neither robot nor jug hits anything. x is forward
and y left of the point between the driven wheels; the lift column is at x = -2 to -6 cm.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "robot" / "aharobot")]
import grasping as g  # noqa: E402
import variants  # noqa: E402
from jug import HANDLE_Z, SHAPES  # noqa: E402

XS = np.round(np.arange(-0.52, 0.50, 0.08), 2)
YS = np.round(np.arange(-0.48, 0.49, 0.08), 2)
HEIGHTS = (0.0, 0.22, 0.32, 0.45, 0.60, 0.75)


def job(a):
    robot, side, h, size = a
    L, W, H = SHAPES[size]
    xml = f'''<mujoco><worldbody><geom name="floor" type="plane" size="3 3 .1"/>
<body name="jug" mocap="true"><geom name="jug" type="box" size="{L / 2} {W / 2} {(H - 0.05) / 2}" pos="0 0 {(H - 0.05) / 2}"/></body>
</worldbody></mujoco>'''
    m = variants.attach(xml, robot).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot, lift=0.5)
    c = g.Controller(m, d)
    other = "l" if side == "r" else "r"
    d.qpos[c.qadr[other][0]] = m.jnt_range[c.jids[other][0], 1]
    d2 = mujoco.MjData(m)
    # jug against the robot (all but this hand's fingers) or its base: distances, since both are "fixed"
    jug = m.geom("jug").id
    mine = [i for i in range(m.ngeom) if m.geom_bodyid[i] in g.robot_bodies(m) and m.geom_contype[i]
            and m.body(m.geom_bodyid[i]).name not in g.FINGERS[side]]
    ok = np.zeros((len(XS), len(YS)), bool)
    far = np.full(ok.shape, np.nan)
    for i, x in enumerate(XS):
        for j, y in enumerate(YS):
            for yaw in (0, np.pi / 2, np.pi, -np.pi / 2, np.pi / 4, -np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4):
                along = np.array([np.cos(yaw), np.sin(yaw), 0])
                open_ = np.array([-np.sin(yaw), np.cos(yaw), 0])
                q, e = c._ik_search(side, np.array([x, y, h + HANDLE_Z(size)]), g.tcp_frame([0, 0, -1.0], open_), 100, 0.004)
                if e > 0.006:
                    continue
                d2.qpos[:] = d.qpos
                d2.qpos[c.qadr[side]] = q
                d2.mocap_pos[0] = x, y, h
                d2.mocap_quat[0] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
                mujoco.mj_forward(m, d2)
                if g.robot_collisions(m, d2, ["jug"], touch_ok=g.FINGERS[side], self_collide=True):
                    continue
                if min(mujoco.mj_geomDistance(m, d2, jug, k, 0.05, None) for k in mine) < 0.005:
                    continue
                r = float(np.hypot(*(d2.site(f"{side}_tcp").xpos - d2.body(f"link_{side}1").xpos)[:2]))
                ok[i, j] = True
                far[i, j] = np.nanmin([far[i, j], r])
    return a, ok, far


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost")
    ap.add_argument("--size", default="big", choices=list(SHAPES))
    ap.add_argument("--heights", default=",".join(map(str, HEIGHTS)))
    a = ap.parse_args()
    hs = [float(h) for h in a.heights.split(",")]
    jobs = [(r, s, h, a.size) for r in a.robot.split(",") for h in hs for s in "rl"]
    with ProcessPoolExecutor(4) as ex:
        got = {k: (o, f) for k, o, f in ex.map(job, jobs)}
    for r in a.robot.split(","):
        for h in hs:
            (R, fr), (L, fl) = got[r, "r", h, a.size], got[r, "l", h, a.size]
            print(f"\n{r}, jug standing at {h} m: right hand {R.sum()}, left {L.sum()} of {R.size} spots (R/L and cm from the lift)")
            print("  y cm (left to right) " + " ".join(f"{100 * y:4.0f}" for y in YS[::-1]))
            for i in range(len(XS))[::-1]:
                print(f"  x {100 * XS[i]:4.0f}               " + " ".join(
                    f"{('B' if R[i, j] and L[i, j] else 'R' if R[i, j] else 'L') + f'{100 * np.nanmin([fr[i, j], fl[i, j]]):.0f}' if R[i, j] or L[i, j] else '.':>4s}"
                    for j in range(len(YS))[::-1]))


if __name__ == "__main__":
    main()
