"""Pictures for README.md: a bowl on edge with the stock hand at its rim, an upside-down one with the wide hand across it,
and the lip tipping one up.

    MUJOCO_GL=egl python sim/bowl_placement/pictures.py docs/img/bowl_placement.jpg
"""

import sys

import hook as H
import mujoco
import numpy as np
import placements as P
import robot_bowls as rb
from PIL import Image


def shot(m, d, at, azimuth, size=(480, 520)):
    r = mujoco.Renderer(m, *size)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = at
    cam.distance, cam.azimuth, cam.elevation = 0.62, azimuth, -18
    r.update_scene(d, cam)
    return r.render()


def scene(hand, bowl, tilt, heading, xy, kind=None):
    P.use_bowl(bowl)
    m, d, h, rk = H.build("real_lower", hand, kind) if kind else P.build("real_lower", 1, hand)
    mujoco.mj_forward(m, d)
    o, shape = d.xpos[rk].copy(), P.Shape(bowl)
    R = P.attitude(tilt, heading)
    P.put(m, d, 0, P.lower(m, d, 0, o[:2] + xy, R, shape.h, o[2] + 0.3), R)
    P.run(m, d, 1.0)
    return m, d, h, shape, o + [xy[0], xy[1], 0.10]


def main():
    out = []
    t, h, y = rb.SPOTS["bowl_turquoise"]
    m, d, hand, shape, at = scene("stock", "bowl_turquoise", t, h, np.array([0.0, y]))
    q = next(q for q in P.clear_grips(m, d, hand, 0, shape) if not isinstance(q[3], str))
    hand.put(q[0], q[1], q[4])
    out.append(shot(m, d, at, 60))
    m, d, hand, shape, at = scene("wide_flat_pads", "bowl_white", 180, 0, np.array([0.0, 0.0]))
    q = next(q for q in P.clear_grips(m, d, hand, 0, shape) if q[3] == "across")
    hand.put(q[0], q[1], q[4])
    out.append(shot(m, d, at, 60))
    m, d, hand, shape, at = scene("stock", "bowl_white", 180, 0, np.array([0.05, 0.0]), "side")
    for up_to in (3, 45):
        d2 = mujoco.MjData(m)
        mujoco.mj_copyData(d2, m, d)
        H.tip(m, d2, shape, "side", 0.0, 0, 0.010, up_to)
        out.append(shot(m, d2, at, 65))
    Image.fromarray(np.hstack(out)).save(sys.argv[1])


if __name__ == "__main__":
    main()
