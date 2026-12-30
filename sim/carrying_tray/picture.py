"""Draws docs/img/robot_tray.png: both designs with the tray and two measuring cups in its holder.

    MUJOCO_GL=egl python sim/carrying_tray/picture.py
"""

import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "robot" / "aharobot")]
warnings.filterwarnings("ignore")
import variants  # noqa: E402

Z = variants.TRAY_Z
# the cup block of robot/cad/tray.py, with two cups of detergent
CUPS = f'''<body><geom type="box" size="0.109 0.0585 0.006" pos="-0.048 -0.2105 {Z + 0.006}" rgba="0.75 0.6 0.35 1"/>''' + "".join(
    f'<geom type="cylinder" size="0.031 0.034" pos="{x} -0.21 {Z + 0.035}" rgba="0.2 0.45 0.9 1"/><geom type="cylinder" size="0.027 0.001" pos="{x} -0.21 {Z + 0.0695}" rgba="0.1 0.2 0.6 1"/>'
    for x in (-0.03, -0.11)) + "</body>"
SCENE = f'''<mujoco><visual><global offwidth="1600" offheight="1600"/><headlight ambient="0.5 0.5 0.5" diffuse="0.35 0.35 0.35" specular="0 0 0"/><map znear="0.05"/></visual>
<asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="16" height="96"/></asset>
<worldbody><light pos="1 2 3.5" dir="-0.3 -0.6 -1" diffuse="0.4 0.4 0.4" specular="0 0 0"/><geom type="plane" size="6 6 .1" rgba="0.95 0.95 0.95 1"/>{CUPS}</worldbody></mujoco>'''


def main():
    out = []
    for robot in ("tall_onepost_tray", "pitch_onepost_tray"):
        m = variants.attach(SCENE, robot).compile()
        d = mujoco.MjData(m)
        variants.set_home(m, d, robot, lift=0.75)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 1400, 1000)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = -0.12, -0.05, 0.92
        cam.distance, cam.azimuth, cam.elevation = 2.9, 140, -28
        r.update_scene(d, cam)
        out.append(r.render().copy())
    Image.fromarray(np.hstack(out)).save(HERE.parents[1] / "docs" / "img" / "robot_tray.png")


if __name__ == "__main__":
    main()
