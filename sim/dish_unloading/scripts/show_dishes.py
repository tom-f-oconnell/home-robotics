"""Picture of all the realistic dishes: as drawn, and their collision pieces.

    MUJOCO_GL=egl python scripts/show_dishes.py --out outputs/dishes.png
"""

from __future__ import annotations

import argparse
import os
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dish_unloading import items, scanned  # noqa: E402


def table(names, spacing=0.30, per_row=6):
    """Model with the named dishes standing on a table, one body each, settled."""
    assets, bodies = [], []
    for k, n in enumerate(names):
        scanned.reset()
        scanned.use(n)
        t = scanned.DISHES[n].type
        spec = items.ITEM_TYPES[t]
        z = 0.002 if spec.kind == "hollow" else 0.02
        x = items.item_xml(n, t, [spacing * (k % per_row), -spacing * (k // per_row), z], [1, 0, 0, 0])
        assets.append(items.asset_xml().replace(f'"dish_{t}', f'"{n}'))
        bodies.append(x.replace(f'"dish_{t}', f'"{n}'))
    scanned.reset()
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
      <visual><global offwidth="1800" offheight="1100"/><headlight ambient=".4 .4 .4" diffuse=".5 .5 .5"/></visual>
      <default><default class="item"><geom friction="0.9 0.01 0.001" condim="4" solref="0.004 1"
        solimp="0.95 0.99 0.001"/></default></default>
      <asset>{''.join(assets)}</asset><worldbody><light pos="0.7 -2 3" dir="0 0.5 -1"/>
      <geom type="plane" size="5 5 .1" rgba=".45 .42 .4 1"/>{''.join(bodies)}</worldbody></mujoco>""")
    d = mujoco.MjData(m)
    return m, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/dishes.png")
    args = ap.parse_args()
    names = list(scanned.DISHES)
    m, d = table(names)
    for _ in range(1000):
        mujoco.mj_step(m, d)
    for n in names:
        b = m.body(n).id
        tilt = np.degrees(np.arccos(np.clip(d.xmat[b][8], -1, 1)))
        v = np.abs(d.qvel[m.body_dofadr[b]:][:6]).max()
        print(f"{n:24} height {d.xpos[b][2] * 1000:5.1f} mm, tilt {tilt:4.1f} deg, speed {v:.4f}")
    r = mujoco.Renderer(m, 1100, 1800)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.75, -0.28, 0.0]
    cam.distance, cam.elevation, cam.azimuth = 1.75, -45, 90
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    opt = mujoco.MjvOption()
    r.update_scene(d, cam, opt)
    Image.fromarray(r.render()).save(args.out)
    opt.geomgroup[2], opt.geomgroup[3] = 0, 1
    rng = np.random.default_rng(0)
    hidden = m.geom_group == 3
    m.geom_rgba[hidden] = np.c_[rng.uniform(0.3, 1, (hidden.sum(), 3)), np.ones(hidden.sum())]
    r.update_scene(d, cam, opt)
    Image.fromarray(r.render()).save(args.out.replace(".png", "_collision.png"))


if __name__ == "__main__":
    main()
