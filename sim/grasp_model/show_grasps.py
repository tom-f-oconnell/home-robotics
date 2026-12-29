"""Picture of GraspGen-X's best usable grasp on some dishes, from hand_bench.py's results.

    MUJOCO_GL=egl python show_grasps.py --bench outputs/hand_full.json --out outputs/grasps.png
"""

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import hand_bench as hb

SHOW = [("mug_white_yellow", "upright"), ("glass_tapered", "upright"), ("bowl_patterned", "upright"),
        ("spoon_red", "flat"), ("dinner_plate_ruby_ring", "at_edge"), ("mug_enamel_red", "upside_down")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="outputs/hand_full.json")
    ap.add_argument("--out", default="outputs/grasps.png")
    args = ap.parse_args()
    rows = {(r["dish"], r["staging"]): r for r in json.load(open(args.bench))}
    tiles = []
    for name, staging in SHOW:
        r = rows[name, staging]
        t = r["tries"][0]
        m, d, _ = hb.build(name, staging, r["gripper"])
        m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
        hand = hb.Hand(m, d)
        hand.put(np.array([hb.al.STAGE[0], -0.6, hb.TOP + 0.6]), np.eye(3), 0.03)
        for _ in range(500):
            mujoco.mj_step(m, d)
        # stop once the fingers have closed, before the lift
        pos, R = np.array(t["pos"]), np.array(t["R"])
        hand.put(pos - hb.APPROACH * R[:, 2], R, t["opening"])
        d.ctrl[hand.act] = t["opening"]
        for k in range(500):
            hand.goal(pos - hb.APPROACH * (1 - (k + 1) / 500) * R[:, 2], R)
            mujoco.mj_step(m, d)
        d.ctrl[hand.act] = 0.0
        for _ in range(300):
            mujoco.mj_step(m, d)
        ren = mujoco.Renderer(m, 720, 960)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = 0.5 * (d.xpos[m.body("dish").id] + pos) + [0, 0, 0.03]
        cam.distance, cam.elevation, cam.azimuth = 0.62, -28, 60
        ren.update_scene(d, cam)
        im = Image.fromarray(ren.render())
        ImageDraw.Draw(im).text((16, 12), f"{name.replace('_', ' ')}, {staging.replace('_', ' ')}: "
                                f"{'held' if t['held'] else 'lost'}", fill="white", font_size=30)
        tiles.append(im)
    w, h = tiles[0].size
    out = Image.new("RGB", (3 * w, 2 * h))
    for k, im in enumerate(tiles):
        out.paste(im, (k % 3 * w, k // 3 * h))
    out.resize((3 * w // 2, h)).save(args.out)


if __name__ == "__main__":
    main()
