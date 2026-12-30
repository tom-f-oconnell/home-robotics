"""Film a run saved by `try_runs.py --track DIR`: one view that follows the work, sped up.

python sim/cat_wet_food/film.py DIR/tall_onepost_0.npz out.mp4 --speed 8
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
CAMERA = {"throw_away": "bin_cam", "serve": "mat_cam", "tuck": "mat_cam", "open": "can_cam", "loosen": "can_cam", "can_out": "can_cam", "can_in": "can_cam", "turn_out": "can_cam"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("track")
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=int, default=640)
    a = ap.parse_args()
    t = np.load(a.track)
    os.environ["HOMEBOT_ROBOT"] = str(t["robot"])
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw

    from homebot.scenes import SCENES

    ctx, env, _ = SCENES["cat_wet_food"].setup(int(t["seed"]), None)
    m, d = env.model, env.data
    h = a.width * 3 // 4 // 16 * 16
    r = mujoco.Renderer(m, h, a.width)
    with imageio.get_writer(a.out, fps=a.fps, macro_block_size=16, quality=7) as w:
        for k in np.arange(0, len(t["qpos"]), a.speed / a.fps / 0.1).astype(int):
            d.qpos[:] = t["qpos"][k]
            mujoco.mj_forward(m, d)
            step, both = str(t["step"][k]), []
            for cam in ("overview", CAMERA.get(step, "can_cam")):
                r.update_scene(d, cam)
                both.append(r.render().copy())
            im = Image.fromarray(np.concatenate(both, 1))
            ImageDraw.Draw(im).text((10, 8), f"{t['robot']}   {step.replace('_', ' ')}   {k * 0.1:.0f} s   {a.speed:.0f}x   simulation", fill=(0, 0, 0), font_size=18)
            w.append_data(np.asarray(im))
