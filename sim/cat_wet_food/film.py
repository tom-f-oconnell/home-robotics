"""Film a run saved by `try_runs.py --track DIR`: one view that follows the work, sped up.

python sim/cat_wet_food/film.py DIR/tall_onepost_0.npz out.mp4 --speed 8
python sim/cat_wet_food/film.py DIR/tall_onepost_0.npz clip.webp --speed 20 --fps 10      # small, for the docs
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
CAMERA = {"throw_away": "bin_cam", "serve": "mat_cam", "tuck": "mat_cam", "open": "can_cam", "loosen": "can_cam", "can_out": "can_cam", "can_in": "can_cam"}
AT_DISH = ("dish_out", "turn_out")  # steps whose close-up looks at the dish, wherever it stands then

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
    how = "by camera" if "by_camera" in t and t["by_camera"] else "exact positions"
    near = mujoco.MjvCamera()
    near.distance, near.azimuth, near.elevation = 0.7, 0, -30
    end = np.flatnonzero(t["step"] == "turn_out")[-1]  # the dish stands still from dish_out until after this
    near.lookat[:] = t["qpos"][end][m.jnt_qposadr[m.body("cat_dish").jntadr[0]] :][:3] + [0, 0, 0.08]
    frames = []
    for k in np.arange(0, len(t["qpos"]), a.speed / a.fps / 0.1).astype(int):
        d.qpos[:] = t["qpos"][k]
        mujoco.mj_forward(m, d)
        step, both = str(t["step"][k]), []
        for cam in ("overview", near if step in AT_DISH else CAMERA.get(step, "can_cam")):
            r.update_scene(d, cam)
            both.append(r.render().copy())
        im = Image.fromarray(np.concatenate(both, 1))
        ImageDraw.Draw(im).text((10, 8), f"{t['robot']}   {step.replace('_', ' ')}   {k * 0.1:.0f} s   {a.speed:.0f}x   {how}   simulation", fill=(0, 0, 0), font_size=18)
        frames.append(im)
    if a.out.endswith(".webp"):
        frames = [f.resize((640, 640 * f.height // f.width), Image.LANCZOS) for f in frames]
        frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, quality=45, method=6)
    else:
        with imageio.get_writer(a.out, fps=a.fps, macro_block_size=16, quality=7) as w:
            for f in frames:
                w.append_data(np.asarray(f))
