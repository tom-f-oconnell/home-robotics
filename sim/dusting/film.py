"""A video, or one picture, of a run of run.py. Grey is where dust still lies.

    python sim/dusting/film.py RUN.npz OUT.mp4 [--t0 30 --t1 90 --speed 6] [--near]
    python sim/dusting/film.py RUN.npz OUT.png --t0 42 [--near]"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(a):
    import mujoco
    import numpy as np

    from homebot.scenes import SCENES

    SCENES["dust_room"]
    scene = sys.modules["homebot_scene_dust_room"]
    z = np.load(a.run)
    env, room, _ = scene.build(int(z["seed"]))
    m, d, covers = env.model, env.data, env.props["dust"].covers
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 960
    m.vis.headlight.ambient[:] = 0.45
    n = sum(len(c.done) for c in covers.values())
    ren = mujoco.Renderer(m, a.size[1], a.size[0], max_geom=40000)
    cam, aim = mujoco.MjvCamera(), None
    b = [m.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]

    def draw(k, first):
        nonlocal aim
        d.qpos[:] = z["qpos"][k]
        mujoco.mj_forward(m, d)
        x, y, yaw = d.qpos[b]
        p = d.site("l_tcp").xpos
        to = np.array([p[0], p[1], p[2] - 0.1]) if a.near else np.array([x + 0.5 * np.cos(yaw), y + 0.5 * np.sin(yaw), 0.95])
        at = np.array([*to, yaw])
        aim = at if first else aim + 0.15 * np.r_[at[:3] - aim[:3], (at[3] - aim[3] + np.pi) % (2 * np.pi) - np.pi]
        cam.lookat, cam.distance, cam.elevation, cam.azimuth = aim[:3], 1.5 if a.near else 2.7, a.down, np.degrees(aim[3]) + a.side
        ren.update_scene(d, cam)
        done, i = np.unpackbits(z["done"][k])[:n].astype(bool), 0
        for c in covers.values():
            D, i = done[i : i + len(c.done)].reshape(c.nx, c.ny), i + len(c.done)
            if np.hypot(*(np.array(c.top.center[:2]) - [x, y])) > 2.0:
                continue
            P = c.top.world(c.cells.reshape(c.nx, c.ny, 2)[::2, ::2].reshape(-1, 2)[~D[::2, ::2].ravel()])
            for q in P:
                if ren.scene.ngeom >= ren.scene.maxgeom:
                    break
                mujoco.mjv_initGeom(ren.scene.geoms[ren.scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([0.007, 0.007, 0.0006]), np.array([*q, c.top.center[2] + 0.001]),
                                    np.eye(3).ravel(), np.array([0.45, 0.43, 0.42, 1.0], np.float32))
                ren.scene.ngeom += 1
        return ren.render()

    t = z["t"]
    import imageio

    if a.out.suffix != ".mp4":
        return imageio.imwrite(a.out, draw(int(np.searchsorted(t, a.t0)), True))
    ks = np.searchsorted(t, np.arange(a.t0, min(a.t1, t[-1]), a.speed / 25))
    with imageio.get_writer(a.out, fps=25, quality=6, macro_block_size=8) as f:
        for i, k in enumerate(ks):
            f.append_data(draw(min(int(k), len(t) - 1), i == 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--t0", type=float, default=0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--speed", type=float, default=8)
    ap.add_argument("--near", action="store_true")
    ap.add_argument("--side", type=float, default=35)
    ap.add_argument("--down", type=float, default=-32)
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720))
    main(ap.parse_args())
