"""Render a fold_newton.py recording with MuJoCo (robot) + triangles (cloth).

    python sim/laundry_folding/render_npz.py towel.npz              # contact sheet PNG
    python sim/laundry_folding/render_npz.py towel.npz --mp4 out.mp4  # needs ffmpeg
    python sim/laundry_folding/render_npz.py towel.npz --camera head_cam

Works headless (MUJOCO_GL=egl or osmesa).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "robot" / "aharobot"))
import aharobot_utils as au  # noqa: E402


def build_model(rec):
    spec = mujoco.MjSpec.from_file(str(au.SCENE_XML))
    tx, ty, tz = rec["table_x"], rec["table_y"], float(rec["table_top"])
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[tx.mean(), ty.mean(), tz / 2],
        size=[(tx[1] - tx[0]) / 2, (ty[1] - ty[0]) / 2, tz / 2],
        rgba=[0.55, 0.42, 0.3, 1],
        contype=0, conaffinity=0,
    )
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    return spec.compile()


def add_cloth(scn, verts, tris, rgba=(0.25, 0.55, 0.85, 1.0)):
    """Append cloth triangles (both faces) to the scene as mjGEOM_TRIANGLE decor."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    e1, e2 = b - a, c - a
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    for flip in (False, True):
        for k in range(len(tris)):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            if flip:  # back face, nudged 0.5 mm so the two faces don't z-fight
                mat = np.stack([e2[k], e1[k], -n[k]], axis=1)
                pos = a[k] - 0.0005 * n[k]
                col = np.array([0.8 * x for x in rgba[:3]] + [rgba[3]], np.float32)
            else:
                mat = np.stack([e1[k], e2[k], n[k]], axis=1)
                pos = a[k]
                col = np.array(rgba, np.float32)
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_TRIANGLE, np.ones(3), pos, mat.flatten(), col)
            scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("--camera", default=None, help="robot camera name; default is an overview camera")
    ap.add_argument("--mp4", type=Path, default=None)
    ap.add_argument("--every", type=int, default=2, help="render every Nth frame for the MP4")
    ap.add_argument("--sheet", type=int, default=8, help="frames in the PNG contact sheet")
    ap.add_argument("--robot", default="stock", help="a robot from robot/aharobot/variants.py")
    args = ap.parse_args()
    au.use_robot(args.robot)

    rec = np.load(args.npz, allow_pickle=False)
    m = build_model(rec)
    d = mujoco.MjData(m)
    names = list(rec["joint_names"])
    adr = [m.joint(n).qposadr[0] for n in names]
    tris = rec["tris"].reshape(-1, 3)
    qpos, cloth = rec["qpos"], rec["cloth"]
    r = mujoco.Renderer(m, 480, 640, max_geom=10000 + 2 * len(tris))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.35, 0.0, 0.78]
    cam.distance = 1.3
    cam.azimuth = 135
    cam.elevation = -45

    def frame(i):
        d.qpos[adr] = qpos[i]
        mujoco.mj_kinematics(m, d)
        r.update_scene(d, args.camera if args.camera else cam)
        add_cloth(r.scene, cloth[i], tris)
        return r.render()

    n = len(qpos)
    idx = np.linspace(0, n - 1, args.sheet).astype(int)
    imgs = [frame(i) for i in idx]
    rows = [np.concatenate(imgs[k:k + 4], 1) for k in range(0, len(imgs), 4)]
    from PIL import Image

    out = args.npz.with_suffix(".png")
    Image.fromarray(np.concatenate(rows, 0)).save(out)
    print("wrote", out)

    if args.mp4:
        fps = int(rec["fps"]) // args.every
        p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480",
             "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", str(args.mp4)],
            stdin=subprocess.PIPE,
        )
        for i in range(0, n, args.every):
            p.stdin.write(frame(i).tobytes())
        p.stdin.close()
        p.wait()
        print("wrote", args.mp4)


if __name__ == "__main__":
    main()
