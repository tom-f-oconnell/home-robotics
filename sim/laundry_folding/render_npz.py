"""Render a fold_newton.py recording with MuJoCo (robot and cloth).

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
    mesh = ClothMesh(spec, rec["cloth"][0], rec["tris"].reshape(-1, 3))
    m = spec.compile()
    mesh.bind(m)
    return m, mesh


class ClothMesh:
    """The cloth as one mesh whose vertices are rewritten every frame. (One decor geom per
    triangle, as before 2026-12-29, took about a second a frame at 20k triangles.) The mesh
    holds the cloth twice, the second time facing the other way and nudged down 0.5 mm,
    because MuJoCo doesn't draw the back of a triangle."""

    def __init__(self, spec, verts, tris):
        self.tris, self.n = tris, len(verts)
        both = np.concatenate([tris, tris[:, ::-1] + self.n])
        spec.add_mesh(name="cloth", uservert=np.concatenate([verts, verts - [0, 0, 0.0005]]).ravel(),
                      userface=both.ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(name="cloth", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="cloth",
                                rgba=[0.25, 0.55, 0.85, 1], contype=0, conaffinity=0)
        self.faces = both

    def bind(self, m):
        """After compiling: the mesh was moved to its own centre and axes; undo that."""
        self.id = m.mesh("cloth").id
        va, vn = m.mesh_vertadr[self.id], m.mesh_vertnum[self.id]
        fa, fn = m.mesh_faceadr[self.id], m.mesh_facenum[self.id]
        na, nn = m.mesh_normaladr[self.id], m.mesh_normalnum[self.id]
        if vn != 2 * self.n or nn != vn or not np.array_equal(m.mesh_face[fa:fa + fn], self.faces):
            raise RuntimeError("MuJoCo reordered the cloth mesh")
        m.mesh_facenormal[fa:fa + fn] = self.faces
        self.vert, self.normal = m.mesh_vert[va:va + vn], m.mesh_normal[na:na + nn]
        g = m.geom("cloth").id
        m.geom_pos[g], m.geom_quat[g] = 0, [1, 0, 0, 0]
        m.geom_sameframe[g] = 0  # else kinematics takes the frame from the body's inertia

    def update(self, m, renderer, v):
        a, b, c = (v[self.tris[:, k]] for k in range(3))
        fn = np.cross(b - a, c - a)
        n = np.stack([np.bincount(self.tris.ravel(), np.repeat(fn[:, k], 3), self.n) for k in range(3)], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        self.vert[:] = np.concatenate([v, v - 0.0005 * n])
        self.normal[:] = np.concatenate([n, -n])
        renderer._gl_context.make_current()
        mujoco.mjr_uploadMesh(m, renderer._mjr_context, self.id)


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
    m, mesh = build_model(rec)
    d = mujoco.MjData(m)
    names = list(rec["joint_names"])
    adr = [m.joint(n).qposadr[0] for n in names]
    qpos, cloth = rec["qpos"], rec["cloth"]
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.35, 0.0, 0.78]
    cam.distance = 1.3
    cam.azimuth = 135
    cam.elevation = -45

    def frame(i):
        d.qpos[adr] = qpos[i]
        mujoco.mj_kinematics(m, d)
        mesh.update(m, r, cloth[i])
        r.update_scene(d, args.camera if args.camera else cam)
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
