"""Pictures of a garment on the folding table from the robot's own head camera, with the faults
of robot/vision/camera.py. The cloth can be any array of points: a laid-out garment, a paper fold
or a frame of the cloth simulation."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "robot" / "vision"), str(ROOT / "robot" / "aharobot")]
import camera  # noqa: E402
import fold_newton as fn  # noqa: E402
import render_npz  # noqa: E402

def tilt_for(above):
    """rad the head looks further down than at rest to have the whole table in view, by how far the camera is above it."""
    return 0.35 if above > 0.85 else 0.05


class GarmentScene:
    def __init__(self, verts, tris, table=None, z=fn.TABLE_TOP, seed=0, cloth=None, wood=None, size=(1080, 1920), perfect=False,
                 mounting=None, tilt=None):
        table = table or (*fn.TABLE["x"], *fn.TABLE["y"])
        self.table, self.z = table, z
        self.m, self.mesh = render_npz.build_model(dict(table_x=np.array(table[:2]), table_y=np.array(table[2:]), table_top=z,
                                                        cloth=verts[None], tris=tris))
        m = self.m
        if cloth is not None:
            m.geom("cloth").rgba[:3] = cloth
        if wood is not None:
            m.geom_rgba[m.geom("cloth").id - 1][:3] = wood  # the table is added just before the cloth
        self.d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, m.key("home").id)
        mujoco.mj_forward(m, self.d)
        self.d.joint("joint_head_tilt").qpos[0] = tilt_for(self.d.cam("head_cam").xpos[2] - z) if tilt is None else tilt
        for s in "rl":
            self.d.joint(f"joint_{s}1").qpos[0] = 0.9
        self.cam = camera.Camera(m, "head_cam", size=size, seed=seed, perfect=perfect, mounting=mounting,
                                 depth="none")

    def close(self):
        self.cam.close()

    def pose(self, joints: dict):
        for n, q in joints.items():
            if n != "joint_head_tilt":
                self.d.joint(n).qpos[0] = q

    def own(self):
        """Where the robot sees itself: its model at its joint angles."""
        seg = self.cam._render(self.d, "seg")
        geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        return (geom >= 0) & (self.m.geom_bodyid[geom] > 0)

    def look(self, verts=None):
        """A picture of the table with the cloth on it (verts None: without)."""
        mujoco.mj_forward(self.m, self.d)
        self.m.geom("cloth").group = 0 if verts is not None else 5  # 5 isn't drawn
        if verts is None:
            return self.cam.see(self.d)
        self.mesh.update(self.m, self.cam.r, verts)
        return self.cam.see(self.d)
