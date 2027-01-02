"""Pictures of a garment on the folding table from the robot's own head camera, with the faults
of robot/vision/camera.py. The cloth can be any array of points: a laid-out garment, a paper fold
or a frame of the cloth simulation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "robot" / "vision"), str(ROOT / "robot" / "aharobot")]
import camera  # noqa: E402
import fold_newton as fn  # noqa: E402
import render_npz  # noqa: E402

def head_for(above):
    """(rad the head looks further down than at rest, rad it turns for each picture) to have the whole table in view, by
    how far the camera is above it. The pitch robot's is 35 cm lower and needs two pictures for the length of trousers.
    The OAK-D sees less at once, so either robot takes two."""
    if os.environ.get("HOMEBOT_HEAD") == "oakd":
        return (0.05, (0.35, -0.35)) if above > 0.85 else (-0.05, (0.65, -0.65))
    return (0.35, (0.0,)) if above > 0.85 else (0.05, (0.45, -0.45))

FURTHER = 0.45  # rad, how much higher the head looks for the far part of a deep table

# Joint angles that keep both arms out of the head camera's view of the table (random ones near the
# parked ones, that the arms reach from there without touching anything)
LOOK_POSE = {
    "tall": dict(r=(1.52, 0.30, -0.34, 0.46, 1.57, -0.19), l=(0.96, -0.70, 0.33, 2.59, -1.57, 0.34)),
    "pitch": dict(r=(0.83, -0.42, -1.21, 1.25, 1.00, 0.07), l=(0.65, 0.26, -0.57, 1.30, 0.49, 0.24)),
}


def look_pose(robot):
    """{side: joint angles} for a robot of variants.py."""
    return LOOK_POSE["pitch" if robot.startswith("pitch") else "tall"]


class GarmentScene:
    def __init__(self, verts, tris, table=None, z=fn.TABLE_TOP, seed=0, cloth=None, wood=None, size=None, perfect=False,
                 mounting=None, depth="none"):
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
        tilt, self.pans = head_for(self.d.cam("head_cam").xpos[2] - z)
        self.d.joint("joint_head_tilt").qpos[0] = tilt
        self.tilts = [tilt]
        if table[1] > 1.3:  # from the table's short end: a second look further on. The first ends about 1.2 m away, and the rest of a pair of
            self.tilts.append(tilt - FURTHER)  # trousers 1.2 m long was taken to go on to the table's end
        for s in "rl":
            self.d.joint(f"joint_{s}1").qpos[0] = 0.9
        # size None: the camera's own, which for the OAK-D also brings its own pair of grey cameras
        size = size or (None if os.environ.get("HOMEBOT_HEAD") == "oakd" and depth == "pair" else camera.head_size())
        self.cam = camera.Camera(m, "head_cam", size=size, seed=seed, perfect=perfect, mounting=mounting, depth=depth)

    def close(self):
        self.cam.close()

    def pose(self, joints: dict):
        for n, q in joints.items():
            self.d.joint(n).qpos[0] = q

    def own(self):
        """Where the robot sees itself: its model at its joint angles."""
        seg = self.cam._render(self.d, "seg")
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        return (geom >= 0) & (self.m.geom_bodyid[geom] > 0)

    def look(self, verts=None):
        """Pictures of the table with the cloth on it (verts None: without), as garment.Table wants them: [(Frame, own)]."""
        self.m.geom("cloth").group = 0 if verts is not None else 5  # 5 isn't drawn
        views = []
        for tilt, pan in [(t, p) for t in self.tilts for p in self.pans]:
            self.d.joint("joint_head_tilt").qpos[0], self.d.joint("joint_head_pan").qpos[0] = tilt, pan
            mujoco.mj_forward(self.m, self.d)
            if verts is not None:
                for r in self.cam.renderers():  # each has its own copy of the cloth
                    self.mesh.update(self.m, r, verts)
                self.cam.changed()
            views.append((self.cam.see(self.d), self.own()))
        self.d.joint("joint_head_tilt").qpos[0], self.d.joint("joint_head_pan").qpos[0] = self.tilts[0], self.pans[0]
        mujoco.mj_forward(self.m, self.d)
        return views
