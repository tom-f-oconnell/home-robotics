"""The cameras on the robot's wrists, for homebot skills: pictures with the camera's place as the robot knows it.

    eyes = WristEyes(robot, "right", seed=0)
    eyes.calibrate()                 # once: looks at its own open fingers to learn how the camera sits on the hand
    frame = eyes.see()               # vision.camera.Frame, colour only, in the room's axes

A wrist camera is mounted a little differently than believed (vision.camera.Mounting: 3 mm and 0.3 degrees per
axis, 1 sigma, drawn once per run and hand). The simulator's picture is the real one; the error is in what the Frame says
about where it was taken from. calibrate() finds most of it again from the picture alone.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

for _p in (Path(__file__).resolve().parents[1] / "robot", Path(__file__).resolve().parents[1] / "robot" / "aharobot"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vision.camera import Camera, Mounting, _turn  # noqa: E402
from vision.fingers import calibrate, mesh_edges, moved  # noqa: E402

SIDE = {"right": "r", "left": "l"}


class WristEyes:
    def __init__(self, robot, hand, seed=0, mounting: Mounting | None = None, shiny=()):
        """shiny: names of bodies of bare steel, which mirror the room."""
        self.r, self.hand, self.s = robot, hand, SIDE[hand]
        self.m, self.d = robot.m, robot.d
        self.name = f"{self.s}_wrist_cam"
        self.camera = Camera(self.m, self.name, depth="none", seed=seed, mounting=Mounting(0.0, 0.0))  # the error is added in _raw
        for g in range(self.m.ngeom):
            if self.m.body(int(self.m.geom_bodyid[g])).name in shiny:
                self.camera.kind[g] = "shiny"
                self.camera.level[g], self.camera.mirror[g] = self.camera.pair.texture["shiny"], self.camera.pair.reflect["shiny"]
        rng = np.random.default_rng([8800 + seed, *self.name.encode()])
        mt = mounting or Mounting()
        self.dp, self.dr = mt.pos * rng.standard_normal(3), mt.rot * rng.standard_normal(3)
        self.right = (np.zeros(3), np.zeros(3))  # what calibrate() found, in the hand's axes
        self.score = None

    def close(self):
        self.camera.close()

    def _raw(self):
        """A picture, with the camera's believed place in the hand's axes."""
        f = self.camera.see(self.d)
        p, R = self.r.tcp_pose(self.hand)
        return replace(f, pos=R.T @ (f.pos + f.R @ self.dp - p), R=R.T @ f.R @ _turn(self.dr))

    def in_hand(self):
        return moved(self._raw(), *self.right)

    def see(self):
        f = self.in_hand()
        p, R = self.r.tcp_pose(self.hand)
        return replace(f, pos=p + R @ f.pos, R=R @ f.R)

    def finger_edges(self):
        """Edges of both fingers as they are now, in the hand's axes: points, directions, normals of the two faces."""
        m, d = self.m, self.d
        p, R = self.r.tcp_pose(self.hand)
        out = []
        for e in "lr":
            b = m.body(f"link_{self.s}7{e}")
            for g in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]):
                k = int(m.geom_dataid[g])
                if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] > 2:
                    continue
                V = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                F = m.mesh_face[m.mesh_faceadr[k]: m.mesh_faceadr[k] + m.mesh_facenum[k]]
                V = (d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T - p) @ R
                out.append(mesh_edges(V, F))
        return tuple(np.concatenate(q) for q in zip(*out))

    def calibrate(self, openings=(0.05, 0.10), least=0.6):
        """Look at the open fingers, twice, to learn how the camera sits on the hand. Returns how well they matched
        (0 to 1); below `least` nothing is changed."""
        frames, edges = [], []
        for o in openings:
            self.r.set_gripper(self.hand, o)
            frames.append(self._raw())
            edges.append(self.finger_edges())
        t, w, s = calibrate(frames, edges)
        self.score = s
        if s > least:
            self.right = (t, w)
        return s

    def off(self):
        """For scoring only: how far (mm, and degrees) the believed place of the camera is from the real one, and how far
        off a point 20 cm in front of it is therefore seen (mm)."""
        f, c = self.in_hand(), self.camera.see(self.d)
        p, R = self.r.tcp_pose(self.hand)
        pos, rot = R.T @ (c.pos - p), R.T @ c.R
        a = np.degrees(np.arccos(np.clip((np.trace(rot.T @ f.R) - 1) / 2, -1, 1)))
        ahead = np.array([0, 0, 0.2])
        return [round(float(v), 2) for v in (1000 * np.linalg.norm(f.pos - pos), a, 1000 * np.linalg.norm(f.pos + f.R @ ahead - pos - rot @ ahead))]
