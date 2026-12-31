"""The robot's own eyes for the dishwasher's racks: from in front of the open door the head camera looks
into the pulled-out rack from three places, 15 cm apart, and robot/vision/racks.py finds the dishes.

Used by unload_full.py --vision. Known beforehand, as on a real robot: the shapes of its dishes, the
shape of the rack, and how far it has pulled the rack out. Not known: which dishes are there, and where.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import unload_onepost as uo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot"))
from vision.aim import box, look_at, nod  # noqa: E402
from vision.camera import Camera  # noqa: E402
from vision.racks import RackFinder, rack_lines  # noqa: E402

al, g, scene = uo.al, uo.g, uo.scene
ASIDE = (0.0, -0.15, 0.15)  # m, where it stands to look
DRIVE_ERROR = 0.003  # m (1 sigma, along x and y): how far off the robot is after each drive, as in seeing.py
HALF = (0.27, 0.27)


class RackEyes:
    def __init__(self, ctrl, seed=0):
        self.ctrl, self.m, self.d = ctrl, ctrl.m, ctrl.d
        self.camera = Camera(self.m, "head_cam", seed=seed)
        self.finder = RackFinder(scene.ITEM_TYPES)
        self.rng = np.random.default_rng(1300 + seed)
        self.lines = {k: rack_lines(self.m, f"{k}_rack") for k in ("lower", "upper")}

    def close(self):
        self.camera.close()

    def _off(self):
        if self.ctrl.belief:  # its wheels' errors and the looks round are simulated instead
            return np.zeros(3)
        return np.r_[self.rng.normal(0, DRIVE_ERROR, 2), 0.0]

    def look(self, upper, known=None, types=None, tipped=False):
        """Dishes in the pulled-out rack, surest first. known: only check on these again.
        tipped: also look for plates leaning on another tine, as after a missed grip."""
        m, d = self.m, self.d
        clear = al.clear_y()
        k = "upper" if upper else "lower"
        b = m.body(f"{k}_rack").id
        frames = []
        for x in sorted(ASIDE, key=lambda x: x * np.sign(d.qpos[m.joint("base_x").qposadr[0]] or 1), reverse=True):
            g.drive_base(self.ctrl, x, clear, np.pi / 2, clear_y=clear, keep_out=al.chassis_blocked)
            px, py, pz = d.xpos[b]
            look_at(self.ctrl, box((px - HALF[0], px + HALF[0]), (py - HALF[1], py + HALF[1]), (pz, pz + 0.2)))
            self.ctrl.run(0.3)
            f = self.camera.see(d)
            frames.append(replace(f, pos=f.pos + self._off()))
        nod(self.ctrl, 0.0)
        types = types or (("bowl", "mug", "glass") if upper else ("dinner_plate", "side_plate"))
        self.frames = frames
        return self.finder.find(frames, (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()), HALF, types, self.lines[k], known=known, tipped=tipped)

    def pose(self, f):
        """Where the dish is, as the robot knows it once it has driven over to take it."""
        return f.pos + self._off(), f.R
