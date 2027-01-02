"""Print bed scene + AhaRobot, ready for skills."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

from . import scene

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from homebot.robot import AhaRobotSim, attach_aharobot, set_home  # noqa: E402

class PrintBedEnv:
    def __init__(self, seed: int | None = 0, on_step=None, vary: bool = True, robot: str | None = None):
        """robot: a name from robot/aharobot/variants.py (default: $HOMEBOT_ROBOT, else "stock")."""
        self.robot_name = robot = robot or os.environ.get("HOMEBOT_ROBOT") or "stock"
        self.seed = seed
        self.layout = lay = scene.layout(seed, vary)
        self.model = attach_aharobot(scene.build_mjcf(lay), robot=robot)
        self.data = mujoco.MjData(self.model)
        set_home(self.model, self.data, lay.start_base, robot)
        self.data.ctrl[self.model.actuator("magnet").id] = 1.0
        self.hooks = []  # per-step callbacks (bond breaking, dirt, recorder)
        self._user_step = on_step
        self.robot = AhaRobotSim(self.model, self.data, on_step=self._on_step,
                                 keep_out=lambda x, y, yaw: scene.chassis_blocked(lay, x, y, yaw))
        self.dirty = np.ones(len(lay.dirt), bool)
        self.bond_broken_at = None
        self.robot.wait(0.3)

    # every physics step
    def _on_step(self, m, d):
        if self.bond_broken_at is None:
            flex = np.degrees(d.qpos[m.joint("sheet_flex").qposadr[0]])
            if abs(flex) > scene.BOND_BREAK_DEG:
                for i in range(len(self.layout.prints)):
                    d.eq_active[m.equality(f"bond{i}").id] = 0
                self.bond_broken_at = float(d.time)
        self._update_magnet()
        self._update_dirt()
        for h in self.hooks:
            h(m, d)
        if self._user_step:
            self._user_step(m, d)

    def _update_magnet(self):
        """MuJoCo's adhesion pulls with all its force as long as anything touches, so a sheet peeled up by
        12 degrees was still held by its back edge with 30 N. Here the pull is the mean over the sheet of
        exp(-gap / MAGNET_REACH): all of it lying flat, about 6% at 12 degrees."""
        m, d = self.model, self.data
        if not hasattr(self, "_mag"):
            g = np.linspace(-0.5, 0.5, 21)
            x, y = np.meshgrid(g[g < 0] * scene.SHEET_W, g * scene.SHEET_D)
            left = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
            self._mag = (m.actuator("magnet").id, [(m.body("sheet_l").id, left), (m.body("sheet_r").id, left * [-1, 1, 1])])
        a, halves = self._mag
        seat = self.layout.seat_pose()[0][2]
        gaps = np.concatenate([d.xpos[b][2] + pts @ d.xmat[b][6:9] - seat for b, pts in halves])
        d.ctrl[a] = float(np.exp(-np.maximum(gaps - 0.0005, 0.0) / scene.MAGNET_REACH).mean())  # it rests 0.4 mm up

    def _update_dirt(self):
        m, d = self.model, self.data
        pad = m.geom("wipe_pad").id
        sheet = {m.body("sheet_l").id, m.body("sheet_r").id}
        force = 0.0
        f6 = np.zeros(6)
        for i, c in enumerate(d.contact[: d.ncon]):
            if pad in (c.geom1, c.geom2) and ({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} & sheet):
                mujoco.mj_contactForce(m, d, i, f6)
                force += abs(f6[0])
        if force < scene.WIPE_FORCE_N:
            return
        # spots under the pad footprint (pad frame), dirt in sheet_l frame
        sp, sR = d.xpos[m.body("sheet_l").id], d.xmat[m.body("sheet_l").id].reshape(3, 3)
        pp, pR = d.geom_xpos[pad], d.geom_xmat[pad].reshape(3, 3)
        hx, hy = m.geom_size[pad][:2]
        world = sp + (np.c_[self.layout.dirt, np.zeros(len(self.layout.dirt))] @ sR.T)
        local = (world - pp) @ pR
        under = (np.abs(local[:, 0]) < hx) & (np.abs(local[:, 1]) < hy)
        self.dirty &= ~under

    # ---------------------------------------------------------------- ground truth
    def body_pose(self, name):
        b = self.model.body(name).id
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def set_gantry_z(self, z):
        self.data.mocap_pos[self.model.body("gantry").mocapid[0]][2] = z
