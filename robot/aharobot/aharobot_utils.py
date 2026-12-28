"""Helpers for the simulated AhaRobot in MuJoCo: names, base driving, and a simple
scripted controller (damped least-squares IK on the TCP sites) for demos and tests.

This is not a policy. It is enough to script pick-and-place for checking scenes and to
generate rough demonstrations.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
ROBOT_XML = MODEL_DIR / "aharobot.xml"
SCENE_XML = MODEL_DIR / "scene.xml"

ARM_JOINTS = {s: [f"joint_{s}{k}" for k in "123456"] for s in "rl"}  # lift + 5 arm joints
ARM_ACTUATORS = {s: [f"{s}{k}" for k in "123456"] for s in "rl"}
GRIPPER = {s: f"{s}_gripper" for s in "rl"}
GRIPPER_OPEN = 0.06  # metres per finger; 120 mm max opening (paper, Table II)
CAMERAS = ("head_cam", "r_wrist_cam", "l_wrist_cam")  # real robot: 640x360 @ 30 Hz


def base_velocity_ctrl(d: mujoco.MjData, m: mujoco.MjModel, forward: float, yaw_rate: float) -> np.ndarray:
    """Differential-drive command -> the planar base's world-frame velocity actuators.

    The sim base can slide sideways but the real one cannot, so policies should only use
    this (forward speed in m/s, yaw rate in rad/s).
    """
    yaw = d.qpos[m.joint("base_yaw").qposadr[0]]
    return np.array([forward * np.cos(yaw), forward * np.sin(yaw), yaw_rate])


class Controller:
    """Scripted joint-space interpolation with IK targets for the TCP sites."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, on_step=None):
        self.m, self.d = m, d
        self.on_step = on_step
        self.jids = {s: [m.joint(j).id for j in ARM_JOINTS[s]] for s in "rl"}
        self.qadr = {s: [m.jnt_qposadr[j] for j in self.jids[s]] for s in "rl"}
        self.dadr = {s: [m.jnt_dofadr[j] for j in self.jids[s]] for s in "rl"}
        self.aids = {s: [m.actuator(a).id for a in ARM_ACTUATORS[s]] for s in "rl"}
        # hold whatever pose we start in
        for s in "rl":
            for a, q in zip(self.aids[s], self.qadr[s]):
                d.ctrl[a] = d.qpos[q]

    def set(self, actuator: str, value: float):
        self.d.ctrl[self.m.actuator(actuator).id] = value

    def run(self, seconds: float):
        for _ in range(int(seconds / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
            if self.on_step:
                self.on_step(self.m, self.d)

    def ik(self, side: str, pos, down: bool = False, iters: int = 200, tol: float = 2e-3) -> np.ndarray:
        """Joint targets putting `{side}_tcp` at `pos` (and pointing down if `down`).

        Starts from the current pose; if that lands in a local minimum (more than `tol`
        metres off), retries from a few elbow-up/down seeds and keeps the best.
        """
        return self._ik_search(side, pos, None, iters, tol, down=down)[0]

    def ik_pose(self, side: str, pos, R, iters: int = 300, tol: float = 2e-3):
        """Joint targets putting `{side}_tcp` at `pos` with orientation `R` (3x3, columns
        are the TCP x/y/z axes in world: z = approach, y = finger opening direction).

        Returns (q, err) where err = position error (m) + 0.05 * orientation error (rad-ish).
        """
        return self._ik_search(side, pos, np.asarray(R, float), iters, tol)

    def _ik_search(self, side, pos, R, iters, tol, down=False):
        best = None
        rng = np.random.default_rng(0)
        seeds = [None] + [rng.uniform(-1, 1, 5) for _ in range(8)]
        for seed in seeds:
            q, err = self._ik_once(side, pos, down, iters, seed, R)
            if best is None or err < best[1]:
                best = (q, err)
            if err < tol:
                break
        return best

    def _ik_once(self, side, pos, down, iters, seed, R=None):
        m = self.m
        d2 = mujoco.MjData(m)
        d2.qpos[:] = self.d.qpos
        if seed is not None:
            adr = self.qadr[side][1:]
            lo = m.jnt_range[self.jids[side][1:], 0]
            hi = m.jnt_range[self.jids[side][1:], 1]
            d2.qpos[adr] = np.clip(d2.qpos[adr] + seed * 0.5 * (hi - lo), lo, hi)
        site = m.site(f"{side}_tcp").id
        jac_p = np.zeros((3, m.nv))
        jac_r = np.zeros((3, m.nv))
        cols = self.dadr[side]
        lo = m.jnt_range[self.jids[side], 0]
        hi = m.jnt_range[self.jids[side], 1]
        for _ in range(iters):
            mujoco.mj_kinematics(m, d2)
            mujoco.mj_comPos(m, d2)
            err = np.asarray(pos) - d2.site_xpos[site]
            rows = [err]
            mujoco.mj_jacSite(m, d2, jac_p, jac_r, site)
            jacs = [jac_p[:, cols]]
            if R is not None:
                Rc = d2.site_xmat[site].reshape(3, 3)
                rows.append(0.3 * 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3)))
                jacs.append(0.3 * jac_r[:, cols])
            elif down:
                z = d2.site_xmat[site].reshape(3, 3)[:, 2]
                rows.append(0.3 * np.cross(z, [0, 0, -1.0]))
                jacs.append(0.3 * jac_r[:, cols])
            e = np.concatenate(rows)
            if np.linalg.norm(e) < 1e-4:
                break
            J = np.vstack(jacs)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(J.shape[0]), e)
            q = d2.qpos[self.qadr[side]] + np.clip(dq, -0.2, 0.2)
            d2.qpos[self.qadr[side]] = np.clip(q, lo, hi)
        mujoco.mj_kinematics(m, d2)
        err = np.linalg.norm(np.asarray(pos) - d2.site_xpos[site])
        if R is not None:
            Rc = d2.site_xmat[site].reshape(3, 3)
            err += 0.05 * np.linalg.norm(0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3)))
        elif down:
            err += 0.05 * np.linalg.norm(np.cross(d2.site_xmat[site].reshape(3, 3)[:, 2], [0, 0, -1.0]))
        return d2.qpos[self.qadr[side]].copy(), err

    def move_joints(self, side: str, q_target, seconds: float):
        q0 = np.array([self.d.ctrl[a] for a in self.aids[side]])
        n = max(1, int(seconds / self.m.opt.timestep))
        for i in range(n):
            a = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)  # smooth start/stop
            for aid, v in zip(self.aids[side], q0 + a * (np.asarray(q_target) - q0)):
                self.d.ctrl[aid] = v
            mujoco.mj_step(self.m, self.d)
            if self.on_step:
                self.on_step(self.m, self.d)

    def move_tcp(self, side: str, pos, down: bool = False, seconds: float = 1.5):
        self.move_joints(side, self.ik(side, pos, down=down), seconds)
