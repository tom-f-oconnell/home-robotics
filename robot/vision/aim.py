"""Turning the head so that what is to be looked at is in the picture.

The wide camera assumed at first sees all of it from the usual places. The OAK-D ($HOMEBOT_HEAD=oakd) sees 69 x 55 degrees in
colour, of which about 68 x 48 with depth, so the head has to nod, most of all on the pitch robot, whose camera is 35 cm lower.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np

SEES = np.radians([68.0, 48.0])  # OAK-D, colour and depth together, across and down
TILTS = np.radians(np.arange(-40, 21, 2))  # from the head's usual place, up is negative


def in_view(m, d, points, sees=SEES, cam="head_cam"):
    """Which of the points the head camera sees with depth, as far as its field of view goes (not what hides them)."""
    c = m.camera(cam).id
    q = (np.asarray(points) - d.cam_xpos[c]) @ d.cam_xmat[c].reshape(3, 3)
    z = np.maximum(-q[:, 2], 1e-6)
    return (q[:, 2] < 0) & (np.abs(q[:, 0]) < z * np.tan(sees[0] / 2)) & (np.abs(q[:, 1]) < z * np.tan(sees[1] / 2))


def tilt_for(m, d, points):
    """rad: the turn of joint_head_tilt that has the most of the points in the picture; 0 if that is as good as any, or else the middle one of equals."""
    e = mujoco.MjData(m)
    e.qpos[:] = d.qpos
    j = m.joint("joint_head_tilt").qposadr[0]
    share = []
    for t in TILTS:
        e.qpos[j] = t
        mujoco.mj_kinematics(m, e)
        mujoco.mj_camlight(m, e)
        share.append(in_view(m, e, points).mean())
    best = TILTS[np.array(share) >= max(share) - 1e-3]
    return 0.0 if np.abs(best).min() < 1e-6 else float(np.median(best))


def box(x, y, z, n=8):
    """Points all over a box, for tilt_for. x, y, z: (from, to)."""
    return np.stack(np.meshgrid(np.linspace(*x, n), np.linspace(*y, n), np.linspace(*z, 2)), -1).reshape(-1, 3)


def turn_head(ctrl, pan, tilt):
    """Turn joint_head_pan (rad, the robot's right is positive) and joint_head_tilt (up is negative) from their usual place, and wait."""
    acts = ctrl.d.actuator("head_pan"), ctrl.d.actuator("head_tilt")
    if max(abs(a.ctrl[0] - q) for a, q in zip(acts, (pan, tilt))) < 1e-3:
        return
    for a, q in zip(acts, (pan, tilt)):
        a.ctrl[0] = q
    for _ in range(int(0.8 / ctrl.m.opt.timestep)):
        ctrl.step()


def nod(ctrl, tilt):
    """turn_head, up and down only. None: nothing to do."""
    if tilt is not None:
        turn_head(ctrl, 0.0, tilt)


def look_at(ctrl, points):
    """Nod so that the points are in the picture. Nothing with the wide camera. Call nod(ctrl, 0) after the picture."""
    if os.environ.get("HOMEBOT_HEAD") == "oakd":
        nod(ctrl, tilt_for(ctrl.m, ctrl.d, points))
