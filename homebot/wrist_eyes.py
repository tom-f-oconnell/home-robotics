"""The cameras on the robot's wrists, for skills of a robot that goes by its eyes (homebot/eyes.py).

    calibrate(ctx, "right")          # once per run: the hand looks at its own open fingers
    frame = ctx.world.see("r_wrist_cam")

A wrist camera sits a little differently on the hand than believed (vision.camera.Mounting: 3 mm and 0.3 degrees per axis, 1 sigma,
one draw per run). From 20 cm that puts things 2 to 7 mm off, too much for a can's pull tab. The fingers' shape and opening are
known, so two pictures of them give the camera's real place (vision/fingers.py); what is left is under 0.3 mm. Not in the
simulation: play in the finger joints, bent fingers, lens distortion.

The scene's near clipping plane must be close (<map znear="0.001"/> in a room of 14 m): the fingers start 2 cm from the lens.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np

SIDE = {"right": "r", "left": "l"}


def cam(hand):
    return f"{SIDE[hand]}_wrist_cam"


def in_hand(robot, hand, f):
    """The same picture, with the camera's place in the hand's axes."""
    p, R = robot.tcp_pose(hand)
    return replace(f, pos=R.T @ (f.pos - p), R=R.T @ f.R)


def finger_edges(robot, hand):
    """Edges of both fingers as they are open now, in the hand's axes: points, directions, normals of the two faces."""
    from vision.fingers import mesh_edges

    m, d = robot.m, robot.d
    p, R = robot.tcp_pose(hand)
    out = []
    for e in "lr":
        b = m.body(f"link_{SIDE[hand]}7{e}")
        for g in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]):
            k = int(m.geom_dataid[g])
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:  # what is seen, not what collides
                continue
            V = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            F = m.mesh_face[m.mesh_faceadr[k]: m.mesh_faceadr[k] + m.mesh_facenum[k]]
            out.append(mesh_edges((d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T - p) @ R, F))
    return tuple(np.concatenate(q) for q in zip(*out))


def calibrate(ctx, hand, openings=(0.05, 0.10), least=0.6):
    """Look at the open, empty fingers to learn how the camera sits on the hand. Does nothing if that is known already or
    the robot doesn't go by its eyes. Returns how well the fingers matched (0 to 1); below `least` nothing is changed."""
    w, name = ctx.world, cam(hand)
    if not hasattr(w, "look") or name in w.b.learned:
        return 1.0
    from vision.fingers import calibrate as fit

    frames, edges = [], []
    for o in openings:
        ctx.robot.set_gripper(hand, o)
        frames.append(in_hand(ctx.robot, hand, w.see(name)))
        edges.append(finger_edges(ctx.robot, hand))
    t, turn, score = fit(frames, edges)
    ctx.note("wrist camera", hand=hand, shift_mm=[round(1000 * float(v), 1) for v in t], fingers_match=round(float(score), 2))
    if score > least:
        R = frames[0].R
        w.b.learned[name] = R.T @ t, R.T @ turn  # in the camera's axes, as vision.camera.Camera.see wants it
    return score


def aim_head(world, points, pans=np.radians(np.arange(-90, 91, 6)), tilts=np.radians(np.arange(-50, 46, 5))):
    """Turn the head so that the middle of `points` is as near the middle of its picture as can be. By trying head
    positions on the robot's own model: pan and tilt don't move the picture sideways and up, looking down as steeply as here."""
    from vision.aim import turn_head

    m, d = world.m, world.d
    p = np.asarray(points, float).reshape(-1, 3).mean(0)
    e, c = mujoco.MjData(m), m.camera("head_cam").id
    e.qpos[:] = d.qpos
    at = [m.joint(j).qposadr[0] for j in ("joint_head_pan", "joint_head_tilt")]

    def off(pan, tilt):
        e.qpos[at[0]], e.qpos[at[1]] = pan, tilt
        mujoco.mj_kinematics(m, e)
        mujoco.mj_camlight(m, e)
        v = p - e.cam_xpos[c]
        return float(np.arccos(np.clip(-(e.cam_xmat[c].reshape(3, 3)[:, 2] @ v) / np.linalg.norm(v), -1, 1)) + 0.02 * abs(pan))

    _, pan, tilt = min((off(a, b), a, b) for a in pans for b in tilts)
    turn_head(world.env.robot.ctrl, float(pan), float(tilt))
