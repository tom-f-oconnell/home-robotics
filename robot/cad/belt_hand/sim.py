"""Puts the belt hand on a simulated robot, from sim/hand.json. Needs MuJoCo and numpy, but no CAD.

    put_on(spec, "r", hand="link_r6", fingers=("link_r7r", "link_r7l"), to_hand=..., friction=...)

The bodies, joints, actuators, sites and cameras stay as they are; only shapes, weights and travel change. `frame` says where the hand's own
axes (hand.py) lie in the hand body's.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

FOLDER = Path(__file__).resolve().parent / "sim"
ORANGE, BLUE, WHITE = [0.93, 0.55, 0.2, 1], [0.25, 0.5, 0.75, 1], [0.86, 0.86, 0.82, 1]
HALF_TURN = np.diag([-1.0, -1.0, 1.0])


@lru_cache
def data() -> dict:
    return json.loads((FOLDER / "hand.json").read_text())


@lru_cache
def _stl(name):
    rec = np.frombuffer((FOLDER / f"{name}.stl").read_bytes(), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], offset=84)
    v, f = np.unique(rec["v"].reshape(-1, 3), axis=0, return_inverse=True)
    return v.astype(float) / 1000, f.reshape(-1, 3)


def _rotation(quat):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    return R.reshape(3, 3)


def _mesh(spec, body, name, points, faces=None, **look):
    mesh, g = spec.add_mesh(), body.add_geom()
    mesh.name, mesh.uservert = name, np.asarray(points, float).ravel().tolist()
    if faces is not None:
        mesh.userface = np.asarray(faces).ravel().tolist()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    g.name, g.type, g.meshname = name, mujoco.mjtGeom.mjGEOM_MESH, name
    for k, v in look.items():
        setattr(g, k, v)
    return g


def _weight(body, what, R, t):
    w = data()["bodies"][what]
    body.mass = w["kg"]
    body.ipos = R @ np.array(w["centre"]) + t
    full = R @ np.array(w["inertia"]) @ R.T
    body.fullinertia = [full[0, 0], full[1, 1], full[2, 2], full[0, 1], full[0, 2], full[1, 2]]
    body.iquat, body.inertia = [1, 0, 0, 0], [0, 0, 0]
    body.explicitinertial = True


def put_on(spec, side, hand, fingers, frame, friction=(1.5, 0.02, 0.001)):
    """side: "r" or "l", which the shapes' names start with. fingers: the bodies of the one that opens towards the hand's +y, and of the other.
    frame: (R, t), the hand's axes in the hand body's: p_body = R p + t. Each finger's joint has to be at zero when the hand is closed."""
    R, t = np.asarray(frame[0], float), np.asarray(frame[1], float)
    q = data()
    bodies = [spec.body(b) for b in (hand, *fingers)]
    for b in bodies:
        for g in list(b.geoms):
            spec.delete(g)
    rubber = dict(friction=list(friction), condim=4, priority=1, solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    b = bodies[0]
    _weight(b, "body", R, t)
    for name, pts in q["bodies"]["body"]["shapes"].items():
        _mesh(spec, b, f"{side}_hand_{name}", np.array(pts) @ R.T + t, group=3, rgba=ORANGE)
    v, f = _stl("body")
    _mesh(spec, b, f"{side}_hand_look", v @ R.T + t, f, group=2, contype=0, conaffinity=0, rgba=ORANGE, mass=0)
    for b, key, turn in zip(bodies[1:], "rl", (np.eye(3), HALF_TURN)):
        Rb, tb = _rotation(b.quat), np.asarray(b.pos, float)        # the finger's axes in the hand body's
        Rf, tf = Rb.T @ R @ turn, Rb.T @ (t - tb)
        _weight(b, "finger", Rf, tf)
        for name, pts in q["bodies"]["finger"]["shapes"].items():
            _mesh(spec, b, f"{side}_{name}_{key}", np.array(pts) @ Rf.T + tf, group=3, rgba=BLUE, **rubber)
        g, p = b.add_geom(), q["pad"]
        g.name, g.type, g.rgba, g.group = f"{side}_pad_{key}", mujoco.mjtGeom.mjGEOM_BOX, WHITE, 3
        g.size = np.abs(Rf @ np.array(p["half"]))
        g.pos = Rf @ np.array(p["middle"]) + tf
        for k, val in rubber.items():
            setattr(g, k, val)
        for what, colour in (("finger", BLUE), ("pad", WHITE)):
            v, f = _stl(what)
            _mesh(spec, b, f"{side}_{what}_look_{key}", v @ Rf.T + tf, f, group=2, contype=0, conaffinity=0, rgba=colour, mass=0)
