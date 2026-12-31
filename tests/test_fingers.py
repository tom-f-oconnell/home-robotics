"""The wrist camera finding its own place on the hand, and naming the cutlery in the fingers
(robot/vision/fingers.py). Drawn with MuJoCo: two plain fingers, one piece, a tiled floor behind."""

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot"), str(ROOT / "sim/dish_unloading")]

from dish_unloading.items import CUTLERY, ITEM_TYPES, item_xml  # noqa: E402
from vision.camera import Frame  # noqa: E402
from vision.fingers import HeldFinder, calibrate, mesh_edges, moved  # noqa: E402

DIMS = {t: ITEM_TYPES[t].dims for t in CUTLERY}
BOX = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
SIDES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
HALF = np.array([0.008, 0.006, 0.03])  # a finger
EYE = np.array([0.04, 0.0, -0.07])
Z = np.array([-0.5, 0.0, 0.866])  # where it looks: out of the hand
CAM = np.stack([[0, 1.0, 0], np.cross(Z, [0, 1.0, 0]), Z], 1)


def fingers(gap):
    return [(BOX * HALF + [0, s * (gap / 2 + HALF[1]), -0.022], SIDES) for s in (1, -1)]


def pictures(gap, kind=None, pos=None, R=None):
    """In the hand's axes, so the floor moves instead of the hand."""
    piece = item_xml("it", kind, (0, 0, 0), (1, 0, 0, 0)) if kind else ""
    bars = "".join(f'<geom type="box" size="{HALF[0]} {HALF[1]} {HALF[2]}" pos="0 {s * (gap / 2 + HALF[1])} -0.022" rgba="0.45 0.45 0.45 1"/>' for s in (1, -1))
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><default><default class="item"><geom rgba="0.8 0.8 0.8 1"/></default></default>
      <visual><global offwidth="1920" offheight="1080"/><map znear="0.002"/></visual>
      <asset><texture name="t" type="2d" builtin="checker" rgb1="0.35 0.3 0.25" rgb2="0.2 0.22 0.25" width="64" height="64"/>
      <material name="t" texture="t" texrepeat="9 9"/></asset><worldbody>
      <light pos="0.3 0.4 -1" dir="-0.2 -0.3 1" diffuse="0.8 0.8 0.8"/><camera name="c" fovy="75"/>
      <body name="floor" mocap="true"><geom type="box" size="2 2 0.01" material="t"/></body>{bars}{piece}</worldbody></mujoco>""")
    d = mujoco.MjData(m)
    q = np.zeros(4)
    if kind:
        mujoco.mju_mat2Quat(q, R.ravel())
        d.qpos[:7] = np.r_[pos, q]
    mujoco.mju_mat2Quat(q, (CAM * [1, -1, -1]).ravel())
    m.cam_pos[0], m.cam_quat[0] = EYE, q
    r, out = mujoco.Renderer(m, 1080, 1920), []
    for x, y, z in ((0, 0, 0.8), (0.05, 0.03, 0.86), (-0.04, 0.06, 0.83)):
        d.mocap_pos[0] = x, y, z
        mujoco.mj_forward(m, d)
        r.update_scene(d, "c")
        out.append(Frame(r.render().copy(), np.zeros((1080, 1920)), 540 / np.tan(np.radians(37.5)), EYE.copy(), CAM.copy()))
    r.close()
    return out


def test_camera_finds_its_place_by_looking_at_the_fingers():
    frame = pictures(0.05)[0]
    wrong = replace(frame, pos=frame.pos + [0.003, -0.004, 0.002])
    e = [mesh_edges(V, F) for V, F in fingers(0.05)]
    t, w, s = calibrate([wrong], [tuple(np.concatenate(q) for q in zip(*e))])
    right = moved(wrong, t, w)
    at = np.array([[0, 0, 0.0], [0, 0, 0.08]])
    assert np.linalg.norm(wrong.project(at) - frame.project(at), axis=1).min() > 15  # px
    assert np.linalg.norm(right.project(at) - frame.project(at), axis=1).max() < 3
    assert s > 0.4  # some edges of these plain fingers hide behind them; the real shape gives 0.75 or more


@pytest.mark.parametrize("kind, end", [("fork", 1), ("spoon", 1), ("table_knife", -1), ("teaspoon", 1)])
def test_names_what_it_holds(kind, end):
    """end: 1 held by the handle, -1 by the head; pinched by its two edges, leaning 20 degrees."""
    finder, up = HeldFinder(DIMS), 0.035
    pos, R = finder.pose(kind, (np.radians(20), up, 0.0, 0.0, 0.0), end)
    gap = finder.width(kind, pos, R)
    finder.look(pictures(gap, kind, pos, R), [V[t] for V, F in fingers(gap) for t in F])
    got = finder.find(up + 0.004, gap)
    assert got[0].type == kind
    assert np.linalg.norm(got[0].pos - pos) < 0.012
