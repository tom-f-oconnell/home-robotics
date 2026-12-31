"""Finding dishes in a dishwasher rack from three pictures (robot/vision/racks.py). No downloads."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot"), str(ROOT / "sim/dish_unloading")]

from dish_unloading.items import ITEM_TYPES, item_xml  # noqa: E402
from vision.camera import Frame  # noqa: E402
from vision.racks import RackFinder, rack_lines  # noqa: E402

RACK = np.array([0.0, 0.0, 0.2])
W, H, F = 1280, 960, 800.0
OFF, TURN = np.array([0.004, -0.003, 0.002]), np.array([0.006, -0.005, 0.0])  # the camera's mounting error


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def look(dishes, lean=0.0):
    """Three pictures from the front of a wire rack holding `dishes` = [(type, x, y, handle's way)], the first leaning."""
    finder = RackFinder(ITEM_TYPES)
    wires = "".join(f'<geom type="capsule" fromto="{a} {b} {z} {c} {e} {z}" size="0.002" rgba="0.6 0.62 0.68 1"/>'
                    for k in np.linspace(-0.25, 0.25, 11) for z in (0.0,) for a, b, c, e in ((k, -0.25, k, 0.25), (-0.25, k, 0.25, k)))
    wires += "".join(f'<geom type="capsule" fromto="{a} {b} 0.1 {c} {e} 0.1" size="0.002" rgba="0.6 0.62 0.68 1"/>'
                     for a, b, c, e in ((-0.25, -0.25, 0.25, -0.25), (0.25, -0.25, 0.25, 0.25), (0.25, 0.25, -0.25, 0.25), (-0.25, 0.25, -0.25, -0.25)))
    true, items = [], ""
    for i, (t, x, y, turn) in enumerate(dishes):
        p, R = finder.stand(t, x, y, lean if i == 0 else 0.0, turn)
        true.append((t, p + RACK, R))
        items += item_xml(f"i{i}", t, p + RACK, quat(R))
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><default><default class="item"><geom rgba="0.8 0.8 0.8 1"/></default></default>
      <visual><global offwidth="{W}" offheight="{H}"/></visual><worldbody>
      <light pos="0.4 -0.6 2.2" dir="-0.2 0.3 -1" diffuse="0.7 0.7 0.7"/>
      <geom type="plane" size="2 2 0.1" rgba="0.35 0.33 0.3 1"/><camera name="c" fovy="{np.degrees(2 * np.arctan(H / 2 / F))}"/>
      <body name="rack" pos="0 0 0.2">{wires}</body>{items}</worldbody></mujoco>""")
    d = mujoco.MjData(m)
    r, frames = mujoco.Renderer(m, H, W), []
    for x in (0.0, -0.15, 0.15):
        eye = np.array([x, -0.75, 1.25])
        z = eye - [x, -0.05, 0.25]
        z /= np.linalg.norm(z)
        Rc = np.stack([[1.0, 0, 0], np.cross(z, [1.0, 0, 0]), z], 1)
        m.cam_pos[0], m.cam_quat[0] = eye, quat(Rc)
        mujoco.mj_forward(m, d)
        r.update_scene(d, "c")
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, "c")
        depth = r.render().copy()
        r.disable_depth_rendering()
        Rf = Rc * [1, -1, -1]
        a = np.linalg.norm(TURN)
        dR = np.zeros(9)
        mujoco.mju_axisAngle2Quat(q := np.zeros(4), TURN / a, a)
        mujoco.mju_quat2Mat(dR, q)
        frames.append(Frame(rgb, depth, F, eye + Rf @ OFF, Rf @ dR.reshape(3, 3)))
    r.close()
    return finder, frames, rack_lines(m, "rack"), true


def match(found, true, tol):
    assert sorted(f.type for f in found) == sorted(t[0] for t in true)
    for t, p, R in true:
        f = min((f for f in found if f.type == t), key=lambda f: np.linalg.norm(f.pos - p))
        assert np.all(np.abs(f.pos - p) < tol), (t, f.pos - p)
        yield f, R


def test_finds_plates_despite_the_cameras_mounting_error():
    finder, frames, lines, true = look([("dinner_plate", -0.10, 0.0, 0), ("dinner_plate", 0.0, 0.0, 0), ("side_plate", 0.15, -0.05, 0)])
    found = finder.find(frames, (RACK, np.eye(3)), (0.25, 0.25), ("dinner_plate", "side_plate"), lines)
    assert len(list(match(found, true, (0.004, 0.012, 0.006)))) == 3
    assert np.allclose(finder.fix[3:5], -TURN[:2], atol=0.004)
    again = finder.find(frames, (RACK, np.eye(3)), (0.25, 0.25), lines=lines, known=found)
    assert len(list(match(again, true, (0.004, 0.012, 0.006)))) == 3


def test_finds_a_plate_tipped_onto_another_tine():
    finder, frames, lines, true = look([("side_plate", 0.05, 0.0, 0), ("side_plate", -0.08, 0.0, 0)], lean=0.2)
    found = finder.find(frames, (RACK, np.eye(3)), (0.25, 0.25), ("side_plate",), lines, tipped=True)
    for f, R in match(found, true, (0.005, 0.012, 0.006)):
        assert abs(f.R[:, 2] @ R[:, 2]) > 0.998
    again = finder.find(frames, (RACK, np.eye(3)), (0.25, 0.25), lines=lines, known=found)  # a leaning one is followed too
    assert len(list(match(again, true, (0.005, 0.012, 0.006)))) == 2


def test_finds_cups_and_which_way_a_handle_points():
    finder, frames, lines, true = look([("mug", -0.12, 0.05, 0.0), ("bowl", 0.10, -0.10, 0.0)])
    found = finder.find(frames, (RACK, np.eye(3)), (0.25, 0.25), ("bowl", "mug"), lines)
    for f, R in match(found, true, 0.007):
        if f.type == "mug":
            assert f.R[:, 0] @ R[:, 0] > 0.95


@pytest.mark.parametrize("types", [("dinner_plate", "side_plate"), ("bowl", "mug", "glass"), ("chef_knife",)])
def test_an_empty_rack_holds_nothing(types):
    finder, frames, lines, _ = look([])
    assert finder.find(frames, (RACK, np.eye(3)), (0.25, 0.25), types, lines) == []


@pytest.mark.parametrize("turn", [0.1, 1.2])
def test_finds_the_chef_knife(turn):
    finder, frames, lines, true = look([("chef_knife", 0.0, 0.03, turn)])
    found = finder.find(frames, (RACK, np.eye(3)), (0.25, 0.25), ("chef_knife",), lines)
    (f, R), = match(found[:1], true, 0.008)
    assert f.R[:, 0] @ R[:, 0] > 0.98
