"""Finding cutlery that stands leaning, from three pictures (robot/vision/leaning.py). No downloads:
only the edge fitting is tested, not the outlines SlimSAM adds."""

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

from dish_unloading.items import CUTLERY, ITEM_TYPES, item_xml  # noqa: E402
from vision.camera import Frame  # noqa: E402
from vision.leaning import LeaningFinder, assign  # noqa: E402

DIMS = {t: ITEM_TYPES[t].dims for t in CUTLERY}


def look(kind, tilt, yaw, up=1):
    """Three pictures of one piece standing on the floor, `up`: 1 head up, -1 handle up."""
    a, y = np.radians(tilt), np.radians(yaw)
    axis = np.array([np.sin(a) * np.cos(y), np.sin(a) * np.sin(y), np.cos(a)])
    x = up * axis
    side = np.array([-np.sin(y), np.cos(y), 0.0])
    R = np.stack([x, side, np.cross(x, side)], 1)
    pos = axis * DIMS[kind][0] / 2 + [0, 0, 0.01]
    xml = f"""<mujoco><default><default class="item"><geom rgba="0.8 0.8 0.8 1"/></default></default><visual><global offwidth="1280" offheight="720"/></visual><worldbody>
      <light pos="0.5 0.3 2" dir="-0.2 -0.1 -1" diffuse="0.8 0.8 0.8"/>
      <geom type="plane" size="1 1 0.1" rgba="0.25 0.25 0.3 1"/><camera name="c" fovy="60"/>
      {item_xml("it", kind, pos, (1, 0, 0, 0))}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    d.qpos[:7] = np.r_[pos, q]
    r, frames = mujoco.Renderer(m, 720, 1280), []
    for eye in ((0.1, -0.05, 0.5), (-0.05, 0.1, 0.5), (-0.08, -0.08, 0.5)):
        eye = np.array(eye)
        z = eye - [0, 0, 0.1]
        z = z / np.linalg.norm(z)
        cx = np.cross([0, 1.0, 0], z)
        cx /= np.linalg.norm(cx)
        Rc = np.stack([cx, np.cross(z, cx), z], 1)
        mujoco.mju_mat2Quat(q, Rc.ravel())
        m.cam_pos[0], m.cam_quat[0] = eye, q
        mujoco.mj_forward(m, d)
        r.update_scene(d, "c")
        frames.append(Frame(r.render().copy(), np.zeros((720, 1280)), 360 / np.tan(np.radians(30)), eye, Rc * [1, -1, -1]))
    r.close()
    return frames, pos, R


@pytest.mark.parametrize("kind, up", [("fork", -1), ("spoon", 1), ("table_knife", -1), ("teaspoon", -1)])
def test_finds_a_leaning_piece(kind, up):
    frames, pos, R = look(kind, 30, 40, up)
    on_floor = lambda low, axis: (low[:, 2] > 0) & (low[:, 2] < 0.03)  # noqa: E731
    best = LeaningFinder(DIMS).find(frames, (-0.2, -0.2, 0), (0.2, 0.2, 0.25), n=20, min_score=0.4, stands=on_floor)[0]
    assert best.type == kind
    assert np.linalg.norm(best.pos - pos) < 0.004
    assert best.R[:, 0] @ R[:, 0] > 0.998  # the right end up


@pytest.mark.parametrize("kind, up, slid", [("fork", -1, (0.012, 0.008)), ("teaspoon", -1, (-0.01, 0.012))])
def test_second_look_follows_a_piece_that_slid(kind, up, slid):
    frames, pos, R = look(kind, 30, 40, up)
    on_floor = lambda low, axis: (low[:, 2] > 0) & (low[:, 2] < 0.03)  # noqa: E731
    finder = LeaningFinder(DIMS)
    first = finder.find(frames, (-0.2, -0.2, 0), (0.2, 0.2, 0.25), n=20, min_score=0.4, stands=on_floor)[0]
    first.pos = pos + [*slid, 0]  # where it was before it slid
    first.R = R.copy()
    again = finder.again(frames, first, stands=on_floor)
    assert again is not None and again.type == kind
    assert np.linalg.norm(again.pos - pos) < 0.005
    assert again.R[:, 0] @ R[:, 0] > 0.998
    first.pos = pos + [0.8, 0, 0]  # out of the picture
    assert finder.again(frames, first) is None


def test_each_kind_gets_one_slot():
    class F:
        def __init__(self, s):
            self.sure = s

    finds = [{"fork": F(1.5), "spoon": F(1.4)}, {"fork": F(1.45)}, {}]
    assert {t: k for t, (k, _) in assign(finds).items()} == {"fork": 1, "spoon": 0}
