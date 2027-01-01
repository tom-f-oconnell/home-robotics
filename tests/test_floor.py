"""Finding loose things on a floor by camera, without knowing their shapes (robot/vision/floor.py)."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "robot"), str(REPO / "robot" / "aharobot"), str(REPO / "sim" / "rooms")]

import items as it  # noqa: E402
from vision.camera import Camera  # noqa: E402
from vision.floor import FloorFinder, Thing, merge, mismatch, tell_apart  # noqa: E402

CATALOGUE = {k: {"size": e["size_m"], **e["looks"]} for k, e in ((k, it.entry(k)) for k in it.ITEMS)}
LIES = {"sock_b": (1.3, 0.3, 0.4), "toy_brick": (1.1, -0.35, 1.0), "sneaker_l": (1.7, 0.0, 2.0), "cat_mouse": (1.5, -0.5, 0.0)}


@pytest.fixture(scope="module")
def seen():
    """A floor with a table on it and four things, looked at from a camera that sits 3 mm and 0.3 degrees off."""
    xml = f"""<mujoco><asset><texture name="t" type="2d" builtin="checker" rgb1="0.72 0.6 0.45" rgb2="0.68 0.57 0.43" width="300" height="300"/>
      <material name="wood" texture="t" texrepeat="6 6"/></asset><visual><headlight ambient="0.4 0.4 0.4" diffuse="0.4 0.4 0.4"/></visual>
      <worldbody><light pos="1 0 3" dir="0 0 -1"/><geom type="plane" size="4 4 0.1" material="wood"/>
      <body name="base_link"><geom type="box" size="0.2 0.2 0.1" pos="-0.5 0 0.1"/></body>
      <body name="table" pos="2.2 0.9 0.2"><geom type="box" size="0.3 0.3 0.2" rgba="0.4 0.25 0.15 1"/></body>
      <camera name="head_cam" pos="0 0 1.5" xyaxes="0 -1 0 0.72 0 0.69" fovy="70"/>
      {"".join(it.ITEMS[k].body(*p) for k, p in LIES.items())}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(200):
        mujoco.mj_step(m, d)
    finder = FloorFinder(m, hide=list(LIES))
    frame = Camera(m, "head_cam", seed=3).see(d)
    yield m, d, finder.look(d, frame, where=lambda q: (q[:, 0] < 2.8) & (np.abs(q[:, 1]) < 1.5)), frame
    finder.close()


def test_finds_what_lies_there_and_nothing_else(seen):
    _, _, things, _ = seen
    assert len(things) == len(LIES)
    for x, y, _ in LIES.values():
        assert min(np.hypot(*(t.center - [x, y])) for t in things) < 0.08  # a sock's own origin is at its end


def test_tells_them_apart(seen):
    _, _, things, _ = seen
    who = tell_apart(things, CATALOGUE)
    for i, (name, _) in who.items():
        near = min(LIES, key=lambda k: np.hypot(*(things[i].center - LIES[k][:2])))
        assert {name, near} <= {"sneaker_l", "sneaker_r"} or name == near
    assert len(who) == len(LIES)


def test_a_thing_in_no_catalogue_stays_unknown():
    green = np.array([20.0, 200.0, 30.0])
    assert min(mismatch((0.5, 0.4, 0.3), green, e) for e in CATALOGUE.values()) > 1


def patch(x, size, dist, cut=False):
    g = np.stack(np.meshgrid(np.arange(0, size, 0.005), np.arange(0, 0.05, 0.005)), -1).reshape(-1, 2) + [x, 0]
    return Thing(np.c_[g, np.full(len(g), 0.02)], 0.0, np.zeros(3), dist, cut)


def test_the_nearest_whole_view_counts():
    out = merge([[patch(0, 0.2, 2.5)], [patch(0, 0.2, 1.5)], [patch(0, 0.1, 1.0, cut=True)], [patch(1.0, 0.1, 1.0)]])
    assert len(out) == 2 and {t.dist for t in out} == {1.5, 1.0}
