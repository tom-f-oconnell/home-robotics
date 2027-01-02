"""Our own hand (robot/cad/belt_hand): the simulated one works like the stock one for the chores, and agrees with the drawing."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "robot" / "aharobot")]
import variants  # noqa: E402

DATA = json.loads((ROOT / "robot" / "cad" / "belt_hand" / "sim" / "hand.json").read_text())


@pytest.fixture(scope="module")
def robot():
    m = variants.make_spec("tall_onepost", gripper="belt_hand").compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost")
    return m, d


def pad_faces(m, d, side):
    """Places of both pads' gripping faces in the working point's axes."""
    site = d.site(f"{side}_tcp")
    R = site.xmat.reshape(3, 3)
    out = []
    for f in "rl":
        g = m.geom(f"{side}_pad_{f}").id
        mid = R.T @ (d.geom_xpos[g] - np.array(site.xpos))
        half = abs(R.T @ d.geom_xmat[g].reshape(3, 3) @ m.geom_size[g])
        out.append(mid - np.sign(mid[1]) * np.array([0, half[1], 0]))
    return out


@pytest.mark.parametrize("side", "rl")
@pytest.mark.parametrize("opening", [0.005, 0.063])
def test_pads_open_about_the_working_point(robot, side, opening):
    m, d = robot
    d.qpos[m.joint(f"joint_{side}7r").qposadr[0]], d.qpos[m.joint(f"joint_{side}7l").qposadr[0]] = opening, -opening
    mujoco.mj_forward(m, d)
    faces = pad_faces(m, d, side)
    assert np.allclose(sorted(f[1] for f in faces), [-opening, opening], atol=1e-6)
    for f in faces:
        assert abs(f[0]) < 1e-6 and f[2] == pytest.approx(-0.005)          # 30 mm behind the point to 20 mm past it


def test_nothing_of_the_stock_hand_is_left(robot):
    m, _ = robot
    for s in "rl":
        for b in (f"link_{s}6", f"link_{s}7r", f"link_{s}7l"):
            i = m.body(b).id
            names = [m.geom(g).name for g in range(m.body_geomadr[i], m.body_geomadr[i] + m.body_geomnum[i])]
            assert names and all(n.startswith(f"{s}_") for n in names), names
            kg = DATA["bodies"]["body" if b.endswith("6") else "finger"]["kg"]
            assert m.body_mass[i] == pytest.approx(kg)


@pytest.mark.skipif(variants.ROBOTS["tall_onepost"].own, reason="our own robot always has it")
def test_environment_chooses_it_but_a_script_wins(monkeypatch):
    monkeypatch.setenv("HOMEBOT_HAND", "belt_hand")
    assert variants.make_spec("tall_onepost").geom("r_hand_box")
    assert not any(g.name == "r_hand_box" for g in variants.make_spec("tall_onepost", gripper="flat_pads").geoms)


def test_agrees_with_the_shared_sizes():
    sys.path.insert(0, str(ROOT / "robot" / "own"))
    import sizes

    b, f = DATA["bodies"]["body"]["kg"], DATA["bodies"]["finger"]["kg"]
    assert b + 2 * f == pytest.approx(sizes.mass.hand, abs=0.003) and f == pytest.approx(sizes.mass.finger, abs=0.001)
    assert DATA["travel"] * 1000 == sizes.hand.open_each and DATA["tcp"][2] * 1000 == sizes.hand.tcp_z
    assert DATA["roll_axis_x"] * 1000 == sizes.hand.tcp_x and DATA["wrist_face_z"] * 1000 == sizes.wrist.face_z
    lens = DATA["camera"]["lens"]
    assert (sizes.hand.tcp_x - lens[0] * 1000, lens[2] * 1000) == pytest.approx((sizes.hand.camera_x, sizes.hand.camera_z))


def test_parts_fit():
    pytest.importorskip("cad_build")
    from robot.cad.belt_hand import build

    for opening in (0, 126):
        assert not build._one(opening)[0][1]
