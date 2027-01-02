"""The chosen post under the left arm (robot/cad/arm_post.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot.cad import arm_post as p  # noqa: E402


def test_tube_formulas():
    assert p.tube(40, 3)[0] == pytest.approx(10.2, abs=0.1)
    assert p.tube(40, 3)[1] == pytest.approx(15.2, abs=0.1)  # a grid solution of the same tube gave 15.8


def test_chosen_post_is_strong_and_stiff():
    n = p.numbers("square tube, 1-3/4 x 1/8 in", *p.load())
    assert n["crash stress"] * 5 < n["yield"]
    assert n["sway Hz"] > 10


def test_two_tubes_for_the_sensor_mount_are_strong_and_stiff():
    n = p.numbers("two square tubes, 1 x 1/8 in", *p.load())
    assert n["crash stress"] * 4 < n["yield"]
    assert n["sway Hz"] > 7


def test_arm_sensors_move_the_arms_outwards_and_keep_them_clear():
    import mujoco
    if p.variants.ROBOTS["tall_onepost"].own:
        pytest.skip("our own arms always have them")
    at, hits, kg = {}, {}, {}
    for on in (False, True):
        m = p.variants.make_spec("tall_onepost", cover=False, arm_sensors=on).compile()
        d = mujoco.MjData(m)
        pairs = set()
        for lift in (0.0, 0.6, 1.0):
            p.variants.set_home(m, d, "tall_onepost", lift=lift)
            pairs |= {tuple(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name))) for c in d.contact[:d.ncon] if c.dist < 0}
        at[on], hits[on], kg[on] = [d.body(f"link_{s}1").xpos.copy() for s in "rl"], pairs, m.body_subtreemass[0]
    assert at[True][0] - at[False][0] == pytest.approx([0, -0.0199, 0], abs=1e-4)
    assert at[True][1] - at[False][1] == pytest.approx([0, 0.0153, 0], abs=1e-4)
    assert hits[True] <= hits[False]
    assert kg[True] - kg[False] == pytest.approx(0.6, abs=0.05)


def test_arm_sensor_stops_protect_the_cells_without_rubbing():
    pytest.importorskip("build123d")
    from robot.cad import arm_sensor_stops as s
    for case in s.FREE.values():
        assert not s.worst("right", case)["touches"]
    for case in s.HOLD.values():
        got = s.worst("right", case)
        assert got["cell share of rating"] < 1.2 and got["bolt MPa"] < 320
    assert s.worst("left", ([0, 0, 0], s.POST_TILT, 0))["bolt MPa"] < 320
