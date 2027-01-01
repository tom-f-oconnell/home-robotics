"""The detergent chore's eyes: jug and cup found by the head camera although they stand elsewhere than on the robot's map."""
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "detergent"))
pytest.importorskip("cv2")
import dose  # noqa: E402
import eyes  # noqa: E402


@pytest.mark.parametrize("robot", ["tall_onepost_tray", "pitch_onepost_tray"])
def test_finds_jug_and_cup(robot):
    r = dose.Run(dict(robot=robot, washer="front", tap_h=1.0, holder=False, eyes=True, seed=3))
    b = r.b
    r.c.run(0.3)
    assert np.hypot(*b.off()[:2]) + np.hypot(*b.off_body("jug")[:2]) > 0.01
    r.look.here()
    assert r.look.find("jug", eyes.JUG)
    r.see_cup(r.spot()[0])
    assert np.hypot(*b.off()[:2]) < 0.012
    real = eyes.belief.move(b.E, b.d.body("cup").xpos)  # where the cup is, seen from where the robot thinks it stands
    assert np.linalg.norm((r.seen - real)[:2]) < 0.008
    assert np.hypot(*b.miss("jug")[:2]) < 0.008


def test_told_where_things_are_nothing_is_looked_for():
    r = dose.Run(dict(robot="tall_onepost_tray", washer="top", tap_h=1.0, holder=False))
    assert r.b is None and np.allclose(r.cup_pose()[0], r.d.body("cup").xpos)
    assert np.allclose(r.spot()[0], [0, dose.CUP_Y, 1.0]) and np.allclose(r.aim, r.aim_)
