"""Both fingers open away from the middle in the base planner's scratch copy: with the left one on the
wrong side, a finger standing on the cutlery basket's wall was not noticed."""

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot" / "aharobot"))
import grasping as g  # noqa: E402
import variants  # noqa: E402


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
@pytest.mark.parametrize("side", ["l", "r"])
def test_fingers_open_apart(robot, side):
    m = variants.make_spec(robot).compile()
    d = mujoco.MjData(m)
    gap = []
    for opening in (0.01, 0.04):
        g.open_fingers(m, d, side, opening)
        mujoco.mj_forward(m, d)
        p, R = g.tcp_pose(m, d, side)
        at = [float((d.xpos[m.body(f).id] - p) @ R[:, 1]) for f in g.FINGERS[side]]
        gap.append(np.array(at))
    moved = gap[1] - gap[0]
    assert abs(abs(moved[0]) - 0.03) < 1e-3 and abs(moved[0] + moved[1]) < 1e-3  # opposite ways, 3 cm each
    for f in "lr":
        j = m.joint(f"joint_{side}7{f}")
        assert j.range[0] <= d.qpos[j.qposadr[0]] <= j.range[1]
