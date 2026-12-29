"""The parts of sim/grasp_model that don't need GraspGen-X itself."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "grasp_model"))
import propose  # noqa: E402


def test_to_tcp_axes():
    T = np.eye(4)[None]
    T[0, :3, 3] = [0.1, 0.2, 0.3]
    out = propose.to_tcp(T)[0]
    R = out[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R[:, 2], [0, 0, 1])  # still approaching the same way
    assert np.allclose(R[:, 1], [1, 0, 0])  # model closes along x, our fingers open along y
    assert np.allclose(out[:3, 3], [0.1, 0.2, 0.3 + propose.BASE_TO_TCP])


@pytest.mark.parametrize("gripper", ["stock", "wide_flat_pads"])
def test_hand_bench_tells_good_from_bad(gripper):
    """The hand holds a mug with the rule's grasp, and skips a proposal that closes on air."""
    import dishes
    import hand_bench as hb

    dishes.select("simple:mug")
    up = np.eye(4)
    up[:3, :3] = np.diag([1, -1, -1])  # straight down
    up[2, 3] = 0.25
    cloud = np.zeros((20, 3)) + [0, 0, 0.05]
    row = hb.job(("simple:mug", "upright", gripper, up[None], [1.0], cloud, 1, 1))
    assert row["rule"]["held"]
    assert row["blocked"] == 1 and not row["tries"]  # nothing between the fingers: not tried
