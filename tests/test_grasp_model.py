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


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_one_wide_hand_loads_a_bowl(robot):
    """Pull to the counter edge, grip across the width, roll the wrist over, into the rack."""
    pytest.importorskip("ompl")
    import robot_trials as rt

    before = rt.al.VARIANT, rt.al.GRIPPER, rt.al.PLANNER, rt.al.NOSLIP
    try:
        row = rt.job((robot, "simple:bowl", 1, "rule", None, None, 0, True, "roll_over", "wide_flat_pads", 0.12, 0, "tip_over", 0.0, "simple"))
        assert row["success"], row["notes"]
        # the stock hand opens 12 cm: it says so instead of trying
        row = rt.job((robot, "simple:bowl", 1, "rule", None, None, 0, True, "roll_over", None, 0.0, 0, "tip_over", 0.0, "simple"))
        assert not row["success"] and "wider than this hand" in row["notes"][-1]
    finally:
        rt.al.VARIANT, rt.al.GRIPPER, rt.al.PLANNER, rt.al.NOSLIP = before
        rt.al.BOWL_JITTER = 0.0


@pytest.mark.parametrize("gripper", ["stock", "wide_flat_pads"])
def test_cutlery_rule_clears_the_counter(gripper):
    """The wide pads reach further past the TCP, so the rule has to stay higher with them."""
    import dishes
    import hand_bench as hb

    dishes.select("simple:fork")
    row = hb.job(("simple:fork", "flat", gripper, np.zeros((0, 4, 4)), [], np.zeros((20, 3)), 0, 0))
    assert row["rule"]["held"]


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_stock_hand_rolls_a_mug_over(robot):
    pytest.importorskip("ompl")
    import robot_trials as rt

    before = rt.al.VARIANT, rt.al.GRIPPER, rt.al.PLANNER, rt.al.NOSLIP
    try:
        row = rt.job((robot, "simple:mug", 1, "rule", None, None, 0, True, "held_two_hands", "stock", 0.0, 10,
                      "roll_over", 0.06, "simple"))
        assert row["success"], row["notes"]
    finally:
        rt.al.VARIANT, rt.al.GRIPPER, rt.al.PLANNER, rt.al.NOSLIP = before
        rt.al.ITEM_JITTER = 0.0
