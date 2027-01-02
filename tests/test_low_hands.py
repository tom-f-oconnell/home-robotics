"""Hands low and out beyond the bumper while the base moves (robot/aharobot/hands.py), and a parked base that holds its place."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "robot" / "aharobot"), str(ROOT / "sim" / "dishwasher_loading")]

import aharobot_utils as u  # noqa: E402
import grasping as g  # noqa: E402
import hands  # noqa: E402
from test_together import room  # noqa: E402, F401


@pytest.fixture
def ctrl(room):  # noqa: F811
    return room()


def set_lift(c, side, z):
    """The hand at height z, the arm as it is."""
    d = c.d
    d.qpos[c.qadr[side][0]] += z - g.tcp_pose(c.m, d, side)[0][2]
    for a, q in zip(c.aids[side], d.qpos[c.qadr[side]]):
        d.ctrl[a] = q
    mujoco.mj_forward(c.m, d)


def test_high_hands_cost_nothing_and_a_low_one_creeps(ctrl):
    H = hands.of(ctrl.m)
    set_lift(ctrl, "r", 1.1), set_lift(ctrl, "l", 1.1)
    assert hands.share_now(ctrl, (0.4, 0, 0)) == 1.0
    set_lift(ctrl, "r", 0.5)
    ctrl._low_out = None
    f = hands.share_now(ctrl, (0.4, 0, 0))
    assert f * 0.4 == pytest.approx(hands.lim.HAND_OUT)
    pts = H.out(ctrl.d)
    turn = hands.share(pts, 0, 0, 1.0)  # turning sweeps the hand sideways
    assert hands.over_floor(pts, 0, 0, turn) == pytest.approx(hands.lim.HAND_OUT) and turn < 0.15


def test_nothing_low_never_stops_the_base():
    assert hands.share(np.zeros((0, 2)), 0.4, 0, 0, 0.0) == 1.0


def test_old_driving_code_lifts_a_low_hand_first(ctrl):
    set_lift(ctrl, "r", 0.5), set_lift(ctrl, "l", 1.1)
    d, H = ctrl.d, hands.of(ctrl.m)
    q0, b, fast = d.ctrl[ctrl.aids["r"][0]], d.qpos[H.base].copy(), []

    def see(m, d):
        p = H.out(d)
        if len(p):
            v = d.qvel[[m.joint(j).dofadr[0] for j in hands.JOINTS]]
            fast.append(hands.over_floor(p, *v))

    ctrl.on_step = see
    t = d.time
    g.drive_base(ctrl, b[0], b[1] - 0.6, b[2], clear_y=None)
    assert abs(d.qpos[H.base[1]] - b[1] + 0.6) < 0.01
    assert max(fast) < 0.06
    assert d.time - t < 9.0  # creeping all the way would take 12 s
    assert d.ctrl[ctrl.aids["r"][0]] == pytest.approx(q0, abs=1e-6)  # and down again


def test_a_parked_base_holds_its_place(ctrl):
    m, d = ctrl.m, ctrl.d
    ctrl.run(0.5)
    body, H = m.jnt_bodyid[m.joint("base_x").id], hands.of(m)
    b = d.qpos[H.base].copy()
    d.xfrc_applied[body, 0] = 100.0
    ctrl.run(3.0)
    assert np.hypot(*(d.qpos[H.base] - b)[:2]) < 0.002
    d.xfrc_applied[body, 0] = 0.0
    g.drive_base(ctrl, b[0], b[1] - 0.2, b[2], clear_y=None)  # and it still drives off
    assert abs(d.qpos[H.base[1]] - b[1] + 0.2) < 0.01
    assert u.HOLD_N == hands.lim.HOLD_N


@pytest.mark.parametrize("way, part", [("ahead", "head"), ("ahead", "handle"), ("side", "handle")])
def test_a_carried_mop_gives_way(way, part):
    """So the base needn't creep with it (Hands.dangles)."""
    sys.path.insert(0, str(ROOT / "sim" / "safety"))
    from mop_push import case

    newton, _, held, _, hit, _ = case((way, part, 0.35))
    assert hit and held and newton < 20
