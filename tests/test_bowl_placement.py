"""Bowls in the racks (sim/bowl_placement): water, grips, and the lip on a finger."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "sim" / "bowl_placement"))
import placements as P  # noqa: E402


@pytest.fixture(scope="module")
def rack():
    P.use_bowl("simple")
    return P.build("real_lower", 1, "stock")


def put(rack, tilt):
    m, d, hand, rk = rack
    mujoco.mj_forward(m, d)
    o, shape = d.xpos[rk].copy(), P.Shape("simple")
    R = P.attitude(tilt, 0)
    P.put(m, d, 0, P.lower(m, d, 0, o[:2], R, shape.h, o[2] + 0.3), R)
    mujoco.mj_forward(m, d)
    return m, d, hand, shape


def test_water_stays_only_where_it_should():
    shape = P.Shape("simple")
    upright, on_edge, over = (shape.water(P.attitude(t, 0)) for t in (0, 120, 180))
    assert upright[0] > 200  # mL
    assert sum(on_edge) < 2
    assert over[0] < 1


def test_rim_is_free_on_edge_but_not_upside_down(rack):
    def rim(t):
        m, d, hand, shape = put(rack, t)
        return [g for g in P.clear_grips(m, d, hand, 0, shape) if not isinstance(g[3], str)]

    assert rim(118)
    assert not rim(180)


@pytest.mark.parametrize("kind,way", [("side", (-1, 0, 0)), ("back", (0, 1, 0))])
def test_lip_sticks_out_of_the_finger(kind, way, monkeypatch):
    monkeypatch.setattr(P.variants, "HOOK", kind)
    m = P.variants.make_spec("stock").compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    s, g = m.site("r_tcp").id, m.geom("r_hook").id
    at = d.site_xmat[s].reshape(3, 3).T @ (d.geom_xpos[g] - d.site_xpos[s])
    assert at @ np.array(way) > 0.02
    assert 0.012 < at[2] < 0.015  # at the fingertip


def test_no_lip_unless_asked():
    m = P.variants.make_spec("tall_onepost").compile()
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_hook") < 0


def test_wide_hand_turns_a_bowl_up_for_the_stock_hand():
    import robot_bowls as rb

    if P.variants.ROBOTS["tall_onepost"].own:
        pytest.skip("our own hand doesn't open wide enough for a bowl")
    env, _ = rb.build("tall_onepost", "bowl_white", 1, [(180, 0, 0.0, 0.0)], "wide_low", False)
    env.robot, env.high_hand, env.eyes = "tall_onepost", "stock", None
    m, d = env.model, env.data
    ctrl = rb.al.Controller(m, d)
    h = rb.scene.ITEM_TYPES["bowl"].dims[2]
    rb.uo.use_arm("r")
    rb.P.put(m, d, 0, np.array([rb.al.STAGE[0], rb.TURN_AT_Y, rb.scene.COUNTER_Z + h + 0.002]), np.diag([1.0, -1, -1]))
    ctrl.run(0.5)
    env.grip = "across"
    assert rb.turn_up(ctrl, env, "bowl_0", notes := []) == "on counter", notes
    assert d.xmat[m.body("bowl_0").id][8] > 0.95
