"""The wheeled base (sim/base_rolling) on both robot designs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "base_rolling"))
import crossings as c  # noqa: E402
import wheeled as w  # noqa: E402

PAIRS = [(r, b) for r in c.ROBOTS for b in (["own"] if w.variants.ROBOTS[r].own else ["stock", "both"])] + [("own", "own")]


@pytest.mark.parametrize("robot,base", PAIRS)
def test_weight_and_drag_match_a_hand_calculation(robot, base):
    m, d = w.build(robot, base)
    total = m.body_subtreemass[m.body("base_link").id]
    assert 50 < total < (80 if robot == "own" else 70 if base == "own" else 60)  # ours has six weight plates, and heavier arms and hands
    assert sum(w.wheel_loads(m, d).values()) == pytest.approx(9.81 * total, rel=0.02)
    for sink in (0.0, 0.008):
        assert c.cruise(robot, base, sink) == pytest.approx(w.drag(sink, base=base), rel=0.03)


@pytest.mark.parametrize("robot,base", PAIRS)
def test_crosses_a_low_saddle_but_not_a_kerb(robot, base):
    assert c.cross(robot, base, c.THRESHOLDS["oak saddle, 3/8 in"])["result"] == "ok"
    assert c.cross(robot, base, c.square(0.05, 0.127))["result"] == "stuck"


def test_our_own_base_crosses_a_bevelled_threshold_with_strong_enough_motors():
    shape = c.THRESHOLDS["ADA bevelled, 3/4 in (older homes)"]
    assert c.cross("tall_onepost", "own", shape, cargo="own")["result"] == "ok"
    assert c.cross("tall_onepost", "own", shape, cargo="own", torque=5.0)["result"] == "stuck"
