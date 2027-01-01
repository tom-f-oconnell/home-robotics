import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot" / "aharobot"), str(ROOT / "sim" / "safety")]
import variants  # noqa: E402


def names(m):
    return {m.geom(i).name for i in range(m.ngeom)}


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost", "tall_onepost_tray"])
def test_cover_is_optional(robot, monkeypatch):
    monkeypatch.delenv("HOMEBOT_COVER", raising=False)
    assert not any(n.startswith("cover") for n in names(variants.make_spec(robot).compile()))
    monkeypatch.setenv("HOMEBOT_COVER", "1")
    on = names(variants.make_spec(robot).compile())
    assert "cover_skirt" in on and ("cover_roof" in on) == (not robot.endswith("tray"))
    assert "cover_skirt" not in names(variants.make_spec(robot, cover=False).compile())


def test_a_cat_does_not_settle_on_the_cover():
    import settle

    assert settle.run("tall_onepost", False, 0.3, n=12)[0] >= 3
    assert settle.run("tall_onepost", True, 0.3, n=12)[0] <= 1


def test_ending_a_chore_safely():
    sys.path.insert(0, str(ROOT))
    from homebot import safe_state as s

    plan = s.AbortPlan("sharp", 0.2, [s.Spot("rack", (0.9, 0.0), 8.0), s.Spot("counter", (-0.9, 0.0), 14.0)])
    assert s.may_start(plan, 300)[0] and not s.may_start(plan, 50)[0]
    assert not s.may_start(s.AbortPlan("sharp", 0.2, []), 300)[0]
    assert not s.may_start(s.AbortPlan("plain", 5.1, plan.spots), 300)[0]
    assert s.next_action(plan, [], 300).spot.name == "rack"
    assert s.next_action(plan, [s.Being((1.8, 0.0))], 300).spot.name == "counter"  # somebody behind the rack: the other side
    assert s.next_action(plan, [s.Being((1.8, 0.0)), s.Being((-1.8, 0.0))], 300).what == "hold"
    assert s.next_action(plan, [s.Being((0.5, 1.9), (0.0, -1.0))], 300).what != "put_down"  # on the way here
    held = s.next_action(plan, [s.Being((0.5, 0.5))], 300)
    assert (held.what, held.alert) == ("hold", "alarm")
    assert s.next_action(plan, [s.Being((0.5, 0.5))], 5).what == "lower"


def test_cover_leaves_room_for_turned_casters():
    import numpy as np

    for line, caster_x in ((variants.COVER_OUTLINE, -0.4625), (variants.COVER_OUTLINE_AXLE, -0.5714)):  # where they swivel; 0.2125 to either side
        p = np.array([(x, y) for x, y in line] + [(line[-1][0], 0.0)])
        c = np.array([caster_x, 0.2125])
        for a, b in zip(p[:-1], p[1:]):
            s = np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            assert np.hypot(*(a + s * (b - a) - c)) > 0.0975 + 0.015 + 0.003  # its sweep, what the skirt gives, a little air


def test_safety_boxes_keep_clear_of_the_battery_and_electronics():
    from robot.cad import safety

    # spaces kept for the battery, weights, electronics, lift drivers and 12 V converter: x, y, z from and to
    kept = (((-.39, .032, .05), (-.12, .22, .29)), ((-.285, -.22, .05), (-.115, -.032, .15)), ((-.40, -.235, .177), (-.12, -.035, .30)),
            ((-.525, .055, .177), (-.405, .235, .23)), ((-.525, -.235, .177), (-.405, -.055, .26)))
    for p in safety.parts():
        if p.kind in ("box", "switch") and p.on == "base_link":
            assert not any(all(p.lo[k] < hi[k] and lo[k] < p.hi[k] for k in range(3)) for lo, hi in kept), p.name
