"""Our own arm (robot/cad/arm): the drawing, the shared sizes and the shapes for the simulation agree."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot" / "own")]
import sizes  # noqa: E402

DATA = json.loads((ROOT / "robot" / "cad" / "arm" / "sim" / "arm.json").read_text())


def test_lengths_are_the_shared_ones():
    a = sizes.arm
    assert [DATA[k] * 1000 for k in ("upper", "fore", "drop", "plate_out", "face")] == [a.upper, a.fore, a.wrist_drop, a.shoulder_out, sizes.wrist.face_z]


def test_weights_are_the_shared_ones():
    m, kg = sizes.mass, {k: v["kg"] for k, v in DATA["links"].items()}
    for shared, drawn in ((m.bracket, kg["bracket"]), (m.upper_arm, kg["upper"]), (m.forearm, kg["fore"]), (m.wrist_4, kg["yoke"]), (m.wrist_5, kg["tilt"] + kg["hand"])):
        assert shared == pytest.approx(drawn, abs=0.01)


def test_shared_ranges_are_inside_the_drawn_ones():
    r, a = DATA["range_deg"], sizes.arm
    fold = r["fold, between upper arm and forearm"]
    straight = 180 - (90 - a.upper_zero)                # the angle between both with joint 3 at 0
    for q in a.range_3:
        assert fold[0] <= straight - q <= fold[1]
    assert r["swing"][0] <= a.upper_zero + a.range_2[0] and a.upper_zero + a.range_2[1] <= r["swing"][1]
    assert r["roll"] == a.range_6


def test_every_link_can_be_simulated():
    for name, q in DATA["links"].items():
        I = np.array(q["inertia"])
        w = np.linalg.eigvalsh(I)
        assert np.allclose(I, I.T) and w[0] > 0 and w[0] + w[1] > w[2], name
        assert q["shapes"] and all(len(s) >= 6 for s in q["shapes"].values()), name
        pts = np.vstack(list(q["shapes"].values()))
        assert (pts.min(0) - 0.02 < q["centre"]).all() and (q["centre"] < pts.max(0) + 0.02).all(), name


def test_two_servos_bend_the_wrist_because_one_cannot():
    a, m = sizes.arm, sizes.mass
    need = 9.81 * (a.payload * sizes.hand.tcp_z + m.hand * 94) / 1000
    assert a.torque_456 < need < a.torque_5
