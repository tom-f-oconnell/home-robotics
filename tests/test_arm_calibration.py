"""The arithmetic of robot/vision/arm_calibration.py, without pictures."""

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot"), str(ROOT / "robot" / "aharobot")]

import variants  # noqa: E402
from vision import arm_calibration as ac  # noqa: E402


def test_geometry_and_use():
    """Arm.hand is where MuJoCo has the hand, and `use` bends a model the way the numbers say."""
    from belief import Belief

    m = variants.make_spec("tall_onepost").compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    got = {s: np.r_[rng.normal(0, 0.02, 5), 0.004, -0.003, 0.002, 2e-4, 1e-4] for s in "rl"} | {"camera": np.zeros(6)}
    b = Belief(m, d, perfect=True)
    ac.use(got, b)
    for s in "rl":
        arm = ac.Arm(m, s)
        for q in rng.uniform(m.jnt_range[arm.j, 0], m.jnt_range[arm.j, 1], (5, 6)):
            d.qpos[arm.adr] = q
            b.refresh()
            mujoco.mj_kinematics(m, d)
            base, k = d.body("base_link"), m.site(f"{s}_tcp").id
            put = lambda p: base.xpos + base.xmat.reshape(3, 3) @ p  # noqa: E731
            assert np.allclose(put(arm.hand(q, np.zeros(10))[0][0]), d.site_xpos[k], atol=1e-9)
            assert np.linalg.norm(put(arm.hand(q, got[s])[0][0]) - b.bd.site_xpos[k]) < 1e-3


def test_tags_are_where_the_printed_holders_put_them():
    import pytest
    if variants.OWN:
        pytest.skip("our own hand has no holders: robot/cad/belt_hand/build.py writes where the cards are")
    pytest.importorskip("build123d")
    sys.path.insert(0, str(ROOT))
    from robot.cad.handheld import hand_tags as h
    for (c, n), (c2, n2) in zip(ac.FACES, h.faces(), strict=True):
        assert np.allclose(c, c2, atol=1e-4) and tuple(n) == tuple(n2)
    assert h.outside_model([h.holder(1), h.holder(-1), *h.card_solids()]) < 1.1  # the robot bumps into things with them


def test_fit_finds_hidden_errors():
    m = variants.make_spec("tall_onepost").compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng, arms, C = np.random.default_rng(1), {s: ac.Arm(m, s) for s in "rl"}, ac.corners()
    true = {s: np.r_[rng.normal(0, 0.02, 5), np.zeros(5)] for s in "rl"}
    looks = []
    for side, _, q, _ in [c for s in "rl" for c in ac.choose([c for c in ac.candidates(m, d, arms, rng, 60) if c[0] == s], 12)]:
        p, H, _ = arms[side].hand(q, true[side])
        eye = p[0] + np.array([-0.2, 0, 0.5])
        z = (p[0] - eye) / 0.5385
        R = np.stack([np.cross([0, 1.0, 0], z), [0, 1.0, 0], z], 1)
        ids = [i for i in C if i // len(ac.FACES) == (side == "l")]
        found = {}
        for i in ids:
            v = (p[0] + C[i] @ H[0].T - eye) @ R
            found[i] = 900 * v[:, :2] / v[:, 2:] + [959.5, 539.5]
        looks.append(ac.Look(side, q, eye, R, 900.0, (1080, 1920), found))
    got, e = ac.fit(arms, looks)
    assert np.median(e) < 0.2
    assert np.median(ac.check(arms, looks, got)) < 0.001
