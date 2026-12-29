"""Sock pairing and drawer learning (sim/clothes_storage), without running the robot."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("networkx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "clothes_storage"))
import dresser as dr  # noqa: E402
import socks  # noqa: E402
import storage_map as sm  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def can_render():
    import mujoco

    try:
        mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8).close()
    except Exception as e:
        pytest.skip(f"no offscreen rendering here: {e}")


def scores(n, pairs):
    S = np.zeros((n, n))
    for (i, j), v in pairs.items():
        S[i, j] = S[j, i] = v
    return S


def test_a_clear_pair_is_confirmed_and_a_rival_makes_it_unsure():
    r = socks.pair_up(scores(3, {(0, 1): 0.99}))
    assert [p[:2] for p in r.pairs] == [(0, 1)] and r.single == [2]
    r = socks.pair_up(scores(3, {(0, 1): 0.99, (0, 2): 0.9}))
    assert not r.pairs and len(r.unsure) == 1


def test_interchangeable_socks_are_all_paired():
    S = scores(4, {(i, j): 0.98 for i in range(4) for j in range(i)})
    assert len(socks.pair_up(S).pairs) == 2


def test_finds_and_pairs_simulated_socks():
    import socks_eval as se

    _, _, truth, F, n, _ = se.scene(("mixed", 1, 0.5))
    assert len(truth) == n and -1 not in truth
    right, wrong, _, _ = se.judge(truth, F)
    assert wrong == 0 and right >= 2


@pytest.mark.parametrize("robot", ["tall", "pitch"])
def test_learns_where_clothes_live(robot):
    _, n, notes = sm.one_home((0, robot))
    assert n["place"] == n["types"] and n["style"] == n["types"] and n["facing"] == n["flat"], notes
    assert n["spot_ok"] == n["spots"] > 0, notes


def test_garments_stay_put_when_the_simulation_runs():
    import mujoco

    w = dr.World(1, None, "tshirt")
    before = {it.name: w.d.body(it.name).xpos.copy() for it in w.home.items} | {"garment": w.d.body("garment").xpos.copy()}
    mujoco.mj_step(w.m, w.d, 500)
    assert max(np.linalg.norm(w.d.body(n).xpos - p) for n, p in before.items()) < 0.03
