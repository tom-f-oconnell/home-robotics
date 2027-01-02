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

ROBOTS = ("tall_onepost", "pitch_onepost")


@pytest.fixture(scope="module", autouse=True)
def base_limits_put_back():
    """Importing put_away.py changes where the base may stand in two shared modules; undo that for later test files."""
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / p) for p in ("robot", "robot/aharobot", "sim/dish_unloading", "sim/dishwasher_loading", "sim/design_study")]
    import first_shelf as fs
    from dishwasher_loading import aharobot_loading as al

    before = al.chassis_blocked, fs.front_y, fs.BACK_Y
    yield
    al.chassis_blocked, fs.front_y, fs.BACK_Y = before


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


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
@pytest.mark.parametrize("home,kind", [(22, "tshirt"), (20, "tshirt")])  # lying flat, and folded small and thick
def test_pulls_a_finished_fold_to_the_edge_of_the_table(robot, home, kind, monkeypatch):
    import put_away as pa

    monkeypatch.setattr(pa, "pick", lambda *a: False)  # stop there
    r = pa.job((robot, home, kind, None, True, "clothes_jaws", False, True))
    assert r["stage"] == "pull out", r["notes"]
    assert 2.0 < r["sticks_out_cm"] < 7.5


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_the_second_arm_notices_the_hanging_garment(robot):
    import dresser as dr
    import mujoco
    import put_away as pa

    w = dr.World(22, robot, "tshirt", gripper="clothes_jaws")
    hang = pa.Hanging(w)
    d2 = mujoco.MjData(w.m)
    d2.qpos[:] = w.d.qpos
    assert not hang.touched(d2)
    # bring the other hand to where the garment hangs
    ctrl = pa.al.Controller(w.m, d2)
    p, _ = pa.g.tcp_pose(w.m, d2, pa.S)
    to_other = (pa.g.tcp_pose(w.m, d2, pa.Holder.side)[0] - p) * [1, 1, 0]
    if robot == "tall_onepost":  # the garment is 28 cm wide; its middle is just out of this robot's other arm's reach from here
        p = p + 0.03 * to_other / np.linalg.norm(to_other)
    hits = 0
    for n in (pa.Y, -pa.Y, pa.X, -pa.X):
        q, err = ctrl._ik_search(pa.Holder.side, p - [0, 0, 0.12], pa.g.tcp_frame(-pa.Z, n), 200, 0.01)
        if err < 0.03:
            d2.qpos[ctrl.qadr[pa.Holder.side]] = q
            hits += 1
            assert hang.touched(d2)
    assert hits


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_slides_the_table_shelf_in_and_out(robot):
    import dresser as dr
    import mujoco
    import put_away as pa

    w = dr.World(50, robot, "tshirt", gripper="clothes_jaws", lies=(0.0, -0.08, 0.0), shelf=True)
    w.reset(base=(0.0, pa.CLEAR_Y, np.pi / 2))
    ctrl = pa.al.Controller(w.m, w.d)
    tr = pa.Trial(robot, 50, "tshirt")
    ctrl.run(0.3)
    assert pa.free_edge(w, ctrl, tr), tr.notes
    assert 2.0 < tr.result["sticks_out_cm"] < 5.0 and tr.result["fold_moved_cm"] < 1.0
    w.d.qpos[w.m.joint("garment_free").qposadr[0]] += 5  # taken away
    mujoco.mj_forward(w.m, w.d)
    assert pa.slide_shelf(w, ctrl, tr, dr.TABLE_Y - dr.SHELF_D), tr.notes


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_finds_arm_motions_for_the_tray(robot):
    import tray_reach

    r = tray_reach.job((robot, 50, "tshirt", 300, True, "r"))
    assert r["found"], r


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_puts_a_fold_away_on_the_tray(robot):
    import tray_put

    tr = tray_put.run(robot, 54, "tshirt")
    assert tr.success, (tr.stage, tr.notes)


@pytest.mark.parametrize("grip", ["spine", "open"])
def test_neat_pile_starts_untangled(grip):
    """The benches' four-layer pile passed through itself until 2026-12-31."""
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "sim/clothes_storage"), str(Path(__file__).resolve().parents[1] / "sim/laundry_folding")]
    pytest.importorskip("newton")
    import carry_bench as cb
    import tangle_check as tc
    v, tri, *_ = cb.folded(0.28, 0.25, 0.01, 0.0, grip)
    assert len(tc.crossings(v, tri, tc.edges_of(tri))) == 0


@pytest.mark.parametrize("robot", ROBOTS)
def test_finds_tray_and_fold_by_camera(robot):
    """From printed markers on the tray's handle and from what differs from a picture of the empty tray."""
    from tray_eyes import Sight

    home = dr.random_home(65)
    w = dr.World(65, robot, "tshirt", home, tray="back", lies=(0.008, -0.015, np.radians(3)))
    w.reset(base=(dr.TABLE_X - 0.05, -0.62, np.pi / 2))
    s = Sight(w, 65)
    try:
        s.since = 9.0
        assert s.eyes(None)
        assert np.hypot(*s.off()[:2]) < 0.015
        assert s.look_tray()
        assert max(s.log[-1]["off"]) < 15
        assert s.find_garment(s.picture_empty())
        g, t = w.m.body("garment").id, w.m.body("tray").id
        true = w.d.xmat[t].reshape(3, 3).T @ (w.d.xpos[g] - w.d.xpos[t])
        assert np.linalg.norm(s.on_tray[0] - true) < 0.012  # about 1 cm when only one of the markers shows
    finally:
        s.close()


@pytest.mark.parametrize("robot", ROBOTS)
def test_learns_where_clothes_go_without_labels(robot):
    _, n, notes = sm.one_home((20, robot, True))
    assert n["place"] == n["types"] and n["style"] == n["types"], notes


@pytest.mark.parametrize("robot", ROBOTS)
def test_pairs_socks_from_the_robots_camera(robot):
    import socks_eval

    _, _, truth, F, n, pairs = socks_eval.scene(("mixed", 1, 0.5, robot))
    good, wrong, _, _ = socks_eval.judge(truth, F)
    assert -1 not in truth and len(truth) == n
    assert wrong == 0 and good >= 2


def test_arranged_dressers_suit_the_tray():
    for seed in range(20):
        home = dr.random_home(seed, arranged=True)
        assert {r.type for r in home.regions} == set(dr.TYPES)
        assert all(r.drawer < 3 and r.style == "flat" and r.facing in ("front", "back") for r in home.regions)


def test_marker_corners_outside_the_picture_are_left_alone():
    import tray_eyes

    grey = np.zeros((100, 120), np.uint8)
    grey[40:70, 50:80] = 255
    uv = tray_eyes.finer(grey, [[51.0, 41.0], [-3.0, 20.0], [119.5, 50.0], [60.0, 130.0]])
    assert np.abs(uv[0] - [49.5, 39.5]).max() < 0.5
    assert (uv[1:] == np.array([[-3.0, 20.0], [119.5, 50.0], [60.0, 130.0]], np.float32)).all()


def test_hands_turn_level_and_reach_the_drawer_with_two_corners():
    """Both hands on two corners of the folded side: rot() is right-handed (it once wasn't, and the hands turned away
    from the table), a whole motion into a filled, arranged drawer exists for the cheaper robot, and it can push the trousers to
    the back of a drawer that doesn't give way."""
    import put_away as pa
    import two_hands as th

    assert np.allclose(th.rot(np.array([1.0, 0, 0]), np.pi / 2) @ [0, 0, -1], [0, 1, 0])
    r = pa.run("tall_onepost", 120, "trousers", two=True, arranged=True, stays=True)
    assert r.success and r.result["two_hands"], r


def test_drop_underwear_in():
    """One hand lets a limp piece go over its section, and the drawer still closes."""
    import drop_in

    before = dr.TYPES["underwear"]
    try:
        r = drop_in.run("tall_onepost", 101, "underwear")
    finally:  # the other tests use the folded piece
        dr.TYPES["underwear"] = before
        dr.BY_MIDDLE.clear()
        dr.LIMP.clear()
    assert r.success, (r.result, r.notes)


def test_sock_mesh_is_closed_and_evenly_spaced():
    """Points crowded together at the closed end made a simulated sock glide off the table by itself."""
    pytest.importorskip("newton")
    import sock_join

    v, t, _ = sock_join.cup(0.005, 0.08, 0.93)
    edges = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    assert np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1).min() > 0.0025
    assert len(np.unique(edges, axis=0)) == len(edges)  # every triangle faces the same way as its neighbours


def test_a_pushing_hand_keeps_its_palm_off_the_garment():
    """A hand that leaned too far pushed with its palm too, beside the fingertips, which turned a sweater by 16 degrees."""
    from types import SimpleNamespace

    import mujoco
    import two_hands as th
    import variants

    m = variants.make_spec("tall_onepost").compile()
    d2 = mujoco.MjData(m)
    arm = SimpleNamespace(qadr={"r": [m.joint(f"joint_r{k}").qposadr[0] for k in range(1, 7)]})
    leaning = np.array([0.465, 0.543, 0.41, 1.462, 0.764, 1.572])  # the one that turned the sweater
    assert th.on_its_palm(SimpleNamespace(m=m), arm, d2, leaning)
    wrists = [np.r_[leaning[:4], a, b] for a in np.linspace(-1.5, 1.5, 7) for b in np.linspace(-1.5, 1.5, 7)]
    assert not all(th.on_its_palm(SimpleNamespace(m=m), arm, d2, q) for q in wrists)  # some way of holding the hand there is fine
