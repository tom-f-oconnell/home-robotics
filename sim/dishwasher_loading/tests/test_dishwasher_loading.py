import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dishwasher_loading.env import DishLoadingEnv, loading_layout  # noqa: E402


def test_layout_moves_load_to_counter():
    lay = loading_layout(0)
    assert lay.items and all(i.where == "counter" for i in lay.items)
    assert set(lay.rack_targets) == {i.name for i in lay.items}


def test_reset_is_stable_and_nothing_loaded():
    env = DishLoadingEnv()
    env.reset(seed=1)
    m, d = env.model, env.data
    for it in env.layout.items:
        z = d.xipos[m.body(it.name).id][2]
        assert z > 0.85, f"{it.name} fell off the counter at reset"
    s = env.summary()
    assert s["loaded"] == 0


@pytest.mark.slow
def test_oracle_loads_most_items():
    from dishwasher_loading.oracle import LoadingOracle

    env = DishLoadingEnv()
    env.reset(seed=0)
    s = LoadingOracle(env).run()
    assert s["success_rate"] >= 0.7, s


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_plate_avoids_a_slot_another_dish_is_in(robot, monkeypatch):
    import mujoco

    from dishwasher_loading import aharobot_loading as al

    monkeypatch.setattr(al, "VARIANT", robot)
    monkeypatch.setattr(al, "FREE_SPOTS", True)
    lay = loading_layout(0)
    a, b = [i.name for i in lay.items if i.type == "dinner_plate"][:2]
    lay.items = [i for i in lay.items if i.name in (a, b)]
    env = al.make_env(lay, upper=False)
    m, d = env.model, env.data
    held = al.g.grasp_transform(m, d, al.SIDE, a)
    assert al.place_candidates(env, a, "dinner_plate", held)
    o, R = env.frame_pose("lower_rack")
    slot = lay.rack_targets[a]
    adr = m.jnt_qposadr[m.body_jntadr[m.body(b).id]]
    d.qpos[adr:adr + 3] = o + R @ slot.pos + [0.005, 0, 0]
    d.qpos[adr + 3:adr + 7] = slot.quat
    mujoco.mj_forward(m, d)
    assert not al.place_candidates(env, a, "dinner_plate", held)
    free = al.free_spots(env, a)
    assert free and all(abs(p[0] - slot.pos[0]) > 0.04 for p in free)
    # the neighbour leans over this slot: lean the same way, standing in the same place
    T, foot = al.g.rot_about(R[:, 1], np.radians(-13)), slot.pos - [0, 0, 0.13]
    d.qpos[adr:adr + 3] = o + R @ (foot + [0.057, 0, 0]) + T @ [0, 0, 0.13]
    mujoco.mju_mat2Quat(d.qpos[adr + 3:adr + 7], (T @ R @ al.g.quat_to_R(slot.quat)).ravel())
    mujoco.mj_forward(m, d)
    assert not al.place_candidates(env, a, "dinner_plate", held)
    got = al.place_candidates(env, a, "dinner_plate", held, lean=True)
    assert got
    lean = np.degrees(np.arcsin((got[0][1][1] @ held[1])[2, 2]))
    assert 4 < abs(lean) < 11 and np.sign(lean) == np.sign((T @ R @ al.g.quat_to_R(slot.quat))[2, 2])


def test_unseen_turn_of_a_round_dish_does_not_move_the_hand():
    """Seen by camera, a plate may be held half a turn off: the hand's goal stays where it was planned."""
    from dishwasher_loading import aharobot_loading as al

    g = al.g
    rel = np.array([0.02, 0.0, 0.1]), g.rot_about([1, 2, 3], 0.7)
    goal = [(np.array([1.0, 2.0, 0.3]), g.rot_about([0, 1, 0.2], 1.4))]
    for turn in (40, 171.7, -150):
        now = rel[0], rel[1] @ g.rot_about([0, 0, 1], np.radians(turn))
        for a, b in zip(g.tcp_for_item(rel, *goal[0]), g.tcp_for_item(now, *al._unspun(goal, rel, now)[0])):
            assert np.allclose(a, b)
