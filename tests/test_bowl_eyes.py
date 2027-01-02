"""Bowls lying any way round, found by camera (robot/vision/bowls.py, sim/bowl_placement/bowl_eyes.py)."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "sim" / "bowl_placement")]
import robot_bowls as rb  # noqa: E402  (puts the other folders on the path)
import bowl_eyes as be  # noqa: E402
import placements as P  # noqa: E402

pytestmark = pytest.mark.skipif(rb.variants.ROBOTS["tall_onepost"].own, reason="our own hand doesn't open wide enough for a bowl")


@pytest.mark.parametrize("robot,place", [("tall_onepost", "careless"), ("pitch_onepost", "edge")])
def test_finds_bowls_in_the_rack(robot, place):
    env, shape = rb.build(robot, "bowl_white", 5, rb.starts("bowl_white", place, 5), "wide_flat_pads")
    m, d = env.model, env.data
    camera, frames = be.Camera(m, "head_cam", seed=5), []
    for x in be.ASIDE:
        d.qpos[[m.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]] = x, rb.al.clear_y(), np.pi / 2
        mujoco.mj_forward(m, d)
        frames.append(camera.see(d))
    camera.close()
    r = m.body("lower_rack").id
    found = be.BowlFinder(shape.mask, shape.h).find(
        frames, (d.xpos[r].copy(), d.xmat[r].reshape(3, 3).copy()), be.HALF, be.rack_lines(m, "lower_rack"), most=2)
    assert len(found) == 2
    h = np.array([0, 0, shape.h / 2])
    for k in (0, 1):
        p, R = P.pose(m, d, k)
        f = min(found, key=lambda f: np.linalg.norm(f.pos + f.R @ h - p - R @ h))
        assert np.linalg.norm(f.pos + f.R @ h - p - R @ h) < 0.025
        assert f.R[:, 2] @ R[:, 2] > np.cos(np.radians(15))


def test_a_bowl_is_where_it_was_seen():
    env, _ = rb.build("tall_onepost", "simple", 0, [(180, 0, 0.0, 0.0)], "wide_flat_pads")
    b = be.BowlBelief(env.model, env.data, ["bowl_0"], 0)
    body = b.m.body("bowl_0").id
    assert np.allclose(b.bd.xpos[body], be.GONE)  # not seen yet
    p, R = np.array([0.1, -0.2, 0.5]), P.attitude(150, 30)
    b.see("bowl_0", p, R)
    for _ in range(3):
        b.step()
    assert np.allclose(b.bd.xpos[body], p) and np.allclose(b.bd.xmat[body].reshape(3, 3), R, atol=1e-6)
    b.held = {b.nth[body]: "r"}  # from now on it moves with the hand
    b._places()
    rel = be.g.grasp_transform(b.bm, b.bd, "r", "bowl_0")
    b.d.qpos[b.m.joint("joint_r1").qposadr[0]] += 0.1
    b._places()
    now = be.g.grasp_transform(b.bm, b.bd, "r", "bowl_0")
    assert np.allclose(rel[0], now[0], atol=1e-6) and not np.allclose(b.bd.xpos[body], p, atol=0.01)


@pytest.mark.parametrize("robot,up", [("tall_onepost", 1), ("pitch_onepost", -1)])
def test_finds_a_bowl_on_the_counter_by_its_outline(robot, up):
    env, shape = rb.build(robot, "bowl_turquoise", 1, rb.starts("bowl_turquoise", "down", 1), "wide_flat_pads", False)
    m, d = env.model, env.data
    at = np.array([rb.al.STAGE[0], 0.17, rb.scene.COUNTER_Z])
    P.put(m, d, 0, at + [0.04, 0.03, 0.001 + (0 if up > 0 else shape.h)], np.diag([1.0, up, up]))
    camera, frames = be.Camera(m, "head_cam", seed=0), []
    tilt = m.joint("joint_head_tilt").qposadr[0]
    for aside in (-0.12, 0.12):
        d.qpos[[m.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]] = at[0] + aside, -1.0, np.pi / 2
        d.qpos[tilt] = 0.0
        mujoco.mj_forward(m, d)
        d.qpos[tilt] = be.tilt_for(m, d, be.box((at[0] - 0.2, at[0] + 0.2), (0.02, 0.37), (at[2], at[2] + 0.1)))
        mujoco.mj_forward(m, d)
        frames.append(camera.see(d))
    camera.close()
    f = be.BowlFinder(shape.mask, shape.h).level(frames, at[2], (at[0] - 0.24, at[0] + 0.24), (0.02, 0.41))
    p, R = P.pose(m, d, 0)
    h = np.array([0, 0, shape.h / 2])
    assert f.R[2, 2] * up > 0 and np.linalg.norm(f.pos + f.R @ h - p - R @ h) < 0.02
    finder = be.BowlFinder(shape.mask, shape.h)  # out of the picture: not seen, and no crash
    assert finder.again(frames, at + [0, 0, 2.5], np.eye(3)) is None
    assert finder.level(frames, at[2] + 2.5, (at[0] - 0.24, at[0] + 0.24), (0.02, 0.41)) is None


def test_what_the_fingers_feel_goes_on_the_map():
    env, _ = rb.build("tall_onepost", "simple", 0, [(180, 0, 0.0, 0.0)], "wide_flat_pads")
    b = be.BowlBelief(env.model, env.data, ["bowl_0"], 0)
    seen = np.array([0.1, 0.03, 0.9])
    b.see("bowl_0", seen, np.eye(3))
    eyes = be.LoadEyes(type("", (), dict(b=b))())
    eyes.item, eyes.pos, eyes.R = "bowl_0", seen.copy(), np.eye(3)
    eyes.pinched(seen + [0, -0.06, 0.05], np.array([0.0, 1, 0]), "bowl")
    assert abs(eyes.pos[1] - seen[1]) > 0.002
    assert np.allclose(b.bd.xpos[b.m.body("bowl_0").id], eyes.pos)
