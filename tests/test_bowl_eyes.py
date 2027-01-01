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
