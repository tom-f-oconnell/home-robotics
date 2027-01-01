"""Mopping by camera: the robot finds the mop in its holder and in its hand, with the camera mounted a little off."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "robot"), str(REPO / "robot" / "aharobot")]
pytest.importorskip("cv2")
pytest.importorskip("scipy")
import mujoco  # noqa: E402

MOP = "swiffer_wetjet"


@pytest.fixture(scope="module", params=["tall_onepost", "pitch_onepost"])
def scene(request):
    from homebot import skills
    from homebot.scenes import SCENES

    old = {k: os.environ.get(k) for k in ("HOMEBOT_ROBOT", "HOMEBOT_EYES")}
    os.environ.update(HOMEBOT_ROBOT=request.param, HOMEBOT_EYES="1")
    try:
        skills.load_candidates()
        ctx, env, _ = SCENES["mop_room"].setup(0, None)
        yield ctx, env
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def _off(ctx, along):
    """mm between a point up the handle where the robot has it and where it is, as its hand would meet it."""
    from belief import move

    p, R = ctx.world.pose(MOP)
    q, S = move(ctx.world.b.E, *ctx.truth.pose(MOP))
    return 1e3 * float(np.linalg.norm(p + R[:, 2] * along - q - S[:, 2] * along))


def test_finds_itself_and_the_mop_in_its_holder(scene):
    from homebot.core import run_skill

    ctx, env = scene
    assert np.hypot(*ctx.world.b.off()[:2]) > 0.02  # it starts out wrong, or this tests nothing
    assert run_skill(ctx, "look_around", {"items": [MOP]}).ok
    assert np.hypot(*ctx.world.b.off()[:2]) < 0.008
    assert _off(ctx, 0.9) < 15  # where it is gripped


@pytest.mark.parametrize("hangs", [True, False])
def test_sees_whether_the_mop_hangs(scene, hangs):
    """Let go of, the mop swings into its holder, further than from where the robot last saw it in its hand. And a mop that
    stands 12 cm beside its place must not pass for one that hangs."""
    from homebot.skills.candidates.mopping import _see_it_hang
    from vision.landmarks import _rot

    ctx, env = scene
    loc = ctx.tools.get(MOP)["location"]
    home = np.array(loc["pos"], float)
    lean = np.cross([0, 0, 1.0], ctx.world.pose(MOP)[1][:, 2])  # the way it leans
    lean *= np.radians(-6) / np.linalg.norm(lean)
    m, d = env.model, env.data
    q = m.jnt_qposadr[m.body_jntadr[m.body(ctx.truth.body(MOP)).id]]
    old, believed = d.qpos.copy(), ctx.world.pose(MOP)
    try:
        if not hangs:
            d.qpos[q + 1] += 0.12
            mujoco.mj_forward(m, d)
        p, R = believed
        ctx.world.place(MOP, p + [0.05, 0.04, 0], _rot(lean) @ R)
        off, up, seen = _see_it_hang(ctx, MOP, home, loc)
        assert (bool(seen) and off < 0.05 and up < 12) == hangs, (off, up, seen)
    finally:
        d.qpos[:] = old
        mujoco.mj_forward(m, d)
        ctx.world.place(MOP, *believed)


def test_finds_the_mop_it_holds_after_it_has_swung_round(scene):
    """The mop stands on the floor, held at 0.9 m, and the head has trailed 25 degrees further than the robot thinks."""
    from vision.held_tool import HeldTool

    ctx, env = scene
    b = ctx.world.b
    m, d = b.bm, mujoco.MjData(b.bm)
    d.qpos[:] = b.d.qpos
    d.qpos[m.joint("base_yaw").qposadr[0]] = 0.0  # it may have turned in the test before
    eye = HeldTool(m)
    x, y, _ = env.robot.base_pose()

    def pose(turn, lean=np.radians(30)):  # the head out in front of the hand, turned about the hand
        hand = np.array([x + 0.75, y + 0.05, 0.045 + 0.9 * np.cos(lean)])
        u = np.array([np.cos(turn), np.sin(turn), 0])
        z = np.array([0, 0, np.cos(lean)]) - u * np.sin(lean)
        side = np.cross(z, u)
        side /= np.linalg.norm(side)
        return hand, hand - 0.9 * z, np.column_stack([np.cross(side, z), side, z])

    hand, p, R = pose(0.1)
    _, p0, R0 = pose(0.1 - np.radians(25))
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    d.qpos[eye.adr:eye.adr + 7] = np.r_[p, q]
    d.qpos[eye.hinge] = eye.level(R)[0]
    mujoco.mj_forward(m, d)
    from vision.camera import Camera, Mounting

    real = mujoco.MjData(b.m)
    real.qpos[:] = d.qpos
    mujoco.mj_forward(b.m, real)
    frame = Camera(b.m, "head_cam", size=eye.size, depth="none", mounting=Mounting(), seed=3).see(real)
    H = np.column_stack([[0, 0, 1.0], np.cross([1.0, 0, 0], [0, 0, 1.0]), [1.0, 0, 0]])
    got = eye.find(frame, d, (p0, R0), hand=(hand, H), floor=True)
    assert got.sure, got
    assert np.linalg.norm(got.pos - p) < 0.04 < np.linalg.norm(p0 - p), got


def test_shifted_furniture_is_off_the_map_until_it_is_looked_at(scene):
    ctx, env = scene
    b = ctx.world.b
    off = [np.hypot(*b.off_body(f.name)[:2]) for f in env.props["room"].furniture]
    assert max(off) > 0.01 and max(off) < 0.06


def test_pressing_arm_keeps_off_walls(scene):
    """An arm swung out to the side is fine in the open, and refused when that brings it to the wall."""
    import grasping as g

    from homebot.skills.candidates import mopping

    ctx, env = scene
    r, room = env.robot, env.props["room"]
    button = mopping._Button(ctx, "left", "swiffer_wetjet")
    adr = r.ctrl.qadr["l"]
    was = r.d.qpos.copy()
    now = r.d.qpos[adr].copy()
    out = []
    try:
        for swing in (-1.0, 1.0):
            path = [now, now + np.eye(len(now))[1] * swing]
            for off in np.arange(1.5, 0.3, -0.03):  # towards the wall on the left
                g._set_base(r.m, r.d, 0.0, room.width / 2 - off, 0.0)
                mujoco.mj_forward(r.m, r.d)
                out.append((swing, round(float(off), 2), button._near_things(path), button._near_things([now, now])))
    finally:
        r.d.qpos[:] = was
        mujoco.mj_forward(r.m, r.d)
    print(out)
    assert not any(near for _, off, near, _ in out if off > 1.3)
    assert any(near for *_, near, _ in out)
    assert not any(still for *_, still in out)  # staying as it is never counts as coming closer
