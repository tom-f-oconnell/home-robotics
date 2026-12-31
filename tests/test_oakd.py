"""The OAK-D as the head camera (HOMEBOT_HEAD=oakd), on both robots."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco loads
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "dishwasher_loading"), str(ROOT / "robot")]
from dishwasher_loading import seeing  # noqa: E402
from dishwasher_loading.seeing import Camera, scene, variants  # noqa: E402


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_sees_the_counter(robot, monkeypatch):
    monkeypatch.setenv("HOMEBOT_HEAD", "oakd")
    m = variants.attach(scene.build_mjcf(scene.Layout(0, {}, {}, []), gripper=False), robot).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot, base=seeing.VIEW, lift=seeing.VIEW_LIFT)
    z = scene.COUNTER_Z
    part = seeing.box(seeing.X_SPAN, seeing.Y_SPAN, (z, z + 0.13))
    d.joint("joint_head_tilt").qpos[0] = seeing.tilt_for(m, d, part)
    mujoco.mj_forward(m, d)
    from vision.aim import in_view

    assert in_view(m, d, part).mean() > 0.98
    cam, exact = Camera(m, seed=0), Camera(m, seed=0, perfect=True)
    try:
        assert cam.pair.baseline == 0.075
        before = d.cam_xpos.copy(), m.cam_fovy.copy()
        f, p = cam.see(d), exact.see(d)
        assert (d.cam_xpos == before[0]).all() and (m.cam_fovy == before[1]).all()
    finally:
        cam.close()
        exact.close()
    assert f.rgb.shape == (1080, 1440, 3) and f.depth.shape == (1080, 1440)
    assert np.degrees(2 * np.arctan(720 / f.f)) == pytest.approx(69, abs=1)
    # the bare counter, at 0.6 to 1.2 m: most of it measured, to a few cm
    x, y = np.meshgrid(np.linspace(*seeing.X_SPAN, 15), np.linspace(0.05, 0.5, 15))
    u, v = np.round(f.project(np.c_[x.ravel(), y.ravel(), np.full(x.size, z)])).astype(int).T
    ok = (u > 5) & (v > 5) & (u < 1435) & (v < 1075)
    got, true = f.depth[v[ok], u[ok]], p.depth[v[ok], u[ok]]
    assert (got > 0).mean() > 0.9
    assert np.median(np.abs(got - true)[got > 0]) < 0.03


def test_wide_is_still_the_default(monkeypatch):
    monkeypatch.delenv("HOMEBOT_HEAD", raising=False)
    from vision.camera import head_size

    assert head_size() == (1080, 1920)
    m = variants.attach(scene.build_mjcf(scene.Layout(0, {}, {}, []), gripper=False), "tall_onepost").compile()
    assert m.camera("head_cam").fovy[0] == 70
