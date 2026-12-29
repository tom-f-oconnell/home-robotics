"""Realistic dishes. Skipped for any that haven't been downloaded (python -m dish_unloading.scanned)."""

import mujoco
import numpy as np
import pytest

from dish_unloading import items, scanned, scene


@pytest.fixture(autouse=True)
def simple_after():
    yield
    scanned.reset()


def have(n):
    return (scanned.folder() / n / "meta.json").exists()


@pytest.mark.parametrize("name", list(scanned.DISHES))
def test_frame_and_physics(name):
    if not have(name):
        pytest.skip("not downloaded")
    scanned.use(name)
    t = scanned.DISHES[name].type
    spec = items.ITEM_TYPES[t]
    p = scanned.surface_points(name)
    if spec.kind == "cutlery":
        assert abs(p[:, 0].max() + p[:, 0].min()) < 0.005 and abs(np.ptp(p[:, 0]) - spec.dims[0]) < 0.005
    elif spec.kind == "hollow":
        assert abs(p[:, 2].min()) < 0.002 and abs(p[:, 2].max() - spec.dims[2]) < 0.002
        assert 0.001 < spec.dims[3] < 0.009  # wall
        if spec.handle:
            assert p[:, 0].max() > spec.dims[1] + 0.015 > -p[:, 0].min()  # handle toward +x
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><option integrator="implicitfast"/><default><default class="item"><geom condim="4"/></default></default>'
        f'<asset>{items.asset_xml()}</asset><worldbody><geom type="plane" size="1 1 .1"/>'
        f'{items.item_xml("it", t, [0, 0, 0.002 if spec.kind == "hollow" else 0.02], [1, 0, 0, 0])}</worldbody></mujoco>')
    assert abs(m.body("it").mass[0] - spec.mass) < 0.02 * spec.mass
    d = mujoco.MjData(m)
    for _ in range(750):
        mujoco.mj_step(m, d)
    assert abs(d.xpos[1][2]) < 0.03 and np.abs(d.qvel).max() < 0.05
    if spec.kind != "cutlery":
        assert d.xmat[1][8] > 0.99


def test_scene_and_reset():
    if not (have("mug_white") and have("glass_tapered")):
        pytest.skip("not downloaded")
    before = scene.build_mjcf(scene.sample_layout(0))
    scanned.use("mug_white", "glass_tapered")
    m = mujoco.MjModel.from_xml_string(scene.build_mjcf(scene.sample_layout(0)))
    assert m.nmesh > 100
    scanned.reset()
    assert scene.build_mjcf(scene.sample_layout(0)) == before
