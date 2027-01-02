"""Real light, sensors, dirty lenses, light switches (robot/vision/lighting.py, sensor.py, lens_check.py, switches.py; sim/lighting)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "robot"), str(ROOT / "sim" / "household")]
import light_switch as ls  # noqa: E402
from vision import lighting, sensor, switches  # noqa: E402
from vision.camera import Camera  # noqa: E402
from vision.lens_check import LensCheck, Result, tell  # noqa: E402

ROOM = """<mujoco><visual><global offwidth="1280" offheight="960"/></visual><worldbody><light pos="0 0 2.4"/><geom name="floor" type="plane" size="3 3 .1" rgba=".6 .6 .6 1"/>
<body name="table"><geom type="box" size=".3 .3 .02" pos="0.9 0 .8" rgba=".6 .6 .6 1"/></body>
<body name="wall"><geom type="box" size=".05 2 1.25" pos="2 0 1.25" rgba=".85 .85 .8 1"/></body>{}
<camera name="head_cam" pos="0.6 0 1.4" xyaxes="0 -1 0 0.2 0 1" fovy="55"/></worldbody></mujoco>"""


def room(extra=""):
    m = mujoco.MjModel.from_xml_string(ROOM.format(extra))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def rig(*lamps):
    return lighting.Rig(np.array([-2.0, -2, 0]), np.array([2.0, 2, 2.5]), list(lamps))


def test_a_bulb_gives_the_lux_it_should_and_a_table_its_shadow():
    m, d = room()
    light = lighting.Light(m, rig(lighting.Lamp("bulb", (0.9, 0.0, 2.3), 800, "bulb")), np.array([], int), None)
    light.prepare(d)
    light.small = [x for x in light.small if x.shines]  # without what walls throw back
    straight = 800 / (4 * np.pi) / 2.3**2  # lumens over the sphere, over the distance squared
    below, beside = light.level([[0.9, 0.0]], 0.0), light.level([[-0.3, 0.0]], 0.0)
    r2 = 2.3**2 + 1.2**2
    assert light.level([[0.9, 0.0]], 0.83) == pytest.approx(800 / (4 * np.pi) / (2.3 - 0.83) ** 2, rel=0.05)
    assert beside == pytest.approx(800 / (4 * np.pi) / r2 * 2.3 / np.sqrt(r2), rel=0.05)
    assert below < 0.1 * straight


def test_without_the_option_nothing_changes(monkeypatch):
    monkeypatch.delenv("HOMEBOT_LIGHT", raising=False)
    m, d = room()
    cam = Camera(m, "head_cam", size=(270, 480), depth="none")
    f = cam.see(d)
    assert not cam.lit and f.light is None


def test_darker_is_grainier_and_a_longer_exposure_helps(monkeypatch):
    L = np.full((270, 480, 3), 100 * 0.5 / np.pi)  # 100 lux on a half-grey wall
    def grain(lux, **k):
        eye = sensor.Eye(sensor.OV9282, (270, 480), "left", **k)
        im, ex = eye.expose(L * lux / 100, np.random.default_rng(0))
        mid = im[100:170, 200:280, 0].astype(float)
        return mid.std() / mid.mean(), ex
    a, bright = grain(100)
    b, dim = grain(1)
    c, _ = grain(1, longest=0.2, frames=4)
    assert a < b and c < 0.6 * b
    assert dim.seconds == pytest.approx(0.033) and dim.gain > bright.gain
    assert bright.lux == pytest.approx(100 * 0.5 / 0.3, rel=0.4)  # it takes what it sees for 30% grey


def _views(seed, n=4):
    """Busy made-up pictures, each seen by two cameras 2% of the width apart."""
    import cv2

    rng = np.random.default_rng(seed)
    for _ in range(n):
        g = sum(cv2.resize(rng.uniform(0, 1, (s, 2 * s)).astype(np.float32), (1320, 720), interpolation=cv2.INTER_CUBIC) for s in (8, 40, 120)) / 3
        g = np.clip(g, 0, 1)[..., None] * 60 * np.ones(3)
        yield g[:, 26:1306], g[:, :1280]


@pytest.mark.parametrize("dirt", [None, "fingerprint", "grease", "fog"])
def test_dirt_is_found_on_the_right_lens(dirt, tmp_path):
    eyes = [sensor.Eye(sensor.OV9282, (720, 1280), k, 3) for k in ("left", "right")]
    c, rng = LensCheck(tmp_path), np.random.default_rng(1)
    shots = list(_views(0))
    for i, pair in enumerate(shots):
        c.keep(f"dock {i}", {k: e.expose(x, rng)[0] for k, e, x in zip(("left", "right"), eyes, pair)})
    if dirt:
        eyes[0].set_dirt((dirt, 1.0), 3)
    for i, pair in enumerate(shots):
        a, b = (e.expose(x, rng)[0] for e, x in zip(eyes, pair))
        c.pair(a, b)
        c.seen_before(f"dock {i}", {"left": a, "right": b})
    got = {(r.lens, r.by): r.dirty for r in c.result()}
    assert got["left", "before"] is bool(dirt) 
    assert not got["right", "before"] and not got["right", "pair"] and (dirt or not got["left", "pair"])


def test_the_user_is_asked_to_clean_it_and_thanked():
    said = []
    bad = [Result("left", True, 0.3, 0.5, "top left", "pair"), Result("right", False, 0, 0, "", "pair")]
    assert tell(bad, lambda lv, text, key: said.append((lv, text, key)), lambda key, text: said.append(("clear", key))) == ["left"]
    asked = [x for x in said if x[0] == "needs you"]
    assert len(asked) == 1 and "left head camera" in asked[0][1] and asked[0][2] == "lens_left"
    assert ("clear", "lens_right") in said


@pytest.mark.parametrize("kind,too_little,enough", [("toggle", 2.0, 5.5), ("rocker", 3.0, 8.0), ("dimmer", 1.0, 4.0), ("button", 1.0, 5.0)])
def test_a_switch_takes_a_real_push_and_stays(kind, too_little, enough):
    s = ls.Switch("s", kind, (0, 0, 1), 0.0)
    m = mujoco.MjModel.from_xml_string(f'<mujoco><option timestep="0.002" integrator="implicitfast"/><worldbody>{s.mjcf()}</worldbody></mujoco>')
    for force, on in ((too_little, False), (enough, True)):
        d = mujoco.MjData(m)
        s.state = 0.0
        s.set(m, d)
        arm = {"toggle": ls.LEVER, "rocker": 0.8 * ls.ROCKER[1]}.get(kind, 1.0)
        for i in range(500):
            d.qfrc_applied[0] = 0
            s.step(m, d)
            d.qfrc_applied[0] += force * arm if 50 < i < 300 else 0
            mujoco.mj_step(m, d)
        assert (s.level() > 0.6) is on


@pytest.mark.parametrize("kind", [*ls.KINDS, *ls.NOT_SWITCHES])
@pytest.mark.parametrize("dist", [0.8, 1.3])
def test_switches_are_told_apart_and_from_an_outlet(kind, dist):
    s = ls.Switch("s", kind, (1.95, 0.05, 1.2), np.pi)
    m, d = room(s.mjcf())
    if kind in ls.KINDS:
        s.set(m, d)
    m.cam_pos[0] = [1.95 - dist, 0.15, 1.55]
    mujoco.mj_forward(m, d)
    cam = Camera(m, "head_cam", size=(1080, 1920), depth="none")
    got = [f for f in switches.find(cam.see(d), np.array([1.95, 0.0, 1.2]), [-1, 0, 0]) if f.sure]
    cam.close()
    if kind in ls.NOT_SWITCHES:
        assert not got
    else:
        assert [f.kind for f in got] == [kind]
        assert np.linalg.norm(got[0].pos - s.pos) < 0.02


@pytest.mark.parametrize("kind", ["button", "rocker"])
def test_a_plate_in_the_walls_own_colour_is_found_from_a_little_aside(kind):
    """Its outline is too faint by itself, so the clear inside has to make up for it."""
    s = ls.Switch("s", kind, (1.95, 0.05, 1.2), np.pi, rgb=(0.85, 0.85, 0.8))  # as the wall in ROOM
    m, d = room(s.mjcf())
    s.set(m, d, True)
    m.cam_pos[0] = [1.15, 0.2, 1.55]
    mujoco.mj_forward(m, d)
    cam = Camera(m, "head_cam", size=(1080, 1920), depth="none")
    got = [f for f in switches.find(cam.see(d), np.array([1.95, 0.0, 1.2]), [-1, 0, 0]) if f.sure]
    cam.close()
    assert [f.kind for f in got] == [kind]


def test_the_robot_finds_the_switch_and_turns_the_light_on_and_off(monkeypatch):
    """By camera, the whole skill, on a rocker. In the simulator's light, as real light takes minutes: for that see sim/lighting/README.md."""
    monkeypatch.delenv("HOMEBOT_LIGHT", raising=False)
    for k, v in dict(HOMEBOT_EYES="1", HOMEBOT_HEAD="oakd", HOMEBOT_ROBOT="tall_onepost").items():
        monkeypatch.setenv(k, v)
    from homebot.core import run_skill
    from homebot.scenes import SCENES
    from homebot.skills import load_candidates

    load_candidates()
    try:
        ctx, env, _ = SCENES["dark_room"].setup(1, None)
        got = run_skill(ctx, "need_light", dict(lux=30, switch="light_switch"))
        assert got.ok and env.props["light_switch"].level() > 0.9
        again = run_skill(ctx, "lights_back_off", {})
        assert again.ok and env.props["light_switch"].level() < 0.1
    finally:
        lighting.ROOM = lighting.BARE_WALL = None
        lighting.SWITCHES.clear()
