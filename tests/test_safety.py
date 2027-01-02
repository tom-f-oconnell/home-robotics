import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot" / "aharobot"), str(ROOT / "sim" / "safety")]
import variants  # noqa: E402


def names(m):
    return {m.geom(i).name for i in range(m.ngeom)}


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost", "tall_onepost_tray"])
def test_cover_is_optional(robot, monkeypatch):
    monkeypatch.delenv("HOMEBOT_COVER", raising=False)
    assert not any(n.startswith("cover") for n in names(variants.make_spec(robot).compile()))
    monkeypatch.setenv("HOMEBOT_COVER", "1")
    on = names(variants.make_spec(robot).compile())
    assert "cover_skirt" in on and ("cover_roof" in on) == (not robot.endswith("tray"))
    assert "cover_skirt" not in names(variants.make_spec(robot, cover=False).compile())


def test_a_cat_does_not_settle_on_the_cover():
    import settle

    assert settle.run("tall_onepost", False, 0.3, n=12)[0] >= 3
    assert settle.run("tall_onepost", True, 0.3, n=12)[0] <= 1


def test_ending_a_chore_safely():
    sys.path.insert(0, str(ROOT))
    from homebot import safe_state as s

    plan = s.AbortPlan("sharp", 0.2, [s.Spot("rack", (0.9, 0.0), 8.0), s.Spot("counter", (-0.9, 0.0), 14.0)])
    assert s.may_start(plan, 300)[0] and not s.may_start(plan, 50)[0]
    assert not s.may_start(s.AbortPlan("sharp", 0.2, []), 300)[0]
    assert not s.may_start(s.AbortPlan("plain", 5.1, plan.spots), 300)[0]
    assert s.next_action(plan, [], 300).spot.name == "rack"
    assert s.next_action(plan, [s.Being((1.8, 0.0))], 300).spot.name == "counter"  # somebody behind the rack: the other side
    assert s.next_action(plan, [s.Being((1.8, 0.0)), s.Being((-1.8, 0.0))], 300).what == "hold"
    assert s.next_action(plan, [s.Being((0.5, 1.9), (0.0, -1.0))], 300).what != "put_down"  # on the way here
    held = s.next_action(plan, [s.Being((0.5, 0.5))], 300)
    assert (held.what, held.alert) == ("hold", "alarm")
    assert s.next_action(plan, [s.Being((0.5, 0.5))], 5).what == "lower"


def test_cover_leaves_room_for_turned_casters():
    import numpy as np

    for line, caster_x, caster_y in ((variants.COVER_OUTLINE, -0.4625, 0.2125), (variants.COVER_OUTLINE_AXLE, -0.5714, 0.1765)):  # where they swivel
        p = np.array([(x, y) for x, y in line] + [(line[-1][0], 0.0)])
        c = np.array([caster_x, caster_y])
        for a, b in zip(p[:-1], p[1:]):
            s = np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            assert np.hypot(*(a + s * (b - a) - c)) > 0.0975 + 0.015 + 0.003  # its sweep, what the skirt gives, a little air


def test_safety_boxes_keep_clear_of_the_battery_and_electronics():
    from robot.cad import safety

    # spaces kept for the battery, weights, electronics, lift drivers and 12 V converter: x, y, z from and to
    kept = (((-.39, .032, .05), (-.12, .22, .29)), ((-.285, -.22, .05), (-.115, -.032, .15)), ((-.40, -.235, .177), (-.12, -.035, .30)),
            ((-.525, .055, .177), (-.405, .235, .23)), ((-.525, -.235, .177), (-.405, -.055, .26)))
    for p in safety.parts():
        if p.kind in ("box", "switch") and p.on == "base_link":
            assert not any(all(p.lo[k] < hi[k] and lo[k] < p.hi[k] for k in range(3)) for lo, hi in kept), p.name


def _standing_robot(**kw):
    import mujoco
    from aharobot_utils import Controller
    from safe_stop import SafeStop

    m = variants.make_spec("tall_onepost").compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost")
    mujoco.mj_forward(m, d)
    c = Controller(m, d)
    c.safety = SafeStop(c, **kw)
    return c


def _wave(c, seconds=1.0):
    import numpy as np

    q = np.array([c.d.ctrl[a] for a in c.aids["r"]])
    q[1] += 0.4
    c.move_joints("r", q, seconds, transit=False)
    return c.d.time


def test_a_chore_goes_on_as_usual_alone_and_waits_for_somebody_at_the_hand():
    from safe_stop import Seen

    assert abs(_wave(_standing_robot()) - 1.0) < 0.01  # nobody there: no slower

    hand = []
    c = _standing_robot(beings=lambda t: [Seen("person", tuple(hand))] if 0.3 < t < 4.0 else [])
    hand += list(c.d.site("r_tcp").xpos[:2] + [0.3, 0.0])
    t = _wave(c)
    assert 4.3 < t < 6.0 and 3.0 < c.safety.wait_s < 4.5  # held still until they had gone, then finished


def test_a_low_battery_ends_the_chore_but_not_halfway_into_the_rack():
    import pytest
    from safe_stop import StopChore

    c = _standing_robot(wh_left=50.0)
    with pytest.raises(StopChore, match="battery"):
        _wave(c)
    c = _standing_robot(wh_left=50.0)
    c.safety.defer = lambda: True
    _wave(c)
    c.safety.wh = 5.0  # nearly nothing left: now it has to
    with pytest.raises(StopChore, match="battery"):
        _wave(c)


def test_the_wider_base_is_what_the_planners_keep_clear(monkeypatch):
    monkeypatch.delenv("HOMEBOT_COVER", raising=False)
    assert variants.base_extent() == variants.CHASSIS and len(variants.base_points()[0]) == 30
    monkeypatch.setenv("HOMEBOT_COVER", "axle")
    (x0, x1), (y0, y1) = variants.base_extent()
    xs, ys = variants.base_points()
    assert (x0, x1) == (xs.min(), xs.max()) and y1 == ys.max() == -y0 > variants.CHASSIS[1][1]


def test_the_phone_hears_of_an_alarm_after_a_minute_and_when_it_is_over():
    from homebot.alerts import Alerts
    from safe_stop import NotStarted, Seen, Spot

    near, phone = [], Alerts()
    c = _standing_robot(beings=lambda t: [Seen("cat", tuple(near))] if t < 70 else [], phone=phone, wh_left=900.0)
    near += list(c.d.site("r_tcp").xpos[:2])
    s = c.safety
    c.m.opt.timestep = 0.01
    for _ in range(50):  # have a look round first
        s._advance(0.0)
    s.holding, s.held = (lambda: True), ("chef_knife_0", "sharp", 0.2, "r")
    assert s.put_down([Spot("the counter", (near[0], near[1]), 5.0)], lambda spot: True) == "put down: the counter"
    assert [x[0] for x in phone.log] == ["alarm", "over", "needs you"] and "chef knife" in phone.log[0][2]
    assert s.alert == "none" and not any(a[0] == "alarm" for a in phone.active().values())

    s.wh, n = 5.0, len(phone.log)  # nearly empty: at once, and it stays until somebody has looked
    s.held, s.lower_here = ("glass_1", "glass", 0.3, "r"), lambda: None
    near[:] = list(c.d.site("r_tcp").xpos[:2])
    s.beings = lambda t: [Seen("cat", tuple(near))]
    c.d.time = 100.0
    s.now = [Seen("cat", tuple(near))]
    assert s.put_down([], lambda spot: False) == "lowered where it was"
    assert phone.log[n][0] == "alarm" and phone.active()["stop"][0] == "alarm"
    s.reset()
    assert phone.log[-1][0] == "over"
    with pytest.raises(NotStarted):
        s.item("chef_knife_0", "sharp", 0.2, "r")
    assert phone.log[-1][0] == "needs you"


def soft(monkeypatch, plan, arm=False):
    """The base drives, or the arm comes down, 2 s at a script's own speed onto something soft (3 N/mm). Returns N over 0.1 s and the plan.
    The soft thing never goes away, so the plan may also end by calling for a person, after GIVE_UP touches."""
    import mujoco
    import numpy as np
    import plan as safety_plan
    from aharobot_utils import Controller

    monkeypatch.setenv("HOMEBOT_COVER", "axle")
    monkeypatch.setenv("HOMEBOT_PLAN", plan)
    monkeypatch.setenv("HOMEBOT_DELAYS", "/nowhere")
    spec = variants.make_spec("tall_onepost")
    spec.option.timestep = 0.002
    b = spec.worldbody.add_body(name="soft", pos=[0.0, -0.42, 0.14] if arm else [0.75, 0, 0.12], gravcomp=1)
    b.add_joint(name="give", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1] if arm else [1, 0, 0], stiffness=3000, damping=40)
    b.add_geom(name="cat", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.06, 0.1] if arm else [0.06, 0.2, 0.1], mass=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    felt = []
    lift = m.joint("joint_r1").qposadr[0] if arm else None
    if arm:
        d.qpos[lift] = 0.25
    mujoco.mj_forward(m, d)
    c = Controller(m, d, on_step=lambda *_: felt.append(3000 * abs(d.qpos[m.joint("give").qposadr[0]])))
    for i in range(900):
        if arm:
            d.ctrl[c.aids["r"][0]] = max(0.0, 0.25 - 0.4 * i * 0.002)
        else:
            d.ctrl[m.actuator("base_x").id] = 0.4
        try:
            c.step()
        except safety_plan.Blocked:
            assert len(c.plan.log["touches"]) == safety_plan.GIVE_UP
            break
        if c.plan and c.plan.log["touches"]:
            break
    return np.convolve(felt, np.ones(50) / 50, "valid").max(), c.plan


@pytest.mark.parametrize("arm,feel", [(False, ""), (True, ""), (True, "mount")])
def test_whole_plan_keeps_a_push_gentle(monkeypatch, arm, feel):
    monkeypatch.setenv("HOMEBOT_ARM_FEEL", feel)
    assert soft(monkeypatch, "0", arm)[0] > 60
    force, plan = soft(monkeypatch, "1", arm)
    assert 0 < force < 20 and plan.log["touches"]


def test_limits_follow_the_delays(monkeypatch):
    sys.path.insert(0, str(ROOT))
    from homebot.limits import limits

    fast, slow = limits("oakd", {}), limits("pi", {})
    assert fast.far_enough(0.4) < slow.far_enough(0.4) and fast.base == slow.base  # a touch doesn't wait for the computer
    late = limits("oakd", {"touch_base": {"switch settles": [20, 80]}, "touch_arm": {"switch settles": [20, 80]}})
    assert late.base < 0.12 and late.arm_down < 0.14
    monkeypatch.setenv("HOMEBOT_ARM_FEEL", "mount")
    monkeypatch.delenv("HOMEBOT_AMPLIFIER", raising=False)
    slow, fast = limits("", {}).arm_down, limits("", {"amplifier": "ads1220"}).arm_down
    assert 0.15 < slow < 0.20 < 0.30 < fast  # the load cells' amplifier decides
    assert limits("", {"amplifier": "ads1220", "touch_mount": {"load cells and amplifier": [30, 50]}}).arm_down == slow  # measured counts more
    monkeypatch.setenv("HOMEBOT_ARM_FEEL", "")
    assert limits("oakd", {"touch_arm": {"switch settles": [20, 900]}}).arm_down == 0 and limits("", {"lift_brake": 0.1}).arm_down == 0


@pytest.mark.parametrize("plan", ["0", "1"])
def test_base_notices_a_hand_it_pushes_into_something(monkeypatch, plan):
    """The resting right hand, well in front of the skirt, is driven onto something soft (3 N/mm)."""
    import mujoco
    import numpy as np
    from aharobot_utils import Controller

    monkeypatch.setenv("HOMEBOT_COVER", "axle")
    monkeypatch.setenv("HOMEBOT_PLAN", plan)
    monkeypatch.setenv("HOMEBOT_DELAYS", "/nowhere")
    spec = variants.make_spec("tall_onepost")
    spec.option.timestep = 0.002
    probe = spec.compile()
    d = mujoco.MjData(probe)
    variants.set_home(probe, d, "tall_onepost", lift=0.1)
    mujoco.mj_kinematics(probe, d)
    x, y, z = d.site("r_tcp").xpos
    b = spec.worldbody.add_body(name="soft", pos=[x + 0.15, y, z], gravcomp=1)
    b.add_joint(name="give", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], stiffness=3000, damping=40)
    b.add_geom(name="cat", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.08, 0.08], mass=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", lift=0.1)
    mujoco.mj_forward(m, d)
    felt = []
    c = Controller(m, d, on_step=lambda *_: felt.append(3000 * abs(d.qpos[m.joint("give").qposadr[0]])))
    for _ in range(1000):
        d.ctrl[m.actuator("base_x").id] = 0.2
        c.step()
        if c.plan and c.plan.log["touches"]:
            break
    mean = np.convolve(felt, np.ones(50) / 50, "valid").max()
    if c.plan:  # it has backed off: standing and driving away are no second touch
        for v in (0.0, -0.05):
            for _ in range(750):
                d.ctrl[m.actuator("base_x").id] = v
                c.step()
        assert len(c.plan.log["touches"]) == 1
    assert mean > 40 if plan == "0" else 0 < mean < 20 and c.plan.log["touches"]


def test_an_old_reading_of_the_arm_is_not_a_touch(monkeypatch):
    """Something loads the arm while the base stands and is then gone. The next drive once felt a touch there, for good, and backed into a table."""
    import mujoco
    from aharobot_utils import Controller

    monkeypatch.setenv("HOMEBOT_COVER", "axle")
    monkeypatch.setenv("HOMEBOT_PLAN", "1")
    monkeypatch.setenv("HOMEBOT_DELAYS", "/nowhere")
    spec = variants.make_spec("tall_onepost")
    spec.option.timestep = 0.002
    m = spec.compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", lift=0.1)
    mujoco.mj_forward(m, d)
    c = Controller(m, d)
    c.step()  # the plan is made here
    load, dof = 0.0, c.dadr["r"][2]
    monkeypatch.setattr(type(c.plan), "_pushed_arm", _loaded(type(c.plan)._pushed_arm, dof, lambda: load))
    for load in (3.0, 0.0):
        for _ in range(750):  # 1.5 s
            c.step()
    for _ in range(500):
        d.ctrl[m.actuator("base_x").id] = 0.2
        c.step()
    assert not c.plan.log["touches"]


def _loaded(feel, dof, load):
    def f(self):
        was = self.ctrl.d.qfrc_constraint[dof]
        self.ctrl.d.qfrc_constraint[dof] = was + load()
        out = feel(self)
        self.ctrl.d.qfrc_constraint[dof] = was
        return out
    return f


@pytest.mark.parametrize("by_camera", [False, True])
def test_the_plan_locks_the_wheels_of_a_standing_robot(monkeypatch, by_camera):
    """100 N on the base. By camera the robot works on its own copy of the scene, and for a while only the copy's wheels were locked."""
    import mujoco
    import numpy as np
    from aharobot_utils import Controller
    from belief import Belief

    monkeypatch.setenv("HOMEBOT_COVER", "axle")
    monkeypatch.setenv("HOMEBOT_PLAN", "1")
    monkeypatch.setenv("HOMEBOT_DELAYS", "/nowhere")
    spec = variants.make_spec("tall_onepost")
    spec.option.timestep = 0.002
    m = spec.compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", lift=0.1)
    mujoco.mj_forward(m, d)
    b = Belief(m, d) if by_camera else None
    c = Controller(b.bm, b.bd) if b else Controller(m, d)
    c.run(0.5)
    was = d.qpos[m.joint("base_x").qposadr[0]]
    d.xfrc_applied[m.body("base_link").id, 0] = 100.0
    c.run(3.0)
    assert abs(d.qpos[m.joint("base_x").qposadr[0]] - was) < 0.002
