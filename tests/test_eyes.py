"""The robot going by what it believes (homebot/eyes.py)."""
import numpy as np
import pytest

from homebot import eyes
from homebot.simple_env import OPTION, SimpleEnv, make_context

XML = f"""<mujoco>{OPTION}<worldbody><light pos="0 0 3"/><geom name="floor" type="plane" size="4 4 0.1"/>
<body name="cup" pos="0.9 0 0.051"><freejoint/><geom type="cylinder" size="0.04 0.05" mass="0.2"/></body>
<body name="lid" pos="0.9 0 0.107"><freejoint/><geom type="cylinder" size="0.04 0.005" mass="0.02"/></body>
<body name="toy" pos="1.5 0.5 0.03"><freejoint/><geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
<body name="tap" pos="2 0 0.5"><joint name="knob" type="hinge" axis="0 0 1"/><geom type="box" size="0.05 0.01 0.01" mass="0.1"/></body>
</worldbody></mujoco>"""


@pytest.fixture(params=["tall_onepost", "pitch_onepost"])
def ctx(request):
    env = SimpleEnv(XML, robot=request.param, eyes=True, seed=3)
    items = [dict(id="cup", sim_body="cup", location=dict(pos=[0.9, 0, 0], known=True), attached_bodies=["lid"]),
             dict(id="toy", sim_body="toy", location=dict(known=False))]
    return make_context(env, items, loose=("toy",))


def test_starts_a_little_wrong_and_what_was_never_seen_is_not_there(ctx):
    w = ctx.world
    off = w.pose("cup")[0] - ctx.truth.pose("cup")[0]
    assert 0.002 < np.hypot(*off[:2]) < 0.15
    assert np.allclose(w.pose("lid")[0] - w.pose("cup")[0], [0, 0, 0.056], atol=2e-3)  # its lid came along
    assert w.loose_objects() == [] and not w.known("toy") and w.pose("toy")[0][2] < -1
    assert ctx.truth.pose("toy")[0][2] > 0


def test_belief_changes_only_by_looking(ctx):
    w, b = ctx.world, ctx.memory["env"].belief
    w.place("cup", *ctx.truth.pose("cup"))
    before = w.pose("cup")[0]
    b.d.qpos[b.seven[w._nth("cup")][0]] += 0.2  # somebody moves it
    ctx.robot.wait(0.05)
    assert np.allclose(w.pose("cup")[0], before)
    assert abs(ctx.truth.pose("cup")[0][0] - before[0]) > 0.15
    w.finders["cup"] = lambda frames, item, guess: (guess[0] + [0.2, 0, 0], guess[1])
    w.calibrate = lambda: None  # no head camera to work out here
    assert w.look("cup", size=(360, 640)) == {"cup": True}
    assert np.allclose(w.pose("cup")[0], before + [0.2, 0, 0])
    assert np.allclose(w.pose("lid")[0][:2], w.pose("cup")[0][:2], atol=2e-3)
    assert "cup" in w.seen


def test_a_held_thing_follows_the_hand_with_its_believed_offset(ctx):
    w, b = ctx.world, ctx.memory["env"].belief
    k = w._nth("cup")
    p, R = ctx.robot.tcp_pose("right")
    w.place("cup", p + [0.003, 0, 0], np.eye(3))
    b.held = {k: "r"}
    b._places()
    b.at = b.at + [0.1, 0, 0]  # the base believes it has moved
    b._places()
    assert np.allclose(w.pose("cup")[0], p + [0.103, 0, 0], atol=1e-6)
    b.held = {}  # a finger lost touch for a moment: it's still in the hand
    b.at = b.at + [0.1, 0, 0]
    b._places()
    assert np.allclose(w.pose("cup")[0], p + [0.203, 0, 0], atol=1e-6)
    b.d.time += 1.1 * eyes.GRIP_LASTS
    b._places()
    b.at = b.at + [0.1, 0, 0]
    b._places()
    assert np.allclose(w.pose("cup")[0], p + [0.203, 0, 0], atol=1e-6)  # left where it was let go


def test_wheels_drift_and_knobs_stay_as_believed(ctx):
    b = ctx.memory["env"].belief
    start = b.off()
    ctx.robot.drive_to(-0.5, 0.0, 0.0)
    assert np.hypot(*(b.off() - start)[:2]) > 1e-4
    assert np.hypot(*(np.array(ctx.robot.base_pose()[:2]) - [-0.5, 0])) < 0.02
    b.d.qpos[b.other["knob"]] = 0.5
    ctx.robot.wait(0.01)
    assert ctx.robot.d.joint("knob").qpos[0] == 0
    ctx.world.feel("knob")
    ctx.robot.wait(0.01)
    assert abs(ctx.robot.d.joint("knob").qpos[0]) > 0.4


def test_off_by_default():
    env = SimpleEnv(XML, robot="tall_onepost", eyes=False)
    c = make_context(env, [])
    assert env.belief is None and c.world is c.truth


@pytest.mark.parametrize("at", [(1.0, 0.0, 0.0), (0.6, -1.2, 0.0), (0.8, 1.0, 0.1)])
def test_turns_the_head_to_a_thing_at_its_side(ctx, at):
    w = ctx.world
    w.turn_to(at)
    c = w.m.camera("head_cam").id
    q = w.d.cam_xmat[c].reshape(3, 3).T @ (np.array(at) - w.d.cam_xpos[c])
    assert -q[2] > 0 and np.hypot(q[0], q[1]) < 0.12 * -q[2]
    assert w.d.cam_xmat[c].reshape(3, 3)[2, 1] > 0  # the right way up


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_a_colour_finder_leaves_out_what_the_robots_own_arm_hides(robot):
    from homebot.eyes import ColourFinder

    env = SimpleEnv(XML, robot=robot, eyes=True, seed=3)
    w = make_context(env, [dict(id="cup", sim_body="cup", location=dict(pos=[0.9, 0, 0], known=True))]).world
    f = ColourFinder(w, "cup", lambda c: c[..., 0] > 0)
    eye = w.d.cam_xpos[w.m.camera("head_cam").id].copy()
    hand = w.d.site("r_tcp").xpos.copy()
    wrist = w.d.xpos[w.m.body("link_r5").id].copy()
    behind = eye + 1.3 * (wrist - eye)
    beside = hand + [0.0, -1.0, 0.0]
    clear = f._clear(eye, np.array([behind, beside]))
    assert not clear[0] and clear[1]


def test_a_landmark_corrects_the_robots_own_place(ctx):
    """An item set as the anchor stays where it was first seen; seeing it elsewhere means the base has drifted."""
    w = ctx.world
    import belief as bl

    item = "cup"
    b = w.b.m.body(w.body(item)).id
    w.finders[item] = lambda frames, i, guess: bl.move(w.b.E, w.b.d.xpos[b], w.b.d.xmat[b].reshape(3, 3))  # a perfect camera
    w.calibrate = lambda *a, **k: None
    w.anchor = item
    assert w.look(item, turn=False, size=(360, 640))[item]
    place, off = w.pose(item)[0], w.b.off()
    w.b.at = w.b.at + [0.05, -0.03, 0.03]
    w.b.refresh()
    assert w.miss(item)[0] > 20
    assert w.look(item, turn=False, size=(360, 640))[item]
    np.testing.assert_allclose(w.pose(item)[0], place, atol=1e-6)
    np.testing.assert_allclose(w.b.off()[:2], off[:2], atol=2e-3)
    assert abs(w.b.off()[2] - off[2]) < 2e-3
    assert w.miss(item)[0] < 1


def test_a_round_thing_with_a_profile_is_found_by_it(ctx):
    """No finder needed: its outline in the tool list is enough."""
    w = ctx.world
    it = ctx.tools.get("cup")
    it["profile"], it["size_m"] = [[0.0, 0.04], [0.102, 0.04]], [0.08, 0.08, 0.102]
    w.calibrate = lambda *a, **k: None
    p, R = w.pose("cup")
    foot = [0, 0, 0.051]
    w.b.mounts["head_cam"] = np.zeros(3), np.zeros(3)  # the camera sits as it should
    # its own origin is at the bottom for this
    w.place("cup", p + [0.02, -0.02, 0], R)
    w.finders["cup"] = lambda f, i, g: (lambda o: o and (o[0] + foot, o[1]))(w._round(f, i, (g[0] - foot, g[1])))
    w.finders["cup"].size = w._round.size
    w.shows = lambda *a, **k: 1.0
    assert w.look("cup")["cup"]
    assert w.miss("cup")[0] < 8, w.miss("cup")
