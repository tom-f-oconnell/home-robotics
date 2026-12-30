import pytest

from homebot.simple_env import OPTION, Rect, SimpleEnv, at_home_check, common_checks, make_context, rects_overlap

XML = f"""<mujoco>{OPTION}<worldbody><light pos="0 0 3"/><geom name="floor" type="plane" size="5 5 .1"/>
<body name="cup" pos="1 0 .05"><freejoint/><geom type="cylinder" size=".03 .05" mass=".1"/></body></worldbody></mujoco>"""


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_any_scene(robot):
    env = SimpleEnv(XML, robot=robot, footprints=[Rect((2, 0), (0.2, 0.2))])
    ctx = make_context(env, [dict(id="cup", sim_body="cup", location=dict(pos=[1, 0, 0.05]))])
    env.robot.wait(0.3)
    assert at_home_check("cup_home", "cup")(ctx).passed
    assert all(f(ctx).passed for f in common_checks().values())
    assert env.robot.keep_out(1.9, 0, 0) and not env.robot.keep_out(1.0, 0, 0)


def test_rects():
    assert rects_overlap(Rect((0, 0), (1, 1)), Rect((1.3, 0), (0.5, 0.5), 0.78))
    assert not rects_overlap(Rect((0, 0), (1, 1)), Rect((2.0, 0), (0.5, 0.5), 0.78))
