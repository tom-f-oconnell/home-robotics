"""Washing the robot's fingers at the kitchen sink: a brush tub in the sink, the tap, a bottle of dish soap and a kitchen towel."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "sim", REPO / "robot", REPO / "robot" / "aharobot"):
    sys.path.insert(0, str(p))

from homebot.core import Check  # noqa: E402
from homebot.scenes import STRAY_CONTACT_N  # noqa: E402
from homebot.simple_env import OPTION, Rect, SimpleEnv, common_checks, make_context  # noqa: E402
from household import sink, sink_wash  # noqa: E402

PROXIES = (
    "germs, grease, suds, drops and splashes are not simulated: a point on a finger counts as washed by how far bristles rubbed over it with soap in the water, and how long it was in clean water after that",
    "water is a level and a share of soap worked out from the tap's flow, well mixed",
    "the towel is a chain of five soft blocks, as wide as a bunched towel; only the fingers' gripping faces get wiped, the rest dries in the air",
    "the brush tub is a design, not made; brush drag (5 N a finger), pump force (6 to 12 N) and towel friction are assumed",
)
LINE = 0.055  # m from the fingertips


def layout(seed: int) -> dict:
    rng = np.random.default_rng(1000 + seed)
    j = (lambda s: 0.0) if seed == 0 else (lambda s: float(rng.uniform(-s, s)))
    side = 1 if seed % 2 == 0 else -1
    return dict(side=side, lever_side=-side, towel_x=side * (0.45 + j(0.05)), soap_dy=j(0.015), start=[j(0.5), -1.2 + j(0.2), np.pi / 2 + j(0.5)])


def build(lay, insert=False):
    x = lay["side"] * sink_wash.TUB_X
    return f"""<mujoco model="sink_washing">
<compiler angle="degree"/>{OPTION}
<size memory="200M"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/><quality shadowsize="4096"/></visual>
<asset><texture name="floor" type="2d" builtin="checker" rgb1="0.72 0.62 0.5" rgb2="0.69 0.59 0.47" width="200" height="200"/>
<material name="floor" texture="floor" texrepeat="12 12"/></asset>
<worldbody>
<light pos="0 -1.5 3" dir="0 0.4 -1" diffuse="0.5 0.5 0.5"/>
<geom name="floor" type="plane" size="5 5 0.1" material="floor" friction="1 0.01 0.001"/>
<geom name="wall" type="box" size="2.2 0.03 1.2" pos="0 {sink.DEPTH + 0.03} 1.2" rgba="0.9 0.9 0.87 1"/>
{sink.counter(lever_side=lay["lever_side"])}
{sink_wash.parts(lay["side"], lay["towel_x"], lay["soap_dy"], insert)}
<body name="view" pos="{x * .8} 0.28 {sink.TOP - 0.05}"/>
<camera name="close" pos="{x * .8 - lay["side"] * 0.15} -0.45 {sink.TOP + 0.75}" mode="targetbody" target="view" fovy="45"/>
<camera name="overview" pos="{-lay["side"] * 1.5} -1.9 1.9" mode="targetbody" target="view" fovy="50"/>
</worldbody><contact>{sink_wash.excludes()}</contact></mujoco>"""


def setup(seed, run_dir=None, insert=False):
    lay = layout(seed)
    env = SimpleEnv(build(lay, insert), start=lay["start"], seed=seed, footprints=[Rect((0, 1.0), (1.2, 1.0)), Rect((0, 1.63), (2.2, 1.0))])
    env.props["wash"] = (sink_wash.InsertWash if insert else sink_wash.SinkWash)(env)
    env.hooks.append(env.props["wash"])
    ctx = make_context(env, sink.items(lay["lever_side"]) + sink_wash.items(lay["side"], lay["towel_x"], lay["soap_dy"], insert), run_dir, cameras=("overview", "close"), video_cams=("overview", "close"), layout=lay)
    for w in {id(x): x for x in (ctx.world, ctx.truth)}.values():
        w.joint_deg = lambda item: float(np.degrees(env.data.joint(ctx.tools.get(item)["sim_joint"]).qpos[0]))
    if env.belief is not None:
        ctx.world.joint_deg = lambda item: float(np.degrees(ctx.world.b.joint[ctx.tools.get(item)["sim_joint"]]))  # where its own hand left it
        rng = np.random.default_rng([seed, 7])
        ctx.world.b.believe("sink_insert" if insert else "brush_tub", *(np.array((0.015, 0.015, 0.05)) * rng.standard_normal(3)))
        sink_wash.find_tub(ctx.world, "sink_insert" if insert else "brush_tub")
    env.robot.wait(0.3)
    return ctx, env, ctx.rec


def _hand(s):
    def fn(ctx):
        a = ctx.memory["env"].props["wash"].summary(s, LINE)
        ok = a["scrubbed"] >= 0.95 and a["rinsed"] >= 0.99 and a["dried"] >= 0.85
        return Check(f"{ {'r': 'right', 'l': 'left'}[s]}_washed", ok, a, "95% scrubbed, 99% rinsed, 85% of the gripping faces wiped", "sim_state",
                     f"finger surface up to {1e3 * LINE:.0f} mm from the tips", real_robot="coloured or UV paste on the fingers, and a picture after the wash")
    return fn


def _motor_dry(ctx):
    w = ctx.memory["env"].props["wash"]
    g = {s: (round(1e3 * w.palm_gap[s], 1), round(1e3 * w.stream_gap[s])) for s in "rl"}
    return Check("motor_stays_dry", all(a >= 15 and b >= 30 for a, b in g.values()), g, "15, 30", "sim_state", "mm of air from the standing water, and from the stream sideways, to the palm and wrist", real_robot="a splash guard under the palm")


def _tap_shut(ctx):
    w = ctx.memory["env"].props["wash"]
    left = float(np.degrees(ctx.memory["env"].data.joint("tap_lever").qpos[0]))
    return Check("tap_shut", left < 3, {"deg": round(left, 1), "litres_used": round(w.used / 1e3, 1)}, 3, "sim_state", real_robot="camera: no stream")


def _stray(ctx):
    c = common_checks()["no_stray_contact"](ctx)
    c.value = [r for r in c.value if not ("gripper" in (r["part"] or "") and str(r["touched"]).startswith(("towel", "soap", "tap_lever")))]
    c.passed = not any(r["peak_n"] >= STRAY_CONTACT_N for r in c.value)
    return c


CHECKS = {"right_washed": _hand("r"), "left_washed": _hand("l"), "motor_stays_dry": _motor_dry, "tap_shut": _tap_shut, **common_checks()}
CHECKS["no_stray_contact"] = _stray
