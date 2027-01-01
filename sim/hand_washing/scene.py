"""A kitchen counter with the sink and, next to it, the hand washing station.
On the other side of the sink, a rack with slip-on finger covers for dirty jobs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "sim", REPO / "robot", REPO / "robot" / "aharobot"):
    sys.path.insert(0, str(p))

from homebot.core import Check  # noqa: E402
from homebot.scenes import STRAY_CONTACT_N  # noqa: E402
from homebot.simple_env import OPTION, Rect, SimpleEnv, common_checks, make_context  # noqa: E402
from household import finger_covers, sink, wash_station  # noqa: E402

PROXIES = (
    "germs, grease, suds, drops and splashes are not simulated: a point on a finger counts as washed by how far bristles rubbed over it and how long it was under water",
    "brush and towel are a drag force; bristles reach what they can get to in a straight line",
    "the station is a design, not made; brush drag (5 N a finger) is assumed",
)
RACK_YAW = np.pi / 2  # its channels open towards the robot
LINE = 0.055  # m from the fingertips: what has to come clean (see where_dirt_lands.py)


def layout(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    j = (lambda s: 0.0) if seed == 0 else (lambda s: float(rng.uniform(-s, s)))
    side = 1 if seed % 2 == 0 else -1
    return dict(station=[side * (0.52 + j(0.05)), 0.20 + j(0.03), sink.TOP], yaw=j(0.06), lever_side=-side, rack=[-side * (0.55 + j(0.05)), 0.24 + j(0.03), sink.TOP], start=[j(0.5), -1.2 + j(0.2), np.pi / 2 + j(0.5)])


def build(lay, cells):
    s = lay["station"]
    return f"""<mujoco model="hand_washing">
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
{wash_station.station("wash_station", s, lay["yaw"], cells)}
{finger_covers.rack("cover_rack", lay["rack"], RACK_YAW)}
{finger_covers.covers(rack=lay["rack"], yaw=RACK_YAW)}
<body name="rack_view" pos="{lay["rack"][0]} {lay["rack"][1]} {lay["rack"][2] + 0.06}"/>
<camera name="rack_cam" pos="{lay["rack"][0] + 0.30} {lay["rack"][1] - 0.45} {lay["rack"][2] + 0.30}" mode="targetbody" target="rack_view" fovy="40"/>
<body name="view" pos="{s[0]} {s[1]} {s[2] + 0.08}"/>
<camera name="close" pos="{s[0] + 0.45} {s[1] - 0.60} {s[2] + 0.55}" mode="targetbody" target="view" fovy="45"/>
<camera name="overview" pos="{s[0] - 1.5} -1.9 1.9" mode="targetbody" target="view" fovy="55"/>
</worldbody><contact>{finger_covers.exclude()}</contact></mujoco>"""


def setup(seed, run_dir=None, cells=None, station_off=(0, 0)):
    cells = tuple(cells or ("soap", "rinse", "sanitizer", "towel"))
    lay = layout(seed)
    env = SimpleEnv(build(lay, cells), start=lay["start"], seed=seed, robot_parts=[finger_covers.add_faces], footprints=[Rect((0, 1.0), (1.2, 1.0)), Rect((0, 1.63), (2.2, 1.0))])
    env.props["wash"] = wash_station.Wash(env, "wash_station", cells)
    env.hooks.append(env.props["wash"])
    it = wash_station.item("wash_station", lay["station"], lay["yaw"], cells)
    ctx = make_context(env, sink.items(lay["lever_side"]) + [it, *finger_covers.items(pos=lay["rack"], yaw=RACK_YAW)], run_dir, cameras=("overview", "close"), video_cams=("overview", "close"), layout=lay)
    if env.belief is not None:  # its map is centimetres out, and it has to look
        rng = np.random.default_rng([seed, 7])
        for body in ("wash_station", "cover_rack"):
            ctx.world.b.believe(body, *(np.array((0.015, 0.015, 0.05)) * rng.standard_normal(3)))
        for c in ("cover_left", "cover_right"):  # it goes by the rack: the covers themselves are not on its map, so its planner doesn't know of them
            ctx.world.forget(c)
        finger_covers.find_tray(ctx.world)
    env.robot.wait(0.3)
    return ctx, env, ctx.rec


def _hand(s):
    def fn(ctx):
        w = ctx.memory["env"].props["wash"]
        a = w.summary(s, LINE)
        ok = a["scrubbed"] >= 0.95 and a["rinsed"] >= 0.99 and a["dried"] >= 0.85
        return Check(f"{ {'r': 'right', 'l': 'left'}[s]}_washed", ok, a, "95% scrubbed, 99% rinsed, 85% dried", "sim_state", f"finger surface up to {1e3 * LINE:.0f} mm from the tips",
                     real_robot="coloured or UV paste on the fingers, and a picture after the wash")
    return fn


def _motor_dry(ctx):
    w = ctx.memory["env"].props["wash"]
    g = {s: round(1e3 * w.palm_gap[s], 1) for s in "rl"}
    return Check("motor_stays_dry", min(g.values()) >= 15, g, 15, "sim_state", "mm of air between the water and the underside of the palm", real_robot="a splash guard under the palm")


CHECKS = {"right_washed": _hand("r"), "left_washed": _hand("l"), "motor_stays_dry": _motor_dry, **common_checks()}


def _stray(ctx):
    """Fingers may press on the covers and on the rack that holds them; the palm and arm may not."""
    c = common_checks()["no_stray_contact"](ctx)
    c.value = [r for r in c.value if not ("gripper" in (r["part"] or "") and str(r["touched"]).startswith("cover_"))]
    c.passed = not any(r["peak_n"] >= STRAY_CONTACT_N for r in c.value)
    return c


CHECKS["no_stray_contact"] = _stray
