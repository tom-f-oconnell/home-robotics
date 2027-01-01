"""A dark room with a light switch by the door, for homebot: find the switch, work it, and see that it got light.

    HOMEBOT_ROBOT=tall_onepost python -m homebot.run turn_on_light ...
    HOMEBOT_LIGHT=night HOMEBOT_LAMP=300 HOMEBOT_EYES=1 ...      # by camera in real light, with the robot's own lamp

The kind of switch goes by the seed: toggle, rocker, dimmer, button. On the same wall are an outlet, a thermostat and a picture.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "robot"), str(REPO / "sim" / "household")) if p not in sys.path]
import light_switch as ls  # noqa: E402
from vision import lighting  # noqa: E402

from homebot.core import Check  # noqa: E402
from homebot.simple_env import OPTION, Rect, SimpleEnv, common_checks, make_context  # noqa: E402

L, W, H = 4.0, 3.6, 2.5  # the room
DOOR = 0.86  # m wide, in the wall at y = W / 2


def layout(seed):
    rng = np.random.default_rng(2000 + seed)
    door = rng.uniform(-0.9, -0.2)  # its right edge, seen from inside
    sw = ls.Switch("light_switch", ls.KINDS[seed % 4], (door + rng.uniform(0.13, 0.28), W / 2, rng.uniform(1.10, 1.28)), -math.pi / 2)
    others = [ls.Switch("outlet", "outlet", (sw.pos[0] + rng.uniform(0.3, 0.5), W / 2, rng.uniform(1.05, 1.15) if seed % 3 == 0 else 0.35), -math.pi / 2),
              ls.Switch("thermostat", "thermostat", (sw.pos[0] + rng.uniform(0.15, 0.3), W / 2, 1.50), -math.pi / 2)]
    start = (rng.uniform(-0.5, 0.8), rng.uniform(-0.6, 0.0), math.pi / 2 + rng.uniform(-0.6, 0.6))
    return rng, door, sw, others, start


def build(seed):
    rng, door, sw, others, start = layout(seed)
    wall = " ".join(f"{v:.3f}" for v in rng.uniform([0.80, 0.78, 0.70], [0.93, 0.92, 0.90]))
    t, x = 0.03, sw.pos[0] + rng.uniform(0.75, 1.0)
    g = []
    def box(name, lo, hi, rgba):
        c, h = (np.add(lo, hi)) / 2, np.subtract(hi, lo) / 2
        g.append(f'<body name="{name}" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}"><geom type="box" size="{h[0]:.4f} {h[1]:.4f} {h[2]:.4f}" rgba="{rgba} 1"/></body>')
    box("wall_left", (-L / 2, W / 2, 0), (door - DOOR, W / 2 + 2 * t, H), wall)
    box("wall_right", (door, W / 2, 0), (L / 2, W / 2 + 2 * t, H), wall)
    box("wall_over", (door - DOOR, W / 2, 2.05), (door, W / 2 + 2 * t, H), wall)
    for k, (a, b) in enumerate(((door - DOOR - 0.07, door - DOOR), (door, door + 0.07))):
        box(f"frame{k}", (a, W / 2 - 0.012, 0), (b, W / 2, 2.12), "0.95 0.95 0.94")
    box("wall_side_a", (-L / 2 - 2 * t, -W / 2, 0), (-L / 2, W / 2, H), wall)
    box("wall_side_b", (L / 2, -W / 2, 0), (L / 2 + 2 * t, W / 2, H), wall)
    box("wall_back", (-L / 2, -W / 2 - 2 * t, 0), (L / 2, -W / 2, H), wall)
    box("ceiling", (-L / 2, -W / 2, H), (L / 2, W / 2, H + 0.05), "0.92 0.92 0.91")
    box("hall", (-L / 2, W / 2 + 1.0, 0), (L / 2, W / 2 + 1.05, H), "0.7 0.68 0.62")
    box("picture", (x - 0.2, W / 2 - 0.02, 1.2), (x + 0.2, W / 2, 1.75), "0.25 0.3 0.45")
    xml = f"""<mujoco model="dark room">{OPTION}
  <visual><global offwidth="1280" offheight="960"/><headlight ambient="0.45 0.45 0.45" diffuse="0.45 0.45 0.45"/></visual>
  <asset><texture name="floor" type="2d" builtin="checker" rgb1="0.72 0.60 0.45" rgb2="0.67 0.56 0.42" width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="10 4"/></asset>
  <worldbody><light pos="0 0 2.4" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" friction="0.5 0.005 0.0001"/>
    <camera name="overview" pos="{sw.pos[0] + 1.2:.3f} 0.3 1.75" xyaxes="0.78 0.62 0 -0.2 0.25 0.95" fovy="52"/>
    {"".join(g)}{sw.mjcf()}{"".join(o.mjcf() for o in others)}
  </worldbody></mujoco>"""
    return xml, sw, others, start


def item_of(sw, known=True):
    return dict(id="light_switch", name="light switch by the door", kind="fixture", sim_body=sw.name, size_m=[0.006, 0.07, 0.114],
                switch=dict(kind=sw.kind), location=dict(pos=[float(v) for v in sw.pos], yaw_deg=math.degrees(sw.yaw), known=known),
                uses=["turn the room's light on and off"])


def setup(seed=0, run_dir=None, robot=None, eyes=None):
    seed = seed or 0
    xml, sw, others, start = build(seed)
    lighting.ROOM = ((-L / 2, -W / 2, 0.0), (L / 2, W / 2, H))
    lighting.BARE_WALL = 1
    wall = [Rect((0, W / 2 + 0.5), (L / 2, 0.5)), Rect((0, -W / 2 - 0.5), (L / 2, 0.5)), Rect((-L / 2 - 0.5, 0), (0.5, W)), Rect((L / 2 + 0.5, 0), (0.5, W))]
    env = SimpleEnv(xml, start=start, footprints=wall, robot=robot, seed=seed, eyes=eyes, margin=0.05)
    sw.set(env.model, env.data)
    env.hooks.append(sw.step)
    env.props["light_switch"] = sw
    env.props["light_meter"] = lambda: 0.5 + 100 * sw.level()  # for runs without real light
    lighting.SWITCHES["main"] = sw.level
    if env.belief is not None:  # it was noted down when the home was mapped, and that is off by up to 20 cm
        rng = np.random.default_rng(3000 + seed)
        env.belief.bm.body_pos[env.model.body(sw.name).id] += [rng.uniform(-0.2, 0.2), 0, rng.uniform(-0.04, 0.04)]
    ctx = make_context(env, [item_of(sw)], run_dir)
    return ctx, env, ctx.rec


def _light_on(ctx):
    sw = ctx.memory["env"].props["light_switch"]
    return Check("light_on", sw.level() > 0.6, round(sw.level(), 2), 0.6, "sim_state", real_robot="the head camera's own light reading")


def _others_untouched(ctx):
    seen = {k: round(v["peak_n"], 1) for k, v in (ctx.robot.other_contact or {}).items() if k[1] in ("outlet", "thermostat", "picture")}
    return Check("nothing_else_touched", not seen, {str(k): v for k, v in seen.items()}, source="sim_state", real_robot="wrist camera")


def _gentle(ctx):
    top = max([v["peak_n"] for k, v in (ctx.robot.other_contact or {}).items() if k[1].startswith("light_switch")] or [0.0])
    return Check("gentle", top < 30, round(top, 1), 30, "sim_state", "N on the switch", real_robot="motor current")


CHECKS = {"light_on": _light_on, "nothing_else_touched": _others_untouched, "gentle": _gentle, "no_self_contact": common_checks()["no_self_contact"]}
PROXIES = ("how hard the switches are to move, and their snap, are guesses", "the wall is exactly flat and where the map has it")
