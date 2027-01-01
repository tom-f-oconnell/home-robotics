"""The litter corner for homebot: litter box, scoop on its stand, small trash can, robot.

Everything stands along one wall, with the floor to the left, right and front of the box free: a clump
near a wall of the box can only be scooped from the far side, and the arms have to stand there for it. Positions, clump sizes and depths vary with the seed.
The things themselves are in sim/household/ and know nothing about this scene.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "sim" / "household")) if p not in sys.path]
import litter_box as lb  # noqa: E402
import trash_can as tc  # noqa: E402

from homebot.core import Check  # noqa: E402
from homebot.eyes import sees  # noqa: E402
from homebot.simple_env import OPTION, Rect, SimpleEnv, common_checks, make_context  # noqa: E402
from homebot.skills.manipulation import yaw_of  # noqa: E402

WALL_Y = 0.40  # the wall behind the box, 20 cm from it: closer, the base cannot stand beside the box with its low (right) arm in line with the front of it
CAN_SPOT = (-0.48, -0.44)  # where the can goes for the job, seen from the box: off its front left corner


def layout(seed):
    rng = np.random.default_rng(1000 + (seed or 0))
    j = lambda s: float(rng.uniform(-s, s))  # noqa: E731
    lay = lb.Layout(box=(j(0.03), j(0.02), j(0.05)), lid_spot=(1.55 + j(0.03), -0.02 + j(0.03), 0.0),
                    stand=(-1.75 + j(0.02), 0.02 + j(0.02), math.pi / 2 + j(0.06)), clumps=lb.make_clumps(rng))
    can = (-0.95 + j(0.08), -0.85 + j(0.08), j(0.25))
    return lay, can, (j(0.1), -1.45 + j(0.05), math.pi / 2 + j(0.1)), rng


def build(seed, grains=lb.N_GRAINS):
    lay, can, start, rng = layout(seed)
    body, extra = tc.mjcf(can[:2], can[2])
    xml = f"""<mujoco model="litter corner">
  {OPTION}
  <visual><global offwidth="1280" offheight="960"/><headlight ambient="0.45 0.45 0.45" diffuse="0.45 0.45 0.45"/><quality shadowsize="2048"/></visual>
  <asset><texture name="floor" type="2d" builtin="checker" rgb1="0.72 0.66 0.58" rgb2="0.68 0.62 0.54" width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="10 10"/></asset>
  <worldbody>
    <light pos="0 -1.5 2.8" dir="0 0.3 -1" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" friction="0.5 0.005 0.0001"/>
    <geom name="wall" type="box" size="2.6 0.02 0.6" pos="0.0 {WALL_Y + 0.02} 0.6" rgba="0.86 0.88 0.9 1"/>
    <camera name="overview" pos="1.3 -2.5 2.0" xyaxes="0.80 0.60 0 -0.33 0.44 0.835" fovy="48"/>
    <camera name="box_cam" pos="0.15 -0.75 1.25" xyaxes="1 0 0 0 0.86 0.51" fovy="50"/>
    {lb.mjcf(lay, rng, grains)}
    {body}
  </worldbody>
  {extra}
</mujoco>"""
    return xml, lay, can, start


def setup(seed, run_dir=None, robot=None, grains=lb.N_GRAINS):
    xml, lay, can, start = build(seed, grains)
    bx, by, byaw = lay.box
    c, s = math.cos(byaw), math.sin(byaw)
    spot = (bx + c * CAN_SPOT[0] - s * CAN_SPOT[1], by + s * CAN_SPOT[0] + c * CAN_SPOT[1])
    feet = [Rect((bx, by), (lb.PAN[0] / 2, lb.PAN[1] / 2), byaw), Rect(lay.stand[:2], (0.13, 0.085), lay.stand[2]),
            Rect((0.0, WALL_Y + 0.02), (2.6, 0.02))]
    env = SimpleEnv(xml, start=start, footprints=feet, robot=robot, seed=seed)
    n = len(lay.clumps)
    env.props["bed"] = bed = lb.LitterBed(env.model, env.data, n)
    env.hooks += [bed, tc.LimpTape(env.model, env.data)]
    items = lb.tool_entries(lay) + tc.loop_entries()
    can_item = tc.tool_entry()
    can_item["location"].update(pos=[can[0], can[1], 0.0], yaw_deg=math.degrees(can[2]))
    can_item["spots"] = {"by_litter_box": {"pos": [spot[0], spot[1], 0.0], "on": "litter_box", "from_it": [*CAN_SPOT, 0.0]}}
    next(i for i in items if i["id"] == "litter_scoop")["location"]["stand"] = "scoop_stand"
    next(i for i in items if i["id"] == "litter_lid")["location"].update(on="litter_box", from_it=[0.0, 0.0, lb.PAN[2]], jiggle_m=0.008)
    clumps = [{"id": f"clump{i}", "name": "Clump of used litter", "kind": "waste", "location": {"known": True}, "sim_body": f"clump{i}",
               "size_m": [2 * v for v in q[3]]} for i, q in enumerate(lay.clumps)]
    ctx = make_context(env, items + [can_item] + clumps, run_dir, cameras=("overview", "box_cam", "head_cam"),
                       video_cams=("overview", "box_cam"), tracked=["scoop", "litter_lid", "trash_can"] + [f"clump{i}" for i in range(n)],
                       contact_bodies={"right": ["scoop", "litter_lid", "trash_can", "loop_left", "loop_right"]},
                       loose=[f"clump{i}" for i in range(n)],
                       layout={"box": lay.box, "can": can, "start": start, "clumps": [list(q[:3]) + [list(q[3])] for q in lay.clumps]})
    # The robot plans around loose grains as if they were not there.
    env.robot.wait(0.3)
    if sees(ctx):
        w = ctx.world
        for i in ("litter_box", "litter_scoop", "trash_can"):
            w.mislay(i)
        p, R = w.pose("litter_box")
        w.place("litter_lid", p + R @ [0, 0, lb.PAN[2]], R)  # it lies on its box
        tc.Finder(w)
        lb.add_finders(w)
        w.anchor = "litter_box"  # the robot's map of this room has nothing else that stays put
        env.footprints[0] = lambda: Rect(tuple(w.pose("litter_box")[0][:2]), (lb.PAN[0] / 2, lb.PAN[1] / 2), yaw_of(w.pose("litter_box")[1]))
    ctx.memory["grains0"] = grains
    return ctx, env, ctx.rec


# ------------------------------------------------------------------- final checks
def _clumps_out(ctx):
    names = [i for i in ctx.tools.items if i.startswith("clump")]
    where = {c: "trash can" if ctx.world.inside(c, "trash_can") else "litter box" if ctx.world.inside(c, "litter_box") else "elsewhere"
             for c in names}
    return Check("clumps_in_trash", all(v == "trash can" for v in where.values()), where, "all in the trash can", "sim_state",
                 real_robot="head camera over the box after sifting; weight of the can")


def _grains(ctx):
    m, d = ctx.robot.m, ctx.robot.d
    out = {"litter box": 0, "trash can": 0, "spilled": 0}
    for i in range(ctx.memory["grains0"]):
        b = f"grain{i}"
        k = "litter box" if ctx.world.inside(b, "litter_box") else "trash can" if ctx.world.inside(b, "trash_can") else "spilled"
        out[k] += 1
    return out


def _litter_kept(ctx):
    n = _grains(ctx)
    total = max(1, sum(n.values()))
    return Check("clean_litter_kept", n["trash can"] <= 0.1 * total and n["spilled"] <= 0.03 * total, n,
                 "of the loose grains, at most 10% thrown away and 3% spilled", "sim_state", real_robot="camera view of the floor around the box")


def _lid_on(ctx):
    p, R = ctx.world.pose("litter_box")
    q, S = ctx.world.pose("litter_lid")
    e = R.T @ (q - p) - [0, 0, lb.PAN[2]]
    v = {"xy_mm": round(1000 * float(np.hypot(*e[:2])), 1), "height_mm": round(1000 * float(e[2]), 1),
         "turn_deg": round(math.degrees(math.acos(np.clip((np.trace(R.T @ S) - 1) / 2, -1, 1))), 2)}
    return Check("lid_on", v["xy_mm"] < 12 and abs(v["height_mm"]) < 4 and v["turn_deg"] < 2, v, "within 12 mm, resting on the rim, under 2 deg turned",
                 "sim_state", real_robot="head camera; the hand feels the rim take the lid's weight")


def _bag(ctx):
    w = tc.mouth(ctx.robot.m, ctx.robot.d)
    return Check("bag_cinched", w < 0.09, round(w, 3), 0.09, "sim_state", "widest distance across the bag's mouth after letting go (m); open it is 0.27",
                 real_robot="head camera from above")


def _scoop_home(ctx):
    p, _ = ctx.world.pose("litter_scoop")
    e = float(np.linalg.norm(p - np.array(ctx.tools.get("litter_scoop")["location"]["pos"])))
    return Check("scoop_home", e < 0.03, round(e, 3), 0.03, "sim_state", real_robot="head camera finds it on its stand")


def _clean_hands(ctx):
    """No part of the robot may touch a clump, and no hand may reach into the pan."""
    seen = {k: v for k, v in (getattr(ctx.robot, "other_contact", {}) or {}).items()
            if k[1].startswith(("clump", "litter_pan", "grain"))}
    return Check("hands_off_litter", not seen, sorted({f"{v['part']} on {k[1]}" for k, v in seen.items()}), "nothing", "sim_state",
                 "robot parts that touched the litter, a clump or the pan. Dust is not simulated.", real_robot="motor current jumps; look at the gripper with a camera")


CHECKS = {"clumps_in_trash": _clumps_out, "clean_litter_kept": _litter_kept, "lid_on": _lid_on, "bag_cinched": _bag, "scoop_home": _scoop_home,
          "hands_off_litter": _clean_hands, **common_checks()}
PROXIES = lb.PROXIES + tc.PROXIES + (
    "without HOMEBOT_EYES=1, positions of the box, lid, scoop, can and tape loops come from the simulator; with it, from the head camera, by their known shapes and colours",)
