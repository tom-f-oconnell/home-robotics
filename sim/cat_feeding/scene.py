"""Kitchen corner for refilling the cat's water and dry food: counter with sink and tap,
dispenser and cup, decanter, and two bowls on a mat on the floor. Everything comes from
sim/household; this file only places it and adds the final checks."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "sim", REPO / "robot", REPO / "robot" / "aharobot"):
    sys.path.insert(0, str(p))

from homebot.core import Check  # noqa: E402
from homebot.simple_env import OPTION, Rect, SimpleEnv, at_home_check, chassis_rect, common_checks, make_context, rects_overlap  # noqa: E402
from vision.camera import SURFACES  # noqa: E402
from homebot.skills.manipulation import home_of  # noqa: E402
from household import cat_bowls, dry_food, pitcher, sink, water  # noqa: E402

PROXIES = (
    "water is not a simulated fluid: a flat surface that sloshes like a pendulum, running over the rim by a weir formula (sim/household/water.py); no splashing, no drops down the outside",
    "kibble is 0.8 g balls that appear at the spout as the knob turns; the dispenser's paddle wheel is not simulated",
    "decanter waist, knob and spout heights, tap lever force (4 N) and knob torque (0.15 N m) are assumed, not measured",
    "without HOMEBOT_EYES=1, positions and water levels come from the simulator. With it the head camera finds them, but the shapes are known, drawn water and plastic don't bend light, and arm joints and finger contact are exact",
    "fingers grip with friction 1.5 at most 40 N; wet or greasy surfaces are not simulated",
)


def layout(seed: int) -> dict:
    """Seed 0 is the nominal kitchen; the others move everything about."""
    rng = np.random.default_rng(seed)
    j = (lambda s: 0.0) if seed == 0 else (lambda s: float(rng.uniform(-s, s)))
    bx, by = -1.75 + j(0.10), 0.36 + j(0.06)
    flip = seed != 0 and rng.uniform() < 0.5
    return dict(lever_side=1 if seed % 2 == 0 else -1,
                decanter=[0.42 + j(0.05), 0.14 + j(0.02), sink.TOP], dispenser=[0.90 + j(0.08), 0.26 + j(0.05), sink.TOP],
                water_bowl=[bx - 0.12 if not flip else bx + 0.12, by], food_bowl=[bx + 0.12 if not flip else bx - 0.12, by + j(0.02)], mat=[bx, by],
                water_ml=60.0 if seed == 0 else float(rng.uniform(0, 250)), start=[-0.4 + j(0.4), -1.2 + j(0.2), float(np.pi / 2 + j(0.5))])


def build(lay: dict, n_kibble: int) -> str:
    dx, dy, dz = lay["dispenser"]
    return f"""<mujoco model="cat_feeding">
<compiler angle="degree"/>{OPTION}
<size memory="200M"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/><quality shadowsize="4096"/></visual>
<asset><texture name="floor" type="2d" builtin="checker" rgb1="0.72 0.62 0.5" rgb2="0.69 0.59 0.47" width="200" height="200"/>
<material name="floor" texture="floor" texrepeat="12 12"/></asset>
<worldbody>
<light pos="0 -1.5 3" dir="0 0.4 -1" diffuse="0.6 0.6 0.6"/>
<geom name="floor" type="plane" size="5 5 0.1" material="floor" friction="1 0.01 0.001"/>
<geom name="wall" type="box" size="2.0 0.03 1.2" pos="-0.5 {sink.DEPTH + 0.03} 1.2" rgba="0.9 0.9 0.87 1"/>
<body name="view" pos="-0.6 0.1 0.6"/>
<camera name="overview" pos="-1.5 -2.7 1.9" mode="targetbody" target="view" fovy="55"/>
<camera name="sink_cam" pos="-0.75 -0.35 1.55" mode="targetbody" target="sink_view" fovy="50"/>
<camera name="bowl_cam" pos="{lay['mat'][0] - 0.95} {lay['mat'][1] - 0.45} 0.55" mode="targetbody" target="mat_view" fovy="48"/>
<camera name="food_cam" pos="{dx - 0.55} {dy - 0.75} 1.45" mode="targetbody" target="dispenser" fovy="45"/>
<body name="sink_view" pos="0 0.3 1.05"/><body name="mat_view" pos="{lay['mat'][0]} {lay['mat'][1]} 0.1"/>
{sink.counter(lever_side=lay['lever_side'])}
{cat_bowls.mat("mat", lay['mat'])}
{cat_bowls.bowl("water_bowl", lay['water_bowl'])}
{cat_bowls.bowl("food_bowl", lay['food_bowl'], rgba="0.8 0.6 0.55 1")}
{pitcher.decanter("decanter", lay['decanter'])}
{dry_food.dispenser("dispenser", lay['dispenser'])}
{dry_food.food_cup("food_cup", [dx, dy, dz + 0.0085])}
{dry_food.kibble(n_kibble, lay['dispenser'])}
{water.drops_xml()}
</worldbody></mujoco>"""


def _world_extras(world, env, n):
    """The amounts the pouring skills ask about."""
    w, bodies = env.props["water"], [f"kibble{i}" for i in range(n)]
    disp = env.props["dispenser"]

    def out():
        return bodies[: disp.out]

    def fluid_ml(item):
        return w.ml if item == "decanter" else w.bowls[item]["ml"] if item in w.bowls else 0.0

    world.joint_deg = lambda item: float(np.degrees(env.data.qpos[env.model.joint(world.tools.get(item)["sim_joint"]).qposadr[0]]))
    world.fluid_ml = fluid_ml
    world.fullness = lambda item: w.bowls[item]["ml"] / w.bowls[item]["cap"]
    world.amount_in = lambda item: {"ml": round(fluid_ml(item), 1), "pieces": sum(world.inside(b, item) for b in out()) if world.tools.get(item).get("opening") else 0}
    world.beside = lambda: {"ml": round(w.spilled, 1), "pieces": sum(not any(world.inside(b, c) for c in ("food_cup", "food_bowl")) for b in out())}
    world.kibble_out = out


def _by_eye(ctx, env, seed, n):
    """The robot goes by its cameras: things aren't quite where it has them, and how full they are it has to see."""
    from homebot.amounts import SeenAmounts
    from vision.levels import find_flat, find_round

    w, rng = ctx.world, np.random.default_rng([seed, 77])
    dx, dy, turn = rng.standard_normal(3) * [0.015, 0.015, np.radians(3)]
    env.belief.shift_real("dispenser", dx, dy, turn, along=["food_cup"] + [f"kibble{i}" for i in range(n)])
    w.shifts.add("dispenser")
    knob = env.model.joint("dispenser_knob").qposadr[0]
    env.data.qpos[knob] = np.radians(rng.uniform(-8, 8))  # not quite as it was left
    env.props["dispenser"].last = float(env.data.qpos[knob])
    env.robot.wait(0.3)
    bowls = ("water_bowl", "food_bowl")

    def finder(frames, item, guess):
        it = ctx.tools.get(item)
        prof = [tuple(s) for s in it["profile"]]
        if w.shows(item) < 0.25:
            return None
        other = [w.pose(b)[0] for b in bowls if item in bowls and b != item]
        g = find_round(frames[0], prof, guess[0], guess[0][2], avoid=other)
        return (g.pos, guess[1]) if g is not None and g.sure else None

    finder.size = (1080, 1920)  # a pixel is 1 to 2 mm there; half the picture wouldn't do

    def find_dispenser(frames, item, guess):  # by its dark foot on the pale counter
        (p, R), h = guess, dry_food.HALF
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        g = find_flat(frames[0], [(-h, -h), (h, -h), (h, h), (-h, h)], 0.008, (p[0], p[1], yaw, p[2]))
        if g is None or g[3] < 0.7 or g[3] < 1.1 * g[4]:
            return None
        env.belief.believe("dispenser", g[0] - p[0], g[1] - p[1], g[2] - yaw)
        return True

    find_dispenser.size = (1080, 1920)
    w.finders["dispenser"] = find_dispenser
    for it in ("decanter", "food_cup", *bowls):
        w.mislay(it)
        w.finders[it] = finder
    ctx.amounts = ctx.memory["amounts"] = SeenAmounts(w, known={"decanter": 0.0})


def setup(seed, run_dir):
    lay = layout(seed)
    n = 80
    SURFACES.update(decanter="clear", water_bowl=os.environ.get("CAT_BOWL", "plain"))  # CAT_BOWL=shiny: polished steel
    on = {}

    def bowls_in_the_way(x, y, yaw):  # where the robot has them
        me = chassis_rect(x, y, yaw)
        return any(rects_overlap(me, Rect(on["world"].pose(b)[0][:2], (0.08, 0.08)), 0.03) for b in ("water_bowl", "food_bowl")) if on else False

    env = SimpleEnv(build(lay, n), start=lay["start"], seed=seed, keep_out=bowls_in_the_way,
                    footprints=[Rect((0, 1.0), (1.2, 1.0)), Rect((-0.5, 1.63), (2.0, 1.0))])
    # MuJoCo's solver stops when the whole scene's error is small, which next to a 50 kg robot
    # leaves 0.8 g pieces of kibble stuck in an overturned cup
    env.model.opt.tolerance = env.model.opt.noslip_tolerance = 1e-13
    env.robot.ctrl.EXACT_ROLL = True  # a container held upside down is not the same grip
    r = cat_bowls.R_OUT - cat_bowls.WALL
    pts, cap = pitcher.inside_points()
    bowl = dict(radius=r, floor=cat_bowls.FLOOR, height=cat_bowls.HEIGHT)
    water.Water(env, "decanter", pts, cap, [0, 0, pitcher.HEIGHT], pitcher.SECTIONS[2][2] - pitcher.WALL, pitcher.SECTIONS,
                bowls={"water_bowl": dict(bowl, ml=lay["water_ml"]), "food_bowl": dict(bowl, ml=0.0)},
                tap=dict(outlet=sink.OUTLET, joint="tap_lever", max_angle=sink.LEVER_MAX, flow=sink.FLOW_MAX),
                sink=dict(x=(-sink.SINK_X, sink.SINK_X), y=sink.SINK_Y, z=sink.TOP - sink.SINK_DEPTH))
    env.props["dispenser"] = dry_food.Dispenser(env, "dispenser", lay["dispenser"], n)
    dx, dy, dz = lay["dispenser"]
    items = (sink.items(lay["lever_side"]) + [pitcher.item("decanter", lay["decanter"])]
             + dry_food.items("dispenser", lay["dispenser"], "food_cup", [dx, dy, dz + 0.008])
             + [cat_bowls.item("water_bowl", "pet's water bowl", lay["water_bowl"]), cat_bowls.item("food_bowl", "pet's dry food bowl", lay["food_bowl"])])
    ctx = make_context(env, items, run_dir, cameras=("overview", "sink_cam", "bowl_cam", "food_cam"), video_cams=("overview", "sink_cam", "bowl_cam", "food_cam"),
                       tracked=("decanter", "food_cup", "water_bowl", "food_bowl"),
                       contact_bodies={h: ["decanter", "food_cup"] for h in ("left", "right")}, layout=lay, loose=[f"kibble{i}" for i in range(n)])
    _world_extras(ctx.truth, env, n)
    on["world"] = ctx.world
    if env.belief is None:
        env.robot.wait(0.3)
        return ctx, env, ctx.rec
    _by_eye(ctx, env, seed, n)
    return ctx, env, ctx.rec


def _water(ctx):
    f = ctx.world.fullness("water_bowl")
    return Check("water_bowl_full", 0.68 <= f <= 0.95, round(f, 2), "0.68 to 0.95", "sim_state", real_robot="wrist camera: the water line")


def _food(ctx):
    disp = ctx.memory["env"].props["dispenser"]
    n = ctx.world.amount_in("food_bowl")["pieces"]
    g = n * dry_food.KIBBLE_G
    return Check("food_portion_in_bowl", n >= 0.95 * max(disp.out, 1) and 50 <= g <= 65, {"bowl_g": round(g, 1), "dispensed_g": round(disp.grams(), 1)},
                 "50 to 65 g, at least 95% of what came out", "sim_state", real_robot="wrist camera; the dispenser's portion is known")


def _clean(ctx):
    b, w = ctx.world.beside(), ctx.memory["env"].props["water"]
    return Check("nothing_spilled", b["ml"] < 10 and b["pieces"] <= 2, dict(b, log=w.spill_log[:8]), "under 10 ml of water, at most 2 pieces of kibble", "sim_state",
                 real_robot="head camera looks at the floor and counter")


def _tap(ctx):
    w = ctx.memory["env"].props["water"]
    return Check("tap_off", w.tap_flow() == 0, round(w.tap_flow(), 1), 0, "sim_state", f"{w.to_sink:.0f} ml ran into the sink meanwhile", real_robot="camera: no stream")


def _bowls(ctx):
    d = {b: round(float(np.linalg.norm(ctx.world.pose(b)[0][:2] - np.array(ctx.memory["layout"][b]))), 3) for b in ("water_bowl", "food_bowl")}
    return Check("bowls_not_moved", max(d.values()) < 0.03, d, 0.03, "sim_state", real_robot="head camera")


def _cup_home(ctx):
    p, R_ = ctx.world.pose("food_cup")
    e = float(np.linalg.norm(p - home_of(ctx, ctx.tools.get("food_cup")["location"])[0]))
    return Check("cup_home", e < 0.05 and R_[2, 2] > 0.98, round(e, 3), 0.05, "sim_state", "under the dispenser's spout", real_robot="head camera finds it there")


CHECKS = {"water_bowl_full": _water, "food_portion_in_bowl": _food, "nothing_spilled": _clean, "tap_off": _tap, "bowls_not_moved": _bowls,
          "decanter_home": at_home_check("decanter_home", "decanter"), "cup_home": _cup_home, **common_checks()}
