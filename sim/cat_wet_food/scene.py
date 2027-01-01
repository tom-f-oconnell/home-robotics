"""Kitchen corner for serving wet cat food: cans, a clean dish, a can holder, an opener and a spoon on the
counter; a feeding mat on the floor; a pedal trash can at the end of the counter. Everything comes from
sim/household; this file only places it and adds the final checks."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "sim", REPO / "sim" / "household", REPO / "robot", REPO / "robot" / "aharobot"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from homebot import looking, outlines, wrist_eyes  # noqa: E402
from homebot.core import Check  # noqa: E402
from homebot.scenes import _no_stray_contact  # noqa: E402
from homebot.simple_env import OPTION, Rect, SimpleEnv, common_checks, make_context  # noqa: E402
from vision import camera  # noqa: E402
from household import can_tools, cat_bowls, cat_dish, food_can, pedal_can, see_can, sink  # noqa: E402

PROXIES = (
    "the lid is six strips on stiff hinges that come off one by one above a set pull (45 N) once the tab has been popped (50 N); forces from the literature, not measured on real cans",
    "the food is eight rigid wedges, each stuck to the can until the spoon has been round past it; no smearing, no gravy, nothing left on the spoon or the walls",
    "the pedal can's size, weight and pedal force (35 N) are assumed; so is a 3 cm block taped to the pedal and a wedge bolted to the robot's front",
    "can holder, opener, spoon handle and tool stand are designs, not made yet; the holder is fixed to the counter",
    "without HOMEBOT_EYES=1, positions of everything, the tab's direction included, come from the simulator. With it, the robot finds them with its cameras, but the simulator "
    "still says whether the tab has popped and the lid is off, whether the food is loose or on the dish, how far the trash can's lid is open, and whether a step has worked; "
    "the map's keep-clear areas for the base are where things really are; the cans are told apart by the colour of their sides, in place of a label",
    "the dish is already clean and out on the counter",
    "fingers grip dishes, cans and the spoon's rubber sleeve with friction 1.5",
    "the opener's handle has a ridge that sits in a groove in the finger pads, modelled as friction 3; with 1.5 it can be pulled out of the hand",
    "no cat is about",
)
COLOURS = {"cat_food": (0.75, 0.35, 0.3), "cat_food_2": (0.3, 0.45, 0.7)}  # the cans' sides, in place of a label
MAT = (0.48, 0.46)
X0, X1 = 0.30, 1.75  # the counter used here (the sink is to its left, not simulated)


def layout(seed: int) -> dict:
    """Seed 0 is the nominal kitchen; the others move everything about, and turn the cans."""
    rng = np.random.default_rng(seed)
    j = (lambda s: 0.0) if seed == 0 else (lambda s: float(rng.uniform(-s, s)))
    T = sink.TOP
    size = os.environ.get("CAN_SIZE") or "3oz"
    return dict(can_size=size, holder=[0.78 + j(0.03), 0.17 + j(0.015), T], stand=[0.45 + j(0.03), 0.25 + j(0.02), T],
                cans=[[1.30 + j(0.03), 0.16 + j(0.03), T, -math.pi / 2 + j(math.pi)], [1.42 + j(0.02), 0.34 + j(0.03), T, j(math.pi)]],
                fill_spot=[1.10 + j(0.02), 0.20 + j(0.02), T], dish=[1.58 + j(0.03), 0.18 + j(0.03), T],
                mat=[-0.55 + j(0.10), 0.36 + j(0.05)], trash=[2.12 + j(0.05), 0.46, 0.0], start=[0.5 + j(0.4), -1.2 + j(0.2), math.pi / 2 + j(0.4)])


def build(lay: dict):
    T, size = sink.TOP, lay["can_size"]
    hy = -math.pi / 2  # the holder opens towards the robot
    for n in COLOURS:
        camera.SURFACES.update({b: "shiny" for b in (f"{n}_tab", *(f"{n}_lid{i}" for i in range(food_can.STRIPS)))})
    cans = [food_can.can(n, size, c[:3], c[3], rgba=" ".join(map(str, COLOURS[n])) + " 1") for n, c in zip(COLOURS, lay["cans"])]
    slots = {"can_opener": -0.07, "cat_spoon": 0.07}
    tools = {n: can_tools.slot_pose(lay["stand"], x) for n, x in slots.items()}
    bin_ = pedal_can.pedal_can("trash_can", lay["trash"][:2], 0.0)
    mx, my = lay["mat"]
    # the spoon goes through the food; CanPhysics gives the drag and decides what it has loosened
    skip = "".join(f'<exclude body1="cat_spoon" body2="{f}"/>' for c in cans for f in c.food)
    xml = f"""<mujoco model="cat_wet_food">
<compiler angle="degree"/>{OPTION}
<size memory="300M"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45"/><quality shadowsize="4096"/><map znear="0.001"/></visual>
<asset><texture name="floor" type="2d" builtin="checker" rgb1="0.72 0.62 0.5" rgb2="0.69 0.59 0.47" width="200" height="200"/>
<material name="floor" texture="floor" texrepeat="12 12"/>{"".join(c.assets for c in cans)}</asset>
<worldbody>
<light pos="0.8 -1.5 3" dir="0 0.4 -1" diffuse="0.6 0.6 0.6"/>
<geom name="floor" type="plane" size="5 5 0.1" material="floor" friction="1 0.01 0.001"/>
<geom name="wall" type="box" size="2.2 0.03 1.2" pos="0.6 {sink.DEPTH + 0.03} 1.2" rgba="0.9 0.9 0.87 1"/>
<body name="counter"><geom name="counter_top" type="box" size="{(X1 - X0) / 2} {sink.DEPTH / 2} 0.015" pos="{(X0 + X1) / 2} {sink.DEPTH / 2} {T - 0.015}" rgba="0.82 0.8 0.76 1"/>
<geom name="cabinet" type="box" size="{(X1 - X0) / 2} {(sink.DEPTH - .06) / 2} {(T - .03 - .10) / 2}" pos="{(X0 + X1) / 2} {(sink.DEPTH + .06) / 2 - .02} {(T - .03 + .10) / 2}" rgba="0.93 0.93 0.9 1"/>
<geom name="plinth" type="box" size="{(X1 - X0) / 2} {(sink.DEPTH - .08) / 2} 0.05" pos="{(X0 + X1) / 2} {(sink.DEPTH + .08) / 2} 0.05" rgba="0.6 0.6 0.58 1"/></body>
<body name="view" pos="0.9 0.1 0.75"/>
<camera name="overview" pos="-0.1 -2.5 2.0" mode="targetbody" target="view" fovy="55"/>
<body name="can_view" pos="{lay['holder'][0] + .06} {lay['holder'][1] - .04} {T + .07}"/><camera name="can_cam" pos="{lay['holder'][0] + 0.42} {lay['holder'][1] - 0.36} {T + 0.36}" mode="targetbody" target="can_view" fovy="40"/>
<body name="bin_view" pos="{lay['trash'][0]} {lay['trash'][1] - .12} 0.62"/><camera name="bin_cam" pos="{lay['trash'][0] - .8} {lay['trash'][1] - .15} 1.5" mode="targetbody" target="bin_view" fovy="50"/>
<body name="mat_view" pos="{mx} {my - .1} 0.08"/><camera name="mat_cam" pos="{mx - .7} {my - 1.0} 0.75" mode="targetbody" target="mat_view" fovy="45"/>
<body name="mat" pos="{mx} {my - 0.05} 0">{cat_bowls.mat("mat", (0, 0), half=(MAT[0] / 2, MAT[1] / 2))}</body>
{cat_bowls.bowl("water_bowl", (mx - 0.12, my))}
{cat_bowls.bowl("food_bowl", (mx + 0.12, my), rgba="0.8 0.6 0.55 1")}
{can_tools.holder("can_holder", size, lay["holder"], hy)}
{can_tools.stand("tool_stand", lay["stand"], tuple(slots.values()))}
{can_tools.opener("can_opener", tools["can_opener"], hy)}
{can_tools.spoon("cat_spoon", tools["cat_spoon"], hy)}
{cat_dish.cat_dish("cat_dish", lay["dish"])}
{"".join(c.body for c in cans)}
{bin_.body}
</worldbody>{"".join(c.extra for c in cans)}{bin_.extra}<contact>{skip}</contact></mujoco>"""
    place = lambda n, label, pos: dict(id=n, name=label, kind="place", location=dict(place=label, pos=list(pos), known=True))  # noqa: E731
    items = [food_can.item(c, p[:3], p[3]) for c, p in zip(cans, lay["cans"])]
    items += [can_tools.holder_item("can_holder", lay["holder"], hy), can_tools.opener_item("can_opener", tools["can_opener"], hy),
              can_tools.spoon_item("cat_spoon", tools["cat_spoon"], hy), cat_dish.item("cat_dish", lay["dish"]), bin_.item,
              place("fill_spot", "clear counter next to the can holder", lay["fill_spot"]),
              place("feeding_spot", "feeding mat, in front of the bowls", [mx, my - 0.18, 0.0])]
    # where the robot finds them again once it has seen the stand or the mat: the fixture and the place in its frame
    at = {i["id"]: i["location"] for i in items}
    for n, x in slots.items():
        at[n].update(on="tool_stand", from_it=[float(v) for v in np.subtract(tools[n], lay["stand"])], turned_deg=-90.0)
    at["feeding_spot"].update(on="mat", from_it=[0.0, -0.13, 0.0])
    return xml, cans, bin_, items


def setup(seed, run_dir):
    lay = layout(seed)
    xml, cans, bin_, items = build(lay)
    tx, ty = lay["trash"][:2]
    mx, my = lay["mat"]
    env = SimpleEnv(xml, start=lay["start"], seed=seed, robot_parts=[pedal_can.add_nose],
                    footprints=[Rect(((X0 + X1) / 2, sink.DEPTH / 2 + 0.5), ((X1 - X0) / 2, sink.DEPTH / 2 + 0.5)), Rect((0.6, 1.63), (2.6, 1.0)),
                                Rect((tx, ty), (pedal_can.HX, pedal_can.HY)), Rect((mx, my), (0.20, 0.08))])
    env.robot.exact_roll = True  # a can held upside down is not the same grip
    env.robot.keep_shape = True
    phys = {c.name: food_can.CanPhysics(env.model, c, spoon="cat_spoon_tip") for c in cans}
    env.hooks += list(phys.values())
    env.props.update(cans=phys, can_parts={c.name: c for c in cans}, bin=bin_, home={i["id"]: list(i["location"]["pos"]) for i in items})
    pieces = [f for c in cans for f in c.food]
    ctx = make_context(env, items, run_dir, cameras=("overview", "can_cam", "mat_cam", "bin_cam"), video_cams=("overview", "can_cam", "mat_cam", "bin_cam"),
                       tracked=("cat_food", "cat_food_lid0", "can_opener", "cat_spoon", "cat_dish"),
                       contact_bodies={h: ["cat_food", "can_opener", "cat_spoon", "cat_dish"] for h in ("left", "right")}, layout=lay)
    for w in {id(w): w for w in (ctx.truth, ctx.world)}.values():
        _world_extras(w, env, cans, pieces, bin_)
    env.robot.wait(0.3)
    if env.belief is not None:
        _eyes(ctx, seed, lay["can_size"], cans)
    return ctx, env, ctx.rec


def _world_extras(world, env, cans, pieces, bin_):
    """What the skills ask about: how the lid is doing, where the food is, whether the trash can is open."""
    phys, m, d = env.props["cans"], env.model, env.data
    target = phys["cat_food"].c.food
    world.lid = lambda item: dict(popped=phys[item].popped, attached=len(phys[item].attached(d)), off=phys[item].opened, peak_n=round(phys[item].peak_tab_n, 1))
    world.lid_body = lambda item: phys[item].c.lid
    world.food_loose = lambda item: len(phys[item].loose(d)) / len(phys[item].c.food)
    world.lid_open_deg = lambda item: float(np.degrees(d.qpos[m.joint(f"{item}_lid").qposadr[0]]))
    dishes = ("cat_dish", "cat_food")

    def bodies(item, base=world.bodies):
        """Food moves with whatever it is in, and the lid with the can or the opener."""
        out = base(item)
        if item in phys:
            c = phys[item]
            out += [f for f in c.c.food if f not in out and world.inside(f, item)]
            if not c.opened:
                out += base(c.c.lid)
        elif item == "cat_dish":
            out += [f for f in pieces if world.inside(f, item)]
        elif item == "can_opener":
            for c in phys.values():
                if c.opened and world.touching("can_opener", c.c.tab):
                    out += base(c.c.lid)
        return out

    raw = type(world).bodies
    ids = lambda item: {m.body(n).id for n in raw(world, item)}  # noqa: E731
    world._ids = ids
    world.bodies = bodies
    world.amount_in = lambda item: {"ml": 0.0, "pieces": sum(world.inside(f, item) for f in target)}
    world.fluid_ml = lambda item: 0.0
    world.fullness = lambda item: 0.0
    world.beside = lambda: {"ml": 0.0, "pieces": sum(not any(world.inside(f, c) for c in dishes) for f in target)}


def _eyes(ctx, seed, size, cans):
    """How wrong the robot's map is at the start, and how it finds each thing (homebot/looking.py says when it looks)."""
    w, rng = ctx.world, np.random.default_rng([seed, 5])
    for c in cans:
        ctx.tools.items[c.name]["attached_bodies"] = [*c.food, c.lid]
        w.mislay(c.name, (0.03, 0.03, 2.0))  # nobody puts a can back with the tab the same way
        w.finders[c.name] = see_can.CanFinder(size, COLOURS, tab=False, reach=0.08)
    w.mislay("cat_dish")
    w.mislay("trash_can", (0.03, 0.01, np.radians(3)))  # it stands against a wall
    for body, sd in (("can_holder", (0.01, 0.01, 0.03)), ("tool_stand", (0.01, 0.01, 0.03)), ("mat", (0.03, 0.03, 0.08))):
        w.b.believe(body, *(np.array(sd) * rng.standard_normal(3)))
    for t in ("can_opener", "cat_spoon"):
        w.place(t, *looking.home(ctx, t))
    R, h = cat_dish.R, cat_dish.WALL_H
    w.finders["cat_dish"] = outlines.OutlineFinder(outlines.together(outlines.circle(R, h), outlines.circle(R - cat_dish.T, h), outlines.circle(R - cat_dish.T, 0.004)), least=0.38, clear=0.1)
    w.finders["mat"] = outlines.OutlineFinder(outlines.rectangle(*MAT, z=0.004), reach=0.10, turn=np.radians(15))
    w.feel(*(n for n in w.b.other if n.startswith("trash_can")))

    def lid_moved_to(item, tool):
        """The lid has come off and hangs on the tool's toe."""
        it, k, b = ctx.tools.get(item), w._nth(w.lid_body(item)), w.b
        it["attached_bodies"] = [n for n in it["attached_bodies"] if n != w.lid_body(item)]
        (p, R), (q, Q) = w.pose(item), w.pose(tool)
        b.child.pop(k, None)
        b.pose[k, :3] += q + Q @ np.array(ctx.tools.get(tool)["toe"]["pos"]) - p - R @ np.array(it["tab"]["ring"])
        b.attach(k, w._nth(tool))
        b._places()

    def contents(item, r=0.075, step=0.01):
        """Where food lies in the dish: spots of the food's colour in the head camera's picture."""
        p, _ = w.pose(item)
        if item != "cat_dish" or np.hypot(*(p[:2] - ctx.robot.base_pose()[:2])) > 1.2:
            return []
        wrist_eyes.aim_head(w, [p])
        f = w.see()
        g = np.arange(-r, r + step / 2, step)
        P = np.array([p + [x, y, 0.012] for x in g for y in g if np.hypot(x, y) < r])
        uv = np.round(f.project(P)).astype(int)
        h, wd = f.rgb.shape[:2]
        ok = (uv >= 0).all(1) & (uv < (wd, h)).all(1)
        c = f.rgb[uv[ok, 1], uv[ok, 0]].astype(float)
        return list(P[ok][(c[:, 0] > 1.8 * c[:, 2]) & (c[:, 0] > 1.3 * c[:, 1]) & (c[:, 0] > 40)])

    w.lid_moved_to, w.contents = lid_moved_to, contents
    t = ctx.truth
    for f in ("lid", "food_loose", "lid_open_deg", "beside"):  # listed in PROXIES
        setattr(w, f, getattr(t, f))

    def amount_in(item):
        """Looking in to see how much is there. Food that is no longer in its can is off the map: else it seems to sit
        between the fingers that hold the empty can."""
        for c in cans:
            it = ctx.tools.get(c.name)
            for f in [f for f in c.food if f in it["attached_bodies"] and not t.inside(f, c.name)]:
                it["attached_bodies"].remove(f)
                w.b.child.pop(w._nth(f), None)
                w.b.hide(w._nth(f))
        w.b._places()
        return t.amount_in(item)

    w.amount_in = amount_in


def _served(ctx):
    n, p = ctx.world.amount_in("cat_dish")["pieces"], ctx.world.pose("cat_dish")[0]
    goal = np.array(ctx.memory["env"].props["home"]["feeding_spot"])
    e = float(np.linalg.norm(p - goal))
    return Check("food_served", n >= 7 and e < 0.05 and ctx.world.pose("cat_dish")[1][2, 2] > 0.99, {"eighths_on_dish": n, "off_by_m": round(e, 3)},
                 "at least 7 of 8 parts of the food on the dish, standing level within 5 cm of its place on the mat", "sim_state", real_robot="head camera")


def _trash(ctx):
    w = ctx.world
    got = {n: w.inside(b, "trash_can") for n, b in (("can", "cat_food"), ("lid", w.lid_body("cat_food")))}
    return Check("can_and_lid_in_trash", all(got.values()), got, "both", "sim_state", real_robot="head camera looks in before the lid shuts, and at the hands")


def _shut(ctx):
    a = ctx.world.lid_open_deg("trash_can")
    return Check("trash_can_shut", a < 5, round(a, 1), 5, "sim_state", real_robot="head camera")


def _tools_home(ctx):
    e = {t: round(float(np.linalg.norm(ctx.world.pose(t)[0] - np.array(ctx.memory["env"].props["home"][t]))), 3) for t in ("can_opener", "cat_spoon")}
    return Check("tools_hung_up", max(e.values()) < 0.02, e, 0.02, "sim_state", real_robot="head camera")


def _no_sharp(ctx):
    """The torn-off lid is in the trash can, or at least still hanging on the opener; nowhere a person or the cat finds it."""
    w = ctx.world
    where = ("on the can" if not w.lid("cat_food")["off"] else "in the trash can" if w.inside(w.lid_body("cat_food"), "trash_can")
             else "on the opener" if w.touching("can_opener", "cat_food_tab") else "lying about")
    return Check("lid_not_lying_about", where != "lying about", where, "on the can, on the opener or in the trash can", "sim_state", real_robot="head camera")


def _stray(ctx):
    """The shared check, with the base's wedge on the pedal, and the base leaning on the trash can's
    front (which stands against a wall) while it holds the pedal down, counted as work."""
    seen = ctx.robot.other_contact
    kept = {k: v for k, v in seen.items() if not (v["part"] == "base" and v["touched"] in ("trash_can_pedal", "trash_can") and v["peak_n"] < 150)}
    ctx.robot.other_contact = kept
    try:
        return _no_stray_contact(ctx)
    finally:
        ctx.robot.other_contact = seen


CHECKS = {"food_served": _served, "can_and_lid_in_trash": _trash, "trash_can_shut": _shut, "tools_hung_up": _tools_home, "lid_not_lying_about": _no_sharp,
          **common_checks(), "no_stray_contact": _stray}
