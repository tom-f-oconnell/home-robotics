"""Candidate skills for filling a container and pouring from it: working a hinged control
(tap lever, dispenser knob), holding a container under a tap, pouring into another one, and
taking a thing out from under something and putting it back there. They use tool list
fields: `mouth` (centre and radius of the rim), `opening`, `hinge`, `outlet`."""

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.robot import rot_about, tcp_frame
from homebot.skills.manipulation import (after_closing_checks, carried_bodies, drive, grasp_tcp, holding_checks, item_bodies,
                                         item_grasp_rel, park_idle, reach_from_above)

UP = np.array([0.0, 0.0, 1.0])


def _turned(yaw):
    return rot_about([0, 0, 1], yaw)


def _round_grasp(ctx, item, point, yaw):
    """Grasp of an item that is round about its vertical axis, from a heading (rad, world)."""
    p, R = ctx.world.pose(item)
    gp, _, _ = ctx.tools.grasp(item, point)
    a = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return p + R @ gp, tcp_frame(a, np.array([a[1], -a[0], 0.0]))


def _headings(ctx, item, point):
    _, a, _ = ctx.tools.grasp(item, point)
    y0 = np.arctan2(a[1], a[0])
    return [y0 + d for d in np.radians([0, 25, -25, 50, -50])]


def _release(ctx, hand):
    ctx.memory.get("held", {}).pop(hand, None)
    ctx.memory.get("tool_in_hand", {}).pop(hand, None)


@skill(start="the hand is empty; the item stands upright, perhaps under something, with its front free",
       success="the hand holds the item, upright, `out` metres nearer than it stood",
       recovery="look again and retry; if it tipped over, stand it up first",
       hands="one", status="candidate", tags=("tool", "pick", "container"))
def slide_out(ctx, item, hand="right", point="side", out=0.12, lift=0.012, up=0.06, pre_distance=0.10):
    """Pick up a round upright container (cup, decanter, jar) by its side with a level hand
    and bring it straight out towards the robot before lifting it, so it can stand under a
    spout or shelf. It stays upright. The idle arm is parked first."""
    r = ctx.robot
    park_idle(ctx, hand)
    plan = None
    for yaw in _headings(ctx, item, point):
        p, R = _round_grasp(ctx, item, point, yaw)
        back = -R[:, 2]
        way = [(p + back * pre_distance, R), (p, R), (p + UP * lift, R), (p + UP * lift + back * out, R), (p + UP * (lift + up) + back * out, R)]
        plan = r.plan({hand: way}, near=p[:2], ignore=item_bodies(ctx, item), carried=carried_bodies(ctx))
        if plan is not None:
            break
    if plan is None:
        return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
    fail = drive(ctx, plan.base, "to the item")
    if fail:
        return fail
    r.set_gripper(hand, min(r.max_opening, ctx.tools.get(item)["size_m"][0] + 0.036))
    reach_from_above(ctx, {hand: way[0]})
    r.move_hands({hand: way[1]}, 1.2, steps=4)
    r.close_gripper(hand)
    checks = after_closing_checks(ctx, {hand: p}, limit=0.008)
    r.move_hands({hand: way[2]}, 0.5, steps=2)
    r.move_hands({hand: way[3]}, 1.2, steps=4)
    r.move_hands({hand: way[4]}, 0.8, steps=3)
    checks += holding_checks(ctx, item, [hand])
    q, Q = ctx.world.pose(item)
    checks.append(Check("upright", Q[2, 2] > 0.98, round(float(Q[2, 2]), 3), 0.98, "sim_state", real_robot="wrist camera, or the hand's own tilt"))
    checks.append(Check("lifted_m", q[2] - (p[2] - ctx.tools.grasp(item, point)[0][2]) > 0.04, round(float(q[2]), 3), None, "sim_state",
                        real_robot="gripper still stalled short of closed after lifting"))
    res = SkillResult.from_checks(checks, "slide_out:")
    if res.ok:
        ctx.memory.setdefault("held", {})[hand] = item
        ctx.memory.setdefault("tool_in_hand", {})[hand] = {"item": item, "rel": item_grasp_rel(ctx, item, [hand])[hand]}
    return res


@skill(start="the hand holds the container upright; its place is free",
       success="the container stands upright within 3 cm of its place and the hand is empty",
       recovery="if it fell over, pick it up and retry", hands="one", status="candidate", tags=("tool", "place", "container"))
def slide_back(ctx, item, hand="right", out=0.12, lift=0.012, place=None):
    """Put a held round container back in its place in the tool list (or at `place`: [x, y, z], or
    "last_seen" for where it was last set down), moving
    it in level from the front (the place may be under a spout or shelf), then draw the hand back."""
    r = ctx.robot
    if ctx.memory.get("held", {}).get(hand) != item:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    if place == "last_seen":
        place = ctx.tools.get(item)["seen"]["pos"]
    home = np.array(place if place is not None else ctx.tools.get(item)["location"]["pos"], float)
    rp, rR = item_grasp_rel(ctx, item, [hand])[hand]
    a_item = rR[:, 2]
    _, a, _ = ctx.tools.grasp(item, next(iter(ctx.tools.get(item)["grasp_points"])))
    plan = None
    for d in np.radians([0, 25, -25, 50, -50]):
        yaw = np.arctan2(a[1], a[0]) + d
        T = _turned(yaw - np.arctan2(a_item[1], a_item[0]))
        back = -np.array([np.cos(yaw), np.sin(yaw), 0.0])

        def at(pos, T=T):
            return pos + T @ rp, T @ rR

        way = [at(home + back * out + UP * 0.07), at(home + back * out + UP * lift), at(home + UP * lift), at(home + UP * 0.001)]
        away = (way[3][0] + back * 0.10, way[3][1])
        plan = r.plan({hand: way + [away]}, near=way[2][0][:2], ignore=item_bodies(ctx, item), carried=carried_bodies(ctx), tol=0.008)
        if plan is not None:
            break
    if plan is None:
        return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
    p, R = r.tcp_pose(hand)
    if way[0][0][2] > p[2]:
        r.move_hands({hand: (np.array([p[0], p[1], way[0][0][2]]), R)}, 1.2, steps=4)
    fail = drive(ctx, plan.base, "to its place")
    if fail:
        return fail
    r.move_hands({hand: way[0]}, 2.0, steps=6)
    r.move_hands({hand: way[1]}, 0.8, steps=3)
    r.move_hands({hand: way[2]}, 1.2, steps=4)
    r.move_hands({hand: way[3]}, 0.6, steps=2)
    r.set_gripper(hand, min(r.max_opening, r.gripper_opening(hand) + 0.036))
    r.move_hands({hand: away}, 1.0, steps=3)
    _release(ctx, hand)
    r.wait(0.3)
    q, Q = ctx.world.pose(item)
    ctx.tools.mark_seen(item, q, place="home")
    e = float(np.linalg.norm(q - home))
    return SkillResult.from_checks([Check("home_error_m", e < 0.03, round(e, 3), 0.03, "sim_state", real_robot="head camera"),
                                    Check("upright", Q[2, 2] > 0.98, round(float(Q[2, 2]), 3), 0.98, "sim_state", real_robot="head camera")], "slide_back:")


def _arc(ctx, control, deg):
    """Hand poses that carry the control's grasp point round its hinge by deg, from now.
    The hand keeps its direction (the thin lever turns in the fingers)."""
    it = ctx.tools.get(control)
    name = next(iter(it["grasp_points"]))
    p, R = grasp_tcp(ctx, control, name)
    c, B = ctx.world.pose(control)
    ax = B @ np.array(it["hinge"]["axis"], float)
    return [(c + rot_about(ax, np.radians(t)) @ (p - c), R) for t in np.linspace(0, deg, 5)]


def _swing_lever(ctx, control, hand, way, pre):
    r = ctx.robot
    r.set_gripper(hand, 0.05)
    r.move_hands({hand: pre}, 1.5, steps=5)
    r.move_hands({hand: way[0]}, 0.8, steps=3)
    r.close_gripper(hand)
    for w in way[1:]:
        r.move_hands({hand: w}, 0.3, correct=0)
    r.wait(0.1)
    r.set_gripper(hand, 0.05, 0.3)
    r.move_hands({hand: (way[-1][0] - way[-1][1][:, 2] * 0.12, way[-1][1])}, 0.8, steps=3)


@skill(start="the hand is empty; the lever's end is reachable", success="the lever stands within 6 degrees of the angle asked for",
       recovery="grip nearer the lever's end and try again", hands="one", status="candidate", tags=("lever", "tap", "switch"))
def set_lever(ctx, control, deg, hand="right"):
    """Move a hinged lever (a tap, a machine's handle) to `deg` from its rest position: grip its
    end, carry it round its hinge, let go."""
    r = ctx.robot
    now = ctx.world.joint_deg(control)
    way = _arc(ctx, control, deg - now)
    pre = (way[0][0] - way[0][1][:, 2] * 0.12, way[0][1])
    end = (way[-1][0] - way[-1][1][:, 2] * 0.12, way[-1][1])
    held = ctx.memory.get("held", {})
    if hand in held:
        return SkillResult(False, [Check("start_hand_empty", False, source="robot")], "start:hand_full")
    park_idle(ctx, hand)
    targets = {hand: [pre] + way + [end]}
    if r.reachable_here(targets, ignore=item_bodies(ctx, control)) is None:
        plan = r.plan(targets, near=way[0][0][:2], ignore=item_bodies(ctx, control), carried=carried_bodies(ctx), radii=(0.46, 0.54, 0.62, 0.70))
        if plan is None:
            return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
        fail = drive(ctx, plan.base, "to the lever")
        if fail:
            return fail
    p, R = r.tcp_pose(hand)
    r.move_hands({hand: (np.array([p[0], p[1], pre[0][2]]), R)}, 1.0, steps=3)
    _swing_lever(ctx, control, hand, way, pre)
    got = ctx.world.joint_deg(control)
    return SkillResult.from_checks([Check("lever_deg", abs(got - deg) < 6, round(got, 1), deg, "sim_state",
                                          real_robot="where the hand let go of it; a camera; water running or not")], "lever:")


@skill(start="the hand is empty; the knob faces the robot", success="the knob turned by the angle asked for, within 10%",
       recovery="grip deeper and turn again by what is missing", hands="one", status="candidate", tags=("knob", "dispenser"))
def turn_knob(ctx, control, deg, hand="right", stroke=110.0):
    """Turn a knob whose axis points at the robot by `deg` in all, in strokes: grip, roll the
    hand, let go, roll back."""
    r = ctx.robot
    park_idle(ctx, hand)
    p, R = grasp_tcp(ctx, control, next(iter(ctx.tools.get(control)["grasp_points"])))
    n = int(np.ceil(deg / stroke - 1e-6))
    each = np.radians(deg / n)
    a = R[:, 2]

    def grips(first):  # the knob is the same after half a turn, so each new grip follows where the last stroke left it
        lo = first - np.radians(180) * np.round(first / np.pi)
        return max(lo - each, lo) if abs(lo + each) < np.radians(150) else lo - np.pi

    total, turned0 = 0.0, ctx.world.joint_deg(control)
    first = True
    for _ in range(n + 3):
        done = abs(ctx.world.joint_deg(control) - turned0)
        left = np.radians(deg - done)
        if left < np.radians(0.04 * deg):
            break
        p, R = grasp_tcp(ctx, control, next(iter(ctx.tools.get(control)["grasp_points"])))
        # hand rolls that fit the knob now, as an angle from the hand's rest roll (opening to the right)
        right = np.cross(a, UP)
        now = float(np.arctan2(np.cross(right, R[:, 1]) @ a, right @ R[:, 1]))
        step = min(each, left)
        starts = sorted((now + k * np.pi for k in (-1, 0, 1)), key=lambda s: abs(s + step / 2))
        s0 = starts[0]
        pose = lambda roll, back=0.0: (p - a * back, tcp_frame(a, rot_about(a, roll) @ right))  # noqa: E731
        way = [pose(s0 + step * t) for t in np.linspace(0, 1, 7)]
        if first:
            targets = {hand: [pose(s0, 0.08)] + way + [pose(s0 + step, 0.08)]}
            plan = r.plan(targets, near=p[:2], ignore=item_bodies(ctx, control), radii=(0.38, 0.46, 0.54, 0.62), carried=carried_bodies(ctx))
            if plan is None:
                return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
            fail = drive(ctx, plan.base, "to the knob")
            if fail:
                return fail
            q, Q = r.tcp_pose(hand)
            r.move_hands({hand: (np.array([q[0], q[1], p[2]]), Q)}, 1.2, steps=4)
            first = False
        r.set_gripper(hand, 0.05, 0.3)
        r.move_hands({hand: pose(s0, 0.08)}, 1.2, steps=5)
        r.move_hands({hand: way[0]}, 0.7, steps=3)
        r.close_gripper(hand)
        for w in way[1:]:
            r.move_hands({hand: w}, 0.3, correct=0)
        r.wait(0.2)
        r.set_gripper(hand, 0.05, 0.3)
        r.move_hands({hand: pose(s0 + step, 0.08)}, 0.7, steps=3)
        total += np.degrees(step)
    r.wait(0.5)
    got = abs(ctx.world.joint_deg(control) - turned0)
    return SkillResult.from_checks([Check("knob_deg", abs(got - deg) < 0.1 * deg, round(got, 1), deg, "sim_state", f"hand turned {total:.0f} in all",
                                          real_robot="the hand's own roll while the grip held; weight or a look at what came out")],
                                   "knob:", {"turned_deg": round(got, 1)})


@skill(start="the hand holds the container upright; the other hand is empty",
       success="the container holds at least 90% of `ml`, the tap is shut, nothing went on the floor",
       recovery="if the tap stayed open, call set_lever(lever, 0) at once", hands="two", status="candidate", tags=("water", "fill", "tap"))
def fill_at_tap(ctx, item, tap, ml, hand="right", open_deg=30.0, gap=0.012):
    """Fill a held container at a tap. From one standing spot the other hand opens the lever,
    this hand holds the container's mouth under the outlet until it has `ml` in it and draws
    it back, and the other hand shuts the lever. The container is never set down."""
    r = ctx.robot
    other = "left" if hand == "right" else "right"
    if ctx.memory.get("held", {}).get(hand) != item or other in ctx.memory.get("held", {}):
        return SkillResult(False, [Check("start_one_hand_holds", False, source="robot")], "start:hands")
    t = ctx.tools.get(tap)
    lever = t["lever"]
    outlet = np.array(t["outlet"], float)
    mouth = np.array(ctx.tools.get(item)["mouth"]["pos"], float)
    rp, rR = item_grasp_rel(ctx, item, [hand])[hand]
    way = _arc(ctx, lever, open_deg)
    pre = (way[0][0] - way[0][1][:, 2] * 0.14, way[0][1])
    end = (way[-1][0] - way[-1][1][:, 2] * 0.14, way[-1][1])
    a_item = rR[:, 2]
    y_l = way[0][1][:, 2]
    y0 = np.arctan2(y_l[1], y_l[0])
    s = 1.0 if hand == "right" else -1.0
    side = np.array([y_l[1], -y_l[0], 0.0]) * s
    plan, stats = None, {}
    lift = r.tcp_pose(hand)
    for d in np.radians([0, 25, -25, 50, -50]):
        T = _turned(y0 + d - np.arctan2(a_item[1], a_item[0]))
        body = outlet - UP * gap - mouth  # item upright: its origin under the outlet
        under = (body + T @ rp, T @ rR)
        for w_side, w_back in ((0.20, 0.12), (0.26, 0.05), (0.16, 0.20)):
            wait = (under[0] + side * w_side - y_l * w_back, under[1])
            targets = {hand: [wait] * 7 + [under, wait], other: [pre] + way + [end, end, end]}
            plan = r.plan(targets, near=outlet[:2] - y_l[:2] * 0.05, ignore=item_bodies(ctx, item) + item_bodies(ctx, lever),
                          radii=(0.46, 0.54, 0.62, 0.70), carried=carried_bodies(ctx), stats=stats, tol=0.008, facing=y0)
            if plan is not None:
                break
        if plan is not None:
            break
    if plan is None:
        ctx.note("fill_at_tap: no place to stand", tried={k: v for k, v in stats.items() if k != "path_why"}, why=stats.get("path_why", [])[:5])
        return SkillResult(False, [Check("base_pose_found", False, {k: v for k, v in stats.items() if k != "path_why"}, source="robot")], "no_base_pose")
    if wait[0][2] > lift[0][2]:
        r.move_hands({hand: (np.array([lift[0][0], lift[0][1], wait[0][2]]), lift[1])}, 1.2, steps=4)
    fail = drive(ctx, plan.base, "to the sink")
    if fail:
        return fail
    r.move_hands({hand: wait}, 1.5, steps=5)
    p, R = r.tcp_pose(other)
    r.move_hands({other: (np.array([p[0], p[1], pre[0][2]]), R)}, 1.0, steps=3)
    _swing_lever(ctx, lever, other, way, pre)
    opened = ctx.world.joint_deg(lever)
    r.move_hands({hand: under}, 1.5, steps=5)
    waited = 0.0
    while ctx.world.fluid_ml(item) < ml and waited < 30 and opened > 5:
        r.wait(0.1)
        waited += 0.1
    r.move_hands({hand: wait}, 1.5, steps=5)
    now = ctx.world.joint_deg(lever)
    shut = _arc(ctx, lever, -now)
    _swing_lever(ctx, lever, other, shut, (shut[0][0] - shut[0][1][:, 2] * 0.12, shut[0][1]))
    left = ctx.world.joint_deg(lever)
    got = ctx.world.fluid_ml(item)
    checks = holding_checks(ctx, item, [hand])
    checks += [Check("filled_ml", got >= 0.9 * ml, round(got), ml, "sim_state", real_robot="load on the wrist and lift motors, or the level seen by a camera"),
               Check("tap_shut_deg", left < 3, round(left, 1), 3, "sim_state", real_robot="camera: no stream under the outlet")]
    return SkillResult.from_checks(checks, "fill:", {"ml": round(got), "seconds_under_tap": round(waited, 1), "opened_deg": round(opened, 1)})


@skill(start="the hand holds the container upright by its side; the target stands still with room around it",
       success="the target has what was asked for (or the container is empty) and nothing landed beside it",
       recovery="if some went beside it, lower `clearance`; if the container kept some, raise max_deg",
       hands="one", status="candidate", tags=("pour", "water", "food", "container"))
def pour_into(ctx, item, target, hand="right", fill_to=None, max_deg=115.0, clearance=0.05, slow_deg_s=6.0, shake=True):
    """Pour from a held round container into another one by rolling the hand, the rim's low
    point kept over the target's middle. With fill_to (0 to 1) it stops when the target is
    that full of liquid; without, it empties the container and gives it two small shakes.
    Works for water and for loose things such as dry food."""
    r = ctx.robot
    if ctx.memory.get("held", {}).get(hand) != item:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    park_idle(ctx, hand)
    it = ctx.tools.get(item)
    mouth, rad = np.array(it["mouth"]["pos"], float), float(it["mouth"]["radius"])
    rp, rR = item_grasp_rel(ctx, item, [hand])[hand]
    a_item = rR[:, 2] * [1, 1, 0]
    goal, _, _ = ctx.world.container_opening(target)
    top = float(np.linalg.norm(mouth - rp))  # hand to rim, along the container

    def path(yaw, sgn, high=0.0):
        a = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        T = _turned(yaw - np.arctan2(a_item[1], a_item[0]))
        lat = np.cross(a, UP) * sgn  # the way the top tips
        z_end = goal[2] + clearance + rad + 0.25 * top * (max_deg > 100) + high

        def pose(deg):
            phi = np.radians(deg)
            Rr = rot_about(np.cross(UP, lat), phi)
            lip = Rr @ (T @ (mouth - rp)) + Rr @ (lat * rad)  # from hand to the rim's low point
            z = z_end + 0.08 * max(0.0, 1 - deg / 60.0)
            xy = goal[:2] - lip[:2] - lat[:2] * 0.015 * min(1.0, deg / 60.0)
            return np.array([xy[0], xy[1], z]), Rr @ T @ rR

        return pose

    here = r.base_pose()
    plan, stats = None, {}
    degs = [0, 30, 60, 75, 90, max_deg]
    p0 = r.tcp_pose(hand)[0]
    heads = sorted((k * np.pi / 6 for k in range(12)), key=lambda y: abs((y - np.arctan2(goal[1] - here[1], goal[0] - here[0]) + np.pi) % (2 * np.pi) - np.pi))
    for high in (0.0, 0.05):
        for yaw in heads[:9]:
            for sgn in (1, -1):
                pose = path(yaw, sgn, high)
                start = (pose(0)[0] + UP * 0.10, pose(0)[1])
                plan = r.plan({hand: [start] + [pose(x) for x in degs]}, near=pose(60)[0][:2], ignore=item_bodies(ctx, item), tol=0.01,
                              radii=(0.38, 0.46, 0.54, 0.62), yaw_offsets=(0, 0.3, -0.3), carried=carried_bodies(ctx), facing=yaw, stats=stats, room=0.007 if max_deg > 90 else None)
                if plan is not None:
                    break
            if plan is not None:
                break
        if plan is not None:
            break
    if plan is None:
        ctx.note("pour_into: no place to stand", tried={k: v for k, v in stats.items() if k != "path_why"}, why=stats.get("path_why", [])[:5])
        return SkillResult(False, [Check("base_pose_found", False, {k: v for k, v in stats.items() if k != "path_why"}, source="robot")], "no_base_pose")
    fail = drive(ctx, plan.base, "to the target")
    if fail:
        return fail
    before, beside0 = ctx.world.amount_in(target), ctx.world.beside()
    r.move_hands({hand: (np.array([*start[0][:2], max(start[0][2], p0[2])]), start[1])}, 2.0, steps=6)
    r.move_hands({hand: start}, 0.6 + 2.5 * max(0.0, p0[2] - start[0][2]), steps=6)
    r.move_hands({hand: pose(0)}, 0.8, steps=3)
    deg, worst = 0.0, 0.0
    lead = 0.05  # stop this much early: some still runs out while the hand turns back
    while deg < max_deg:
        full = ctx.world.fullness(target)
        if fill_to is not None and full >= fill_to - lead:
            break
        fast = deg < 45 or fill_to is None
        step = 5.0 if fast else 1.0
        deg = min(max_deg, deg + step)
        e = r.move_hands({hand: pose(deg)}, step / (30.0 if fast else slow_deg_s), correct=0)
        worst = max(worst, e[hand])
    top_deg = deg
    if fill_to is None and shake:
        for d in (-15, 0, -15, 0):
            r.move_hands({hand: pose(top_deg + d)}, 0.2, correct=0)
        r.wait(0.4)
    for x in np.linspace(top_deg, 0, 8)[1:]:
        r.move_hands({hand: pose(float(x))}, 0.15, correct=0)
    r.move_hands({hand: start}, 0.8, steps=3)
    up = (start[0] + UP * 0.25, start[1])
    if r.reachable_here({hand: [up]}, ignore=item_bodies(ctx, item)) is not None:
        r.move_hands({hand: up}, 1.0, steps=4)
    r.wait(0.4)
    after, beside = ctx.world.amount_in(target), ctx.world.beside()
    checks = holding_checks(ctx, item, [hand])
    if fill_to is not None:
        full = ctx.world.fullness(target)
        checks.append(Check("target_fullness", abs(full - fill_to) < 0.12, round(full, 2), fill_to, "sim_state", real_robot="wrist or head camera: the water line in the bowl"))
    else:
        left = ctx.world.amount_in(item)
        checks.append(Check("container_empty", left["pieces"] == 0 and left["ml"] < 5, left, 0, "sim_state", real_robot="wrist camera looks into it"))
    miss = {k: round(beside[k] - beside0[k], 1) for k in beside}
    checks.append(Check("landed_beside", miss["ml"] < 5 and miss["pieces"] <= 2, miss, "under 5 ml, at most 2 pieces", "sim_state",
                        real_robot="head camera: the floor round the bowl"))
    return SkillResult.from_checks(checks, "pour:", {"before": before, "after": after, "tilt_deg": round(top_deg), "worst_tracking_mm": round(worst * 1000, 1)})
