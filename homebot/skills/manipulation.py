"""Manipulation skills. They take tool-database ids and grasp-point names, never scene
internals, and move the robot only through homebot.robot.Robot."""

from __future__ import annotations

import functools
from contextlib import contextmanager

import numpy as np

from ..core import Check, Context, SkillResult, skill
from ..eyes import look, sees
from ..robot import SIDE, SelfContactRefused, rot_about, slerp, tcp_frame

OTHER = {"left": "right", "right": "left"}


# ----------------------------------------------------------------------------- helpers
def grasp_tcp(ctx: Context, item: str, point: str):
    p, R = ctx.world.pose(item)
    gp, a, o = ctx.tools.grasp(item, point)
    return p + R @ gp, tcp_frame(R @ a, R @ o)


def wrists_apart(ctx: Context, pts: dict) -> dict:
    """Grasp poses for several hands, each rolled so that its wrist is on the side away from
    the other hands. A parallel gripper holds the same way after half a turn about its
    approach axis, but the arm behind it does not sit the same way: with the wrist on the
    inner side the arm has to fold back over its own hand to work close to the body (on
    AhaRobot the parts then touch). Does nothing for a hand whose wrist is in line with
    its fingers."""
    out = dict(pts)
    for h, (p, R) in pts.items():
        others = [np.asarray(q, float) for o, (q, _) in pts.items() if o != h]
        off = np.asarray(ctx.robot.wrist_offset(h), float)
        if not others or np.linalg.norm(off[:2]) < 0.01:
            continue
        away = np.asarray(p, float) - np.mean(others, axis=0)
        if (R[:, :2] @ off[:2]) @ away < 0:
            out[h] = (p, R @ np.diag([-1.0, -1.0, 1.0]))
    return out


def rotate(poses: dict, center, axis, ang) -> dict:
    Rot = rot_about(axis, ang)
    c = np.asarray(center, float)
    return {h: (c + Rot @ (np.asarray(p) - c), Rot @ R) for h, (p, R) in poses.items()}


def shift(poses: dict, dv) -> dict:
    return {h: (np.asarray(p) + dv, R) for h, (p, R) in poses.items()}


def move_rigid(ctx: Context, start: dict, pose_at, n: int, seconds: float, correct: int = 1, end_correct: int | None = None):
    """Move hands that hold one rigid object through pose_at(start, t) for t in (0, 1],
    in n small steps (so the hands keep their spacing along the way). `correct` is how
    often each step re-aims at its pose from the measured error, `end_correct` the same
    for the last step. Returns the largest error at the end of any step, per hand."""
    worst = {}
    for k in range(1, n + 1):
        c = end_correct if k == n and end_correct is not None else correct
        e = ctx.robot.move_hands(pose_at(start, k / n), seconds / n, steps=1, correct=c)
        for h, v in e.items():
            worst[h] = max(worst.get(h, 0.0), v)
    return worst


def carry_to(ctx: Context, rel: dict, hands, p1, R1, seconds: float | None = None):
    """Carry a two-hand-held rigid item from where the commands have it now to pose (p1, R1),
    turning and moving it as one piece (each hand's straight line would squeeze or stretch
    it when the item turns on the way)."""
    r = ctx.robot
    st = {h: r.planned[h] for h in hands}
    R0 = st[hands[0]][1] @ rel[hands[0]][1].T
    p0 = st[hands[0]][0] - R0 @ rel[hands[0]][0]
    p1, R1 = np.asarray(p1, float), np.asarray(R1, float)
    dist = float(np.linalg.norm(p1 - p0))
    ang = float(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
    n = int(np.clip(np.ceil(max(dist / 0.05, ang / 0.15)), 3, 14))
    seconds = 1.0 + 2.5 * dist + 1.5 * ang if seconds is None else seconds
    return move_rigid(ctx, st, lambda s, t: hands_for_item_pose(rel, p0 + t * (p1 - p0), slerp(R0, R1, t)), n, seconds,
                      correct=0, end_correct=2)


def keeps_roll(fn):
    """For a skill about one tool: if one of its grasp points says `exact_roll`, a hand turned half
    round does not count as the same grip while the skill runs (a grip shaped for the fingers, or
    a tool that would come out upside down)."""

    @functools.wraps(fn)
    def run(ctx, item, *a, **k):
        r, points = ctx.robot, ctx.tools.items.get(item, {}).get("grasp_points", {})
        before = r.exact_roll
        try:
            if any(p.get("exact_roll") for p in points.values()):
                r.exact_roll = True
            return fn(ctx, item, *a, **k)
        finally:
            r.exact_roll = before

    return run


def item_bodies(ctx: Context, item: str) -> tuple[str, ...]:
    """Names of the bodies that make up an item (collision checks ignore them while the
    item is held or about to be)."""
    more = tuple(ctx.tools.items.get(item, {}).get("attached_bodies", ()))  # a toy on a string: moves with it
    if hasattr(ctx.world, "bodies"):
        return tuple(ctx.world.bodies(item)) + more
    return (ctx.world.body(item),) + more


def riders(ctx: Context) -> tuple[str, ...]:
    """Loose things that may be lying on a carried item (they move with it, so reach
    checks ignore them too)."""
    return tuple(ctx.world.loose_objects()) if hasattr(ctx.world, "loose_objects") else ()


def carried_bodies(ctx: Context) -> tuple[str, ...]:
    """Bodies that move with the robot right now: what the hands hold, and loose things
    lying on that. Route checks keep them clear of the room too."""
    out = []
    for item in dict.fromkeys(ctx.memory.get("held", {}).values()):
        out += list(item_bodies(ctx, item))
        if hasattr(ctx.world, "resting_on"):
            out += list(ctx.world.resting_on(item))
    for rack in ctx.memory.get("covers", {}).values():  # covers worn on the fingers
        for c in ctx.tools.get(rack)["covers"]:
            out += list(item_bodies(ctx, c))
    return tuple(dict.fromkeys(out))


def park_idle(ctx: Context, hand: str) -> bool | None:
    """Before one-handed work: move the other arm out of the way if it holds nothing.
    Returns whether it is parked (None if that hand is busy or the robot cannot park)."""
    other = OTHER[hand]
    if other in ctx.memory.get("held", {}) or not hasattr(ctx.robot, "park"):
        return None
    if sees(ctx):
        ctx.world.marks().calibrate()  # while both arms are in front of the camera, which is how it learns how it sits
    done = bool(ctx.robot.park(other))
    ctx.note("park idle arm", hand=other, parked=done)
    return done


def clear_of(ctx: Context, fixture: str, margin: float = 0.0, base=None) -> Check | None:
    """Is every part of the robot at least `margin` outside the space a machine needs while
    it runs (the fixture's keep_clear box in the house tool list)? None if the fixture has
    no such box. With `base`, as if the base stood there. It uses only the robot's own
    joint readings and the fixture's recorded location, so the real robot can run the
    same check; it is only as right as that recorded location."""
    box = ctx.tools.keep_clear(fixture)
    if box is None:
        return None
    dist, part = ctx.robot.clearance_to_box(*box, base=base)
    return Check(f"clear_of_{fixture}_m", dist >= margin, round(dist, 3), margin, "robot",
                 (f"nearest part: {part}; " if part else "") + "distance from the robot to the fixture's keep_clear "
                 "space, negative = inside it (joint readings against the fixture's recorded location)")


def drive(ctx: Context, base, label: str = "base", arms=()) -> SkillResult | None:
    """Drive to a base pose with whatever is held. Returns None once there. Otherwise the
    robot has stopped where it is, still holding what it held, and this returns the failed
    result for the skill to hand back (a skill must not go on working from the wrong spot).
    arms: arm moves the skill makes next, to begin on the way (see AhaRobotSim.drive_to)."""
    r = ctx.robot
    ok = r.drive_to(*base, carried=carried_bodies(ctx), **({"arms": arms} if arms else {}))
    if sees(ctx):
        ctx.world.arrived()
    info = dict(getattr(r, "last_drive", {}) or {})
    ctx.note(f"drive: {label}", **info)
    if ok:
        return None
    why = info.get("stopped") or "stopped short"
    return SkillResult(False, [Check("base_arrived", False, why, None, "robot",
                                     f"{label}: {why}; blocked by {info.get('blocked_by')}" if info.get("blocked_by")
                                     else f"{label}: {why}")],
                       "base_not_arrived", {"drive": info})


@contextmanager
def room_for(ctx: Context, item: str, pos, yaw: float, hand: str, rel):
    """While this is open, plans keep the robot off a big item that `hand` holds or is about to
    (reach planning otherwise leaves out the held item): the base may not stand where the item
    is, and no other part of the robot may run into it as it moves with the hand. Only for items
    with a `footprint` (half sizes in x and y, or a radius, in m) in the tool list, standing at pos and yaw.
    `rel` is the hand's pose in the item's frame."""
    r, half = ctx.robot, ctx.tools.get(item).get("footprint")
    if not half:
        yield
        return
    from ..simple_env import Rect, chassis_rect, rects_overlap

    old = r.keep_out
    if np.isscalar(half):  # round
        def near(x, y, a):
            c = chassis_rect(x, y, a)
            v = rot_about([0, 0, 1], -c.yaw) @ [pos[0] - c.xy[0], pos[1] - c.xy[1], 0.0]
            return np.hypot(*np.maximum(np.abs(v[:2]) - c.half, 0.0)) < half + 0.05
    else:
        rect = Rect((float(pos[0]), float(pos[1])), tuple(half), yaw)
        near = lambda x, y, a: rects_overlap(chassis_rect(x, y, a), rect, 0.10)  # noqa: E731
    r.keep_out = lambda x, y, a: near(x, y, a) or bool(old and old(x, y, a))
    r.big_item = (hand, ctx.world.body(item), rel)
    try:
        yield
    finally:
        r.keep_out, r.big_item = old, None


def reach_from_above(ctx: Context, poses: dict, rise: float = 0.15) -> dict:
    """Bring hands to poses without sweeping through what stands next to them: first to a
    point straight above each pose (at the hand's present height if that is higher), then
    straight down. Returns the final position error per hand."""
    r = ctx.robot
    above = {}
    for h, (p, R) in poses.items():
        z = float(p[2]) + rise
        if not getattr(r, "folding_arms", False):  # those unfold above the point by themselves
            z = max(float(r.tcp_pose(h)[0][2]), z)
        above[h] = (np.array([p[0], p[1], z]), R)
    try:
        r.move_hands(above, 1.2, steps=3)
    except SelfContactRefused:  # the straight way there leads through the robot itself
        ctx.note("reach_from_above: joint by joint instead", refused=getattr(r, "refused", None))
        for h, (p, R) in poses.items():
            if not r.swing_to_pose(h, (np.array([p[0], p[1], float(p[2]) + rise]), R)):
                raise
    return r.move_hands(poses, 1.0, steps=3)


def home_of(ctx: Context, loc: dict):
    """(position, yaw in rad) of an entry from the tool list's locations and spots. One with an `on` is given
    from that other item (pos and yaw_deg in its frame): a lid's home moves with its box."""
    p, yaw = np.array(loc["pos"], float), np.radians(loc.get("yaw_deg", 0.0))
    if "on" in loc:
        q, R = ctx.world.pose(loc["on"])
        p, yaw = q + R @ np.array(loc["from_it"], float), yaw_of(R) + np.radians(loc.get("turned_deg", 0.0))
    return p, float(yaw)


def yaw_of(R) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def let_go(ctx: Context, item: str, z: float, at=None):
    """The item has been put down: it stands upright at that height again, which a picture hardly shows, and may have
    shifted as the fingers opened. at: (pos, R) from just before they opened, as the robot may take it to have come along with
    the hand for a moment."""
    if sees(ctx):
        p, R = ctx.world.pose(item) if at is None else at
        ctx.world.place(item, [p[0], p[1], z], rot_about([0, 0, 1], yaw_of(R)))
        look(ctx, item)


def _seen_past_the_arms(ctx: Context, item: str, base) -> float:
    """The way to face at a place to stand, as near as can be to that of `base`, so that no arm is between the head and the item.
    The arms turn with the base and the item doesn't. Fingers in front of a handle once made it look 1 cm further away than it was."""
    import mujoco

    r, (x, y, yaw) = ctx.robot, base
    m, d = r.m, r.d
    p, R = ctx.world.pose(item)
    rod = (ctx.tools.get(item).get("features") or {}).get("rod")
    spots = [p + R[:, 2] * (rod["from"] + h) for h in (-0.03, 0.0, 0.05, 0.12)] if rod else [p]
    x0, y0, yaw0 = r.base_pose()
    eye, head = d.cam_xpos[m.camera("head_cam").id], m.body("link_head_tilt").id
    me, hit = m.body_rootid[head], np.zeros(1, np.int32)

    def hidden(to):
        turn = rot_about([0, 0, 1], yaw0 - to)
        for q in spots:
            v = turn @ (np.asarray(q) - [x, y, 0]) + [x0, y0, 0] - eye  # where it would be from the head, as the robot is now
            side = np.array([-v[1], v[0], 0]) / max(np.hypot(v[0], v[1]), 1e-6)
            for off in (-0.05, 0.0, 0.05):
                w = v + off * side
                far = mujoco.mj_ray(m, d, eye, w, None, 1, head, hit)
                if 0 <= far < 1 and m.body_rootid[m.geom_bodyid[hit[0]]] == me:
                    return True
        return False

    for off in (0.0, 0.2, -0.2, 0.35, -0.35, 0.5, -0.5, 0.7, -0.7, 0.9, -0.9):
        if not (r.keep_out and off and r.keep_out(x, y, yaw + off)) and not hidden(yaw + off):
            return yaw + off
    return yaw


def look_again(ctx: Context, item: str) -> tuple[float, float]:
    """Look for the item from here; returns how far it turned out to be from where it was believed (m, rad)."""
    if not sees(ctx):
        return 0.0, 0.0
    p, R = ctx.world.pose(item)
    look(ctx, item)
    q, S = ctx.world.pose(item)
    return float(np.linalg.norm(q - p)), float(np.arccos(np.clip((np.trace(R.T @ S) - 1) / 2, -1, 1)))


def holding_checks(ctx: Context, item: str, hands) -> list[Check]:
    out = []
    names = item_bodies(ctx, item)
    for h in hands:
        ok = all(map(any, zip(*(ctx.robot.touching(h, b) for b in names))))  # each finger on some part of it
        out.append(Check(f"{h}_holds_{item}", ok, source="robot",
                         detail="both fingers in contact (hardware: gripper position stalls short of closed, motor current up)"))
    return out


def after_closing_checks(ctx: Context, goals: dict, limit: float = 0.004):
    """Where each hand is once its fingers have closed, against where it was told to grasp.
    A hand that was in place before closing and is not afterwards was pushed by the
    closing itself (or the base was), and the steps that follow start from the wrong place."""
    out = []
    for h, goal in goals.items():
        err = float(np.linalg.norm(ctx.robot.tcp_pose(h)[0] - np.asarray(goal, float)))
        out.append(Check(f"{h}_tcp_error_after_closing_mm", err < limit, round(err * 1000, 1), round(limit * 1000, 1), "robot",
                         "the same measurement once the fingers have closed; a jump means closing pushed the hand or the base"))
    return out


def held_hands(ctx: Context, item: str):
    return [h for h, it in ctx.memory.get("held", {}).items() if it == item]


# ----------------------------------------------------------------------------- skills
@skill(start="both hands empty; the item's two grasp points are reachable from some base pose",
       success="both hands hold the item (finger contact on both fingers of both hands); TCP within 4 mm of plan, "
               "before the fingers close and again after",
       recovery="re-plan the base pose and retry once; if fingers touch only on one side, shift the grasp 5 mm deeper",
       hands="two", tags=("grasp", "sheet", "tray"))
def two_hand_grasp(ctx: Context, item: str, left_point: str, right_point: str, pre_distance: float = 0.07,
                   opening: float = 0.07, keep_reachable_rotation: dict | None = None, wrists_up_deg: float = 0.0,
                   short_of_m: float = 0.0):
    """Grasp an item with both hands at two named grasp points from the tool database
    (e.g. a sheet's front corner tabs). Plans one base pose for both hands; with
    keep_reachable_rotation={"feature": "rear_edge", "deg": 12} the base is chosen so the
    hands can also rotate the item that far about that feature afterwards.
    wrists_up_deg and short_of_m: point the fingers down that much and pinch that much nearer the
    item's edge, for a grasp point low over a table, where the wrist would rest on the table."""
    r = ctx.robot
    pts = wrists_apart(ctx, {"left": grasp_tcp(ctx, item, left_point), "right": grasp_tcp(ctx, item, right_point)})
    for h, (p, R) in pts.items():
        side = np.cross(R[:, 2], [0, 0, 1.0])
        R = R if not wrists_up_deg else rot_about(side / np.linalg.norm(side), -np.radians(wrists_up_deg)) @ R
        pts[h] = (p - R[:, 2] * short_of_m, R)
    targets = {h: [(p - R[:, 2] * pre_distance, R), (p, R)] for h, (p, R) in pts.items()}
    if keep_reachable_rotation:
        c, ax = _feature_line(ctx, item, keep_reachable_rotation["feature"])
        ang = _lifting_sign(pts, c, ax) * np.radians(keep_reachable_rotation["deg"])
        rot = rotate(pts, c, ax, ang)
        for h in targets:
            targets[h].append(rot[h])
    p_item, _ = ctx.world.pose(item)
    plan = r.plan(targets, near=p_item[:2] + 0.0, ignore=item_bodies(ctx, item))
    if plan is None:
        return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
    ctx.note("base plan", base=plan.base, err=plan.err)
    fail = drive(ctx, plan.base, "to the item")
    if fail:
        return fail
    for h in r.hands:
        r.set_gripper(h, opening)
    reach_from_above(ctx, {h: v[0] for h, v in targets.items()})
    e = r.move_hands({h: v[1] for h, v in targets.items()}, 1.0, steps=4)
    for h in r.hands:
        r.close_gripper(h)
    checks = [Check(f"{h}_tcp_error_mm", e[h] < 0.004, round(e[h] * 1000, 1), 4.0, "robot") for h in e]
    checks += after_closing_checks(ctx, {h: v[1][0] for h, v in targets.items()})
    checks += [Check(f"{h}_gripper_not_empty", r.gripper_opening(h) > 0.0003, round(r.gripper_opening(h) * 1000, 2),
                     0.3, "robot", "opening after closing (mm); ~0 means it closed on nothing") for h in r.hands]
    checks += holding_checks(ctx, item, r.hands)
    res = SkillResult.from_checks(checks, "grasp:")
    if res.ok:
        ctx.memory.setdefault("held", {}).update({"left": item, "right": item})
        ctx.memory["grasp_points"] = {"left": left_point, "right": right_point}
    return res


def _feature_line(ctx, item, feature):
    p, R = ctx.world.pose(item)
    f = ctx.tools.feature(item, feature)
    return p + R @ np.array(f["pos"], float), R @ np.array(f.get("axis", [1, 0, 0]), float)


def _lifting_sign(poses, center, axis):
    """+1 or -1: the rotation direction about `axis` that raises the hands."""
    up = sum((rotate(poses, center, axis, 0.05)[h][0][2] - poses[h][0][2]) for h in poses)
    return 1.0 if up > 0 else -1.0


@skill(start="both hands hold the item; the item lies on a fixture and is hinged or pinned along `edge`",
       success="the item no longer touches the fixture, is >= 2 cm above its seat, and both hands still hold it",
       recovery="if a hand lost the item, put it back down flat (seat_on_fixture) and re-grasp; if it would not lift, "
                "check the fixture's magnets/clips and lift in smaller steps",
       hands="two", tags=("sheet", "magnetic", "lift"))
def peel_about_edge(ctx: Context, item: str, fixture: str, edge: str = "rear_edge", deg: float = 12.0,
                    step_deg: float = 1.0, lift: float = 0.012, pull: float = 0.06):
    """Peel a held flat item off a magnetic or pinned fixture by rotating it about one
    edge (lifting the side the hands hold), then lift it clear of the pins and pull it
    toward the robot."""
    r = ctx.robot
    hands = held_hands(ctx, item)
    if len(hands) != 2:
        return SkillResult(False, [Check("start_two_hands_hold", False, hands, source="robot")], "start:not_held")
    c, ax = _feature_line(ctx, item, edge)
    start = {h: r.planned.get(h) or r.tcp_pose(h) for h in hands}
    sgn = _lifting_sign(start, c, ax)
    n = max(1, int(round(deg / step_deg)))
    e1 = move_rigid(ctx, start, lambda s, t: rotate(s, c, ax, sgn * np.radians(deg) * t), n, 0.4 * n)
    cur = {h: r.planned[h] for h in hands}
    e2 = r.move_hands(shift(cur, [0, 0, lift]), 0.6, steps=2)
    cur = {h: r.planned[h] for h in hands}
    back = -np.mean([R[:, 2] for _, R in cur.values()], axis=0)
    back[2] = 0
    back /= np.linalg.norm(back)
    e3 = r.move_hands(shift(cur, back * pull + [0, 0, 0.02]), 1.5, steps=5)
    seat_p, _ = ctx.world.seat_pose(fixture)
    p_item, _ = ctx.world.pose(item)
    checks = holding_checks(ctx, item, hands)
    checks.append(Check("clear_of_fixture", not ctx.world.touching(item, fixture), source="sim_state",
                        real_robot="wrist camera: gap visible under the item; gripper load = item weight"))
    checks.append(Check("height_above_seat_m", p_item[2] - seat_p[2] > 0.02, round(float(p_item[2] - seat_p[2]), 4), 0.02,
                        "sim_state", real_robot="hand height from joint encoders, minus the item's grasp offset"))
    worst = max(max(e1.values()), max(e2.values()), max(e3.values()))
    checks.append(Check("max_tcp_error_mm", worst < 0.015, round(worst * 1000, 1), 15.0, "robot",
                        "large values mean the arms were fighting the fixture or each other"))
    return SkillResult.from_checks(checks, "peel:")


@skill(start="the base can move straight back that far",
       success="base moved the distance; items held at the start are still held",
       recovery="if something was dropped, stop and look for it with the head camera",
       tags=("base",))
def back_away(ctx: Context, distance: float = 0.35, at_least: float | None = None):
    """Drive the base straight backwards (keeps the arms still). at_least: where there is no room
    for all of `distance`, go less far, but no less than this (0: staying put is fine too)."""
    r = ctx.robot
    x, y, yaw = r.base_pose()
    least, full = distance if at_least is None else at_least, distance
    while True:
        fail = drive(ctx, (x - distance * np.cos(yaw), y - distance * np.sin(yaw), yaw), "straight back")
        if not fail or distance <= least + 1e-6 or "clear route" not in str(fail.outputs):
            break
        distance = max(least, distance - full / 5)
    if fail:
        return fail
    x2, y2, _ = r.base_pose()
    moved = float(np.hypot(x2 - x, y2 - y))
    checks = [Check("moved_m", abs(moved - distance) < 0.02, round(moved, 3), distance, "robot")]
    held = ctx.memory.get("held", {})
    for item in set(held.values()):
        checks += holding_checks(ctx, item, held_hands(ctx, item))
    return SkillResult.from_checks(checks, "back_away:")


@skill(start="the hands hold nothing that is still attached to something; the fixture has a keep_clear box in the "
             "house tool list and its location there is right",
       success="the base arrived, and no part of the robot is within `margin` of the fixture's keep_clear space "
               "(from the robot's own joint readings); items held at the start are still held",
       recovery="tuck the arms and try again; if no clear spot can be reached, do not start the machine: stop and "
                "ask a person",
       status="candidate",  # new: quick checks on six layouts, but not yet three recorded task runs (see promote.py)
       tags=("base", "safety"))
def stand_clear(ctx: Context, fixture: str, margin: float = 0.05, max_travel: float = 1.0):
    """Move the base, arms as they are, to the nearest spot where the whole robot is outside
    the space a machine needs while it runs (its keep_clear box in the house tool list).
    Use it before starting anything that moves by itself: a printer, a dishwasher, a
    washing machine door. Tuck the arms first, or the robot has to go further."""
    r = ctx.robot
    box = ctx.tools.keep_clear(fixture)
    if box is None:
        return SkillResult(False, [Check("fixture_has_keep_clear_box", False, None, None, "robot",
                                         f"{fixture} has no keep_clear box (or no known location) in the house "
                                         "tool list")], "stand_clear:no_keep_clear_box")
    x, y, yaw = r.base_pose()
    before, part = r.clearance_to_box(*box)
    out = {"clearance_before_m": round(before, 3), "nearest_part_before": part, "moved_m": 0.0}
    if before < margin:
        # straight back first (the robot usually faces the machine), then directly away from
        # the box, then to either side of those; the nearest spot with a clear route wins
        back = np.arctan2(-np.sin(yaw), -np.cos(yaw))
        away = np.arctan2(y - box[0][1], x - box[0][0])
        headings = list(dict.fromkeys(round(float(a), 3) for a in
                                      (back, away, back + 0.5, back - 0.5, away + 0.5, away - 0.5, back + 1.0, back - 1.0)))
        target, tried = None, 0
        for dist in np.arange(0.05, max_travel + 1e-6, 0.05):
            for a in headings:
                cand = (float(x + dist * np.cos(a)), float(y + dist * np.sin(a)), yaw)
                if r.keep_out is not None and r.keep_out(*cand):
                    continue
                if r.clearance_to_box(*box, base=cand)[0] < margin + 0.01:  # 1 cm spare for stopping short
                    continue
                tried += 1
                if r.path_to(*cand, carried=carried_bodies(ctx)) is not None:
                    target = cand
                    break
            if target is not None or tried >= 12:
                break
        if target is None:
            return SkillResult(False, [Check("clear_spot_found", False, None, None, "robot",
                                             f"no spot within {max_travel} m is outside {fixture}'s keep_clear space "
                                             f"with a clear route ({tried} routes tried)")],
                               "stand_clear:no_clear_spot", out)
        fail = drive(ctx, target, f"stand clear of {fixture}")
        if fail:
            return fail
        x2, y2, _ = r.base_pose()
        out["moved_m"] = round(float(np.hypot(x2 - x, y2 - y)), 3)
    checks = [clear_of(ctx, fixture, margin)]
    held = ctx.memory.get("held", {})
    for item in set(held.values()):
        checks += holding_checks(ctx, item, held_hands(ctx, item))
    return SkillResult.from_checks(checks, "stand_clear:", out)


@skill(start="both hands hold the item level",
       success="the chosen point of the item is above the container's opening and the item is tilted by tilt_deg "
               "(robot + sim); whatever was lying on the item slid off and ended up inside the container (sim)",
       recovery="if something stayed on the item, tilt further or flex the item again; if something missed the "
                "container, lower height_above or raise inset, and look for the part on the floor; if no base "
                "pose works, move the container",
       hands="two", tags=("sheet", "tray", "dump"))
def hold_over(ctx: Context, item: str, container: str, point: str = "far_edge_from_tabs", tilt_deg: float = 70.0,
              height_above: float = 0.12, inset: float = 0.5, settle_s: float = 1.0):
    """Carry a two-hand-held item over a container and tilt it about the line between the
    hands so that `point` (a feature of the item, its low edge once tilted) drops to
    `height_above` the opening, to let whatever lies on it slide off into the container.
    `inset` (0 to 1) puts the low edge back from the opening's centre toward the rim on
    the robot's side, as a fraction of the way to that rim, because things leave the
    edge moving forwards (a tall part tumbles and flies further than a flat one slides)."""
    r = ctx.robot
    hands = held_hands(ctx, item)
    if len(hands) != 2:
        return SkillResult(False, [Check("start_two_hands_hold", False, source="robot")], "start:not_held")
    on_item = ctx.world.resting_on(item) if hasattr(ctx.world, "resting_on") else []
    p_it, R_it = ctx.world.pose(item)
    pt = p_it + R_it @ np.array(ctx.tools.feature(item, point)["pos"], float)
    cur = {h: r.tcp_pose(h) for h in hands}
    mid = (cur["left"][0] + cur["right"][0]) / 2
    axis = cur["right"][0] - cur["left"][0]
    axis /= np.linalg.norm(axis)
    # tilt direction: the one that lowers the point
    sgn = -1.0 if (rotate({"p": (pt, np.eye(3))}, mid, axis, 0.05)["p"][0][2] > pt[2]) else 1.0
    ang = sgn * np.radians(tilt_deg)
    tilted = rotate(cur, mid, axis, ang)
    pt_t = rotate({"p": (pt, np.eye(3))}, mid, axis, ang)["p"][0]
    # express everything in the base frame, then search base poses that put pt_t over the container
    bx, by, byaw = r.base_pose()
    Rb = rot_about([0, 0, 1], byaw)
    rel = {h: (Rb.T @ (p - [bx, by, 0]), Rb.T @ R) for h, (p, R) in tilted.items()}
    rel_pt = Rb.T @ (pt_t - [bx, by, 0])
    rel_slide = Rb.T @ (pt_t - mid)  # from the hands to the low edge: the way things slide
    rel_slide[2] = 0
    rel_slide /= np.linalg.norm(rel_slide)
    goal, half, R_c = ctx.world.container_opening(container)
    dz = goal[2] + height_above - pt_t[2]
    ignore = item_bodies(ctx, item) + riders(ctx)
    cands = []
    face0 = np.arctan2(goal[1] - by, goal[0] - bx)
    for dyaw in np.radians([0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180]):
        yaw = face0 + dyaw
        Ry = rot_about([0, 0, 1], yaw)
        slide = Ry @ rel_slide
        loc = R_c.T @ slide  # how far the rim is from the centre, going against the slide
        to_rim = 1.0 / max(abs(loc[0]) / half[0], abs(loc[1]) / half[1], 1e-9)
        aim = goal[:2] - slide[:2] * inset * to_rim
        xy = aim - (Ry @ rel_pt)[:2]
        if r.keep_out is not None and r.keep_out(xy[0], xy[1], yaw):
            continue
        tg = {h: [(np.array([xy[0], xy[1], 0]) + Ry @ p + [0, 0, dz], Ry @ R)] for h, (p, R) in rel.items()}
        lvl = {h: [(np.array([xy[0], xy[1], 0]) + Ry @ (Rb.T @ (cur[h][0] - [bx, by, 0])) + [0, 0, dz],
                    Ry @ Rb.T @ cur[h][1])] for h in hands}
        base = (float(xy[0]), float(xy[1]), float(yaw))
        way = {h: lvl[h] + tg[h] for h in hands}
        # also from 15 mm off either way, as the base stops a few mm off: an arm that just clears a table there hits it
        if r.reachable_from(base, way, ignore=ignore, tol=0.008) is not None and all(
                r.reachable_from((base[0] + ox, base[1] + oy, yaw), {h: [(p + [ox, oy, 0], R) for p, R in way[h]] for h in hands},
                                 ignore=ignore, tol=0.008) is not None for ox, oy in ((0.015, 0), (-0.015, 0), (0, 0.015), (0, -0.015))):
            cands.append((float(np.hypot(xy[0] - bx, xy[1] - by) + 0.2 * abs(dyaw)), base))
    if not cands:
        return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
    # raise level first (relative to the robot), then take the nearest spot with a clear way to it
    r.move_hands(shift(cur, [0, 0, dz]) if dz > 0 else cur, 1.0, steps=3)
    carried = carried_bodies(ctx)
    base = next((b for _, b in sorted(cands, key=lambda c: c[0])[:8] if r.path_to(*b, carried=carried) is not None), None)
    if base is None:
        return SkillResult(False, [Check("clear_route_found", False, getattr(r, "last_route_block", None), None, "robot",
                                         "no way to any of the nearest standing spots keeps the item clear of things")],
                           "no_clear_route")
    ctx.note("hold_over base", base=base, dz=dz)
    fail = drive(ctx, base, "to the container")
    if fail:
        return fail
    arrived = True
    start = {h: r.planned[h] for h in hands}
    lv = {h: r.tcp_pose(h) for h in hands}
    lv_mid = (lv["left"][0] + lv["right"][0]) / 2
    lv_axis = lv["right"][0] - lv["left"][0]
    lv_axis /= np.linalg.norm(lv_axis)
    if dz <= 0:
        r.move_hands(shift(start, [0, 0, dz]), 1.0, steps=3)
        start = {h: r.planned[h] for h in hands}
        lv_mid = lv_mid + [0, 0, dz]
    n = max(4, int(tilt_deg / 5))
    e = move_rigid(ctx, start, lambda s, t: rotate(s, lv_mid, lv_axis, ang * t), n, 0.25 * n)
    ctx.memory["tilt"] = {"axis": lv_axis.tolist(), "center": lv_mid.tolist(), "angle": float(ang)}
    r.wait(settle_s)  # let things finish sliding and falling before judging where they went
    p_it, R_it = ctx.world.pose(item)
    pt_now = p_it + R_it @ np.array(ctx.tools.feature(item, point)["pos"], float)
    over, off = ctx.world.over_opening(pt_now, container)
    checks = holding_checks(ctx, item, hands)
    checks.append(Check("base_arrived", arrived, source="robot"))
    checks.append(Check("point_over_opening", over, off.round(3), half.tolist(), "sim_state",
                        "offset of the item's low edge from the opening's centre (m), in the container's frame",
                        real_robot="head camera: item edge projected inside the bin outline"))
    checks.append(Check("max_tcp_error_mm", max(e.values()) < 0.015, round(max(e.values()) * 1000, 1), 15.0, "robot"))
    outputs = {}
    if on_item:
        still = [b for b in on_item if b in ctx.world.resting_on(item)]
        landed = [b for b in on_item if b not in still and ctx.world.inside(b, container)]
        missed = [b for b in on_item if b not in still and b not in landed]
        checks.append(Check("contents_slid_off", not still, still, [], "sim_state",
                            "things still lying on the item after the tilt",
                            real_robot="wrist or head camera: the item's surface is empty"))
        checks.append(Check("contents_in_container", not missed, {"in": landed, "missed": missed}, "none missed",
                            "sim_state", real_robot="a camera looking into the container or a scale under it, "
                                                    "and a look at the floor around it for anything that missed"))
        outputs = {"was_on_item": on_item, "missed": missed}
    return SkillResult.from_checks(checks, "hold_over:", outputs)


@skill(start="both hands hold a flexible sheet",
       success="the sheet bent by at least 70% of the commanded angle (and, in sim, anything stuck to it let go)",
       recovery="use press_over_edge instead: in simulation the pinched corner tabs turn in AhaRobot's fingers "
                "and the sheet bends only ~2 deg however far the wrists roll",
       hands="two", status="candidate", tags=("sheet", "flex", "release"))
def flex_held(ctx: Context, item: str, deg_each_hand: float = 5.0, cycles: int = 2, hold_s: float = 0.4):
    """Bow a two-hand-held flexible sheet: each hand rolls about the sheet's bend line so
    the outer edges move away from the print side (top surface stretched), then back flat.
    Releases prints from PEI sheets."""
    r = ctx.robot
    hands = held_hands(ctx, item)
    if len(hands) != 2:
        return SkillResult(False, [Check("start_two_hands_hold", False, source="robot")], "start:not_held")
    p_it, R_it = ctx.world.pose(item)
    f = ctx.tools.feature(item, "bend_line")
    axis = R_it @ np.array(f["axis"], float)
    normal = R_it[:, 2]  # print side
    start = {h: r.planned.get(h) or r.tcp_pose(h) for h in hands}
    c = (start["left"][0] + start["right"][0]) / 2
    sign = {}
    for h in hands:
        v = np.cross(axis, start[h][0] - c)
        sign[h] = -1.0 if v @ normal > 0 else 1.0
    phi = np.radians(deg_each_hand)
    max_bend = 0.0
    bond_before = ctx.world.bond_intact() if hasattr(ctx.world, "bond_intact") else None

    def bent(s, t):
        return {h: rotate({h: s[h]}, c, axis, sign[h] * phi * t)[h] for h in hands}

    for _ in range(cycles):
        move_rigid(ctx, start, bent, 4, 0.8)
        r.wait(hold_s)
        if hasattr(ctx.world, "flex_deg"):
            max_bend = max(max_bend, abs(ctx.world.flex_deg()))
        cur = {h: r.planned[h] for h in hands}
        move_rigid(ctx, cur, lambda s, t: {h: rotate({h: s[h]}, c, axis, -sign[h] * phi * t)[h] for h in hands}, 4, 0.8)
    # robot-side measure: relative roll between the hands at the bent pose isn't kept, so use the command
    checks = holding_checks(ctx, item, hands)
    checks.append(Check("sheet_bend_deg", max_bend >= 0.7 * 2 * deg_each_hand, round(max_bend, 2),
                        round(1.4 * deg_each_hand, 2), "sim_state",
                        real_robot="relative wrist roll between the hands from joint encoders"))
    if bond_before is not None:
        checks.append(Check("print_released", not ctx.world.bond_intact(), None, None, "sim_state",
                            real_robot="wrist or head camera: print moves relative to the sheet; or it falls"))
    return SkillResult.from_checks(checks, "flex:")


def hands_for_item_pose(rel: dict, p, R) -> dict:
    """Hand TCP poses that put a held item at pose (p, R), given each hand's pose in the
    item frame (`rel`, from item_grasp_rel)."""
    return {h: (np.asarray(p) + R @ rp, R @ rR) for h, (rp, rR) in rel.items()}


def item_grasp_rel(ctx: Context, item: str, hands) -> dict:
    """Each hand's TCP pose in the item's frame, measured now (hardware: wrist cameras or
    markers on the item; the planned grasp point is the fallback)."""
    p_it, R_it = ctx.world.pose(item)
    return {h: (R_it.T @ (p - p_it), R_it.T @ R) for h, (p, R) in ((h, ctx.robot.tcp_pose(h)) for h in hands)}


@skill(start="both hands hold a flexible sheet by one edge; the fixture has a bar or edge to press over",
       success="hands went `depth` below first contact with small tracking error (robot), and the sheet bent "
               "at least 60% of the angle that depth implies (sim; the tabs give a little in the fingers); anything stuck to it let go (sim)",
       recovery="press 2-3 mm deeper (stay under the sheet's bend limit in the tool database); if a hand lost "
                "its grip, re-seat the sheet and grasp again; for stubborn prints, let the sheet cool first",
       hands="two", tags=("sheet", "flex", "release"))
def press_over_edge(ctx: Context, item: str, fixture: str, edge: str = "bend_bar", depth: float = 0.012,
                    cycles: int = 2, clearance: float = 0.04, hold_s: float = 0.4):
    """Bow a two-hand-held flexible sheet by laying its bend line on a bar or edge and
    pushing both hands down `depth` metres past contact (three-point bending: forces at
    the hands, not twisting torque in the pinch). The print side stays up, so the top
    surface stretches and prints let go."""
    r = ctx.robot
    hands = held_hands(ctx, item)
    if len(hands) != 2:
        return SkillResult(False, [Check("start_two_hands_hold", False, source="robot")], "start:not_held")
    rel = item_grasp_rel(ctx, item, hands)
    fp, fR = ctx.world.pose(fixture)
    f = ctx.tools.feature(fixture, edge)
    bar_c = fp + fR @ np.array(f["pos"], float)
    bar_ax = fR @ np.array(f["axis"], float)
    bl = ctx.tools.feature(item, "bend_line")
    thick = ctx.tools.get(item)["size_m"][2]
    half_span = bl.get("half_span", 0.1)
    phi = float(np.arctan2(depth, half_span))
    limit = ctx.tools.get(item).get("max_bend_deg")
    options = []  # the sheet on the bar, seen from either end of the bar
    for sgn in (1.0, -1.0):
        y = sgn * bar_ax
        z = np.array([0, 0, 1.0])
        R_it = np.stack([np.cross(y, z), y, z], axis=1) @ _align(np.array(bl["axis"], float))
        centre = bar_c - R_it @ np.array(bl["pos"], float) + [0, 0, thick / 2]
        above = hands_for_item_pose(rel, centre + [0, 0, clearance], R_it)
        touch = hands_for_item_pose(rel, centre, R_it)
        pressed = _bow(touch, bar_c, y, R_it[:, 2], phi)
        options.append((above, touch, pressed, y, R_it, centre + [0, 0, clearance]))
    # Carry level and high enough to clear the fixture, before choosing where to stand:
    # the planner checks the move from this carry pose onto the bar for every spot it
    # considers, so the hands have to be in the carry pose when it looks.
    cur = {h: r.tcp_pose(h) for h in hands}
    p_now, R_now = ctx.world.pose(item)
    carry_z = max(options[0][0][hands[0]][0][2] + 0.05, cur[hands[0]][0][2])
    r.move_hands(hands_for_item_pose(rel, [p_now[0], p_now[1], p_now[2] + (carry_z - cur[hands[0]][0][2])],
                                     _yaw_only(R_now)), 1.2, steps=4)
    # Stand so that the sheet already points along the bar: then it only has to be moved
    # over, not swung round in front of the robot (which is where the arms fold onto
    # themselves). A wider turn is allowed only if no such spot exists.
    yaw_seen = _yaw(R_now) - r.base_pose()[2]  # the sheet's heading as the base sees it
    best, stats = None, {}
    for turn in (0.3, 0.6):
        for above, touch, pressed, y, R_it, p_above in options:
            targets = {h: [above[h], touch[h], pressed[h]] for h in hands}
            plan = r.plan(targets, near=bar_c[:2], ignore=item_bodies(ctx, item) + riders(ctx),
                          radii=(0.38, 0.46, 0.54, 0.62, 0.70), tol=0.008, nearest=True, carried=carried_bodies(ctx),
                          heading=_yaw(R_it) - yaw_seen, heading_tol=turn, straight_in=True, stats=stats)
            if plan is not None and (best is None or plan.travel < best[0].travel):
                best = (plan, above, touch, y, R_it, p_above, turn)
        if best is not None:
            break
    if best is None:
        ctx.note("press_over_edge: no place to stand", tried={k: v for k, v in stats.items() if k != "path_why"},
                 moves_refused=stats.get("path_why", [])[:6])
        return SkillResult(False, [Check("base_pose_found", False, None, None, "robot",
                                         "no spot at either end of the bar from which the sheet can be moved onto it "
                                         "in a straight line with room between the robot's own parts")], "no_base_pose")
    plan, above, touch, y, R_it, p_above, turn = best
    ctx.note("press_over_edge base", base=plan.base, sheet_turn_allowed_rad=turn)
    fail = drive(ctx, plan.base, "to the bar")
    if fail:
        return fail
    arrived = True
    e = [carry_to(ctx, rel, hands, p_above, R_it), r.move_hands(touch, 1.0, steps=3)]
    max_bend, worst = 0.0, 0.0
    for _ in range(cycles):
        st = {h: r.planned[h] for h in hands}
        # the sheet pushes back harder the deeper it goes, so the last step re-aims until the
        # hands are at the commanded depth (or three times)
        move_rigid(ctx, st, lambda s, t: _bow(s, bar_c, y, R_it[:, 2], phi * t), 5, 1.0, end_correct=3)
        r.wait(hold_s)
        worst = max(worst, max(float(np.linalg.norm(r.planned[h][0] - r.tcp_pose(h)[0])) for h in hands))
        if hasattr(ctx.world, "flex_deg"):
            max_bend = max(max_bend, abs(ctx.world.flex_deg()))
        r.move_hands(touch, 0.8, steps=3)
    e.append(r.move_hands(above, 0.8, steps=3))
    want = float(np.degrees(2 * phi))
    checks = holding_checks(ctx, item, hands)
    checks.append(Check("base_arrived", arrived, source="robot"))
    checks.append(Check("commanded_bend_deg", limit is None or want <= limit, round(want, 1), limit, "robot",
                        "2*atan(depth / hand-to-bend-line distance)"))
    checks.append(Check("press_tcp_error_mm", worst < 0.006, round(worst * 1000, 1), 6.0, "robot",
                        "how far the hands were from the pressed pose while holding it there; a large error "
                        "means the sheet or bar resisted"))
    checks.append(Check("sheet_bend_deg", max_bend >= 0.6 * want, round(max_bend, 2), round(0.6 * want, 2), "sim_state",
                        real_robot="side view from the head camera: angle between the sheet halves"))
    if hasattr(ctx.world, "bond_intact"):
        checks.append(Check("print_released", not ctx.world.bond_intact(), None, None, "sim_state",
                            real_robot="camera: the print shifts on the sheet; confirmed when it slides off on tilting"))
    return SkillResult.from_checks(checks, "press:")


def _align(bend_axis):
    """Rotation about z taking the item's y axis onto its bend-line axis (identity when
    the bend line runs along the item's y)."""
    a = np.arctan2(-bend_axis[0], bend_axis[1])
    return rot_about([0, 0, 1], -a)


def _yaw(R) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _yaw_only(R):
    return rot_about([0, 0, 1], _yaw(R))


def _bow(poses, line_point, line_axis, normal, phi):
    """Each hand rotated about the bend line by phi, in the direction that moves it
    against `normal` (edges down, bend line up)."""
    out = {}
    for h, (p, R) in poses.items():
        v = np.cross(line_axis, np.asarray(p) - line_point)
        s = -1.0 if v @ normal > 0 else 1.0
        out[h] = rotate({h: (p, R)}, line_point, line_axis, s * phi)[h]
    return out


@skill(start="the item was tilted by hold_over",
       success="the item is level again (tilt undone) and still held",
       recovery="undo in smaller steps", hands="two", tags=("sheet", "tray"))
def level_held(ctx: Context, item: str):
    """Undo the last hold_over tilt, about the line between the hands."""
    r = ctx.robot
    hands = held_hands(ctx, item)
    tilt = ctx.memory.get("tilt")
    if not tilt or len(hands) != 2:
        return SkillResult(False, [Check("start_tilted_and_held", False, source="robot")], "start:not_tilted")
    start = {h: r.planned[h] for h in hands}
    c = (start["left"][0] + start["right"][0]) / 2
    ax = np.array(tilt["axis"])
    n = max(4, int(abs(np.degrees(tilt["angle"])) / 5))
    move_rigid(ctx, start, lambda s, t: rotate(s, c, ax, -tilt["angle"] * t), n, 0.25 * n)
    ctx.memory.pop("tilt")
    _, R_it = ctx.world.pose(item)
    tilt_left = float(np.degrees(np.arccos(np.clip(R_it[2, 2], -1, 1))))
    checks = holding_checks(ctx, item, hands)
    checks.append(Check("tilt_deg", tilt_left < 5, round(tilt_left, 2), 5, "sim_state",
                        real_robot="hand orientations from joint encoders"))
    return SkillResult.from_checks(checks, "level:")


def _same_poses_from(poses: dict, base_from, base_to) -> dict:
    """Hand poses that look the same from base pose `base_to` as `poses` do from `base_from`."""
    p0, R0 = np.array([base_from[0], base_from[1], 0.0]), rot_about([0, 0, 1], base_from[2])
    p1, R1 = np.array([base_to[0], base_to[1], 0.0]), rot_about([0, 0, 1], base_to[2])
    T = R1 @ R0.T
    return {h: (T @ (np.asarray(p) - p0) + p1, T @ R) for h, (p, R) in poses.items()}


@skill(start="both hands hold the item; a clear way to stand in front of the fixture exists",
       success="item seated: within 2 mm and 1 deg of its seat pose, flat, touching the fixture",
       recovery="if the base did not arrive the item is still in the hands: move what is in the way and call "
                "again. If it sits skewed: grasp it again (two_hand_grasp), peel it off and seat it again",
       hands="two", tags=("sheet", "place", "pins"))
def seat_on_fixture(ctx: Context, item: str, fixture: str, edge: str = "rear_edge", tilt_deg: float = 12.0,
                    above: float = 0.012, pull: float = 0.06, stage: float = 0.30, release_opening: float = 0.012,
                    let_fall_m: float = 0.0):
    """Put a held flat item back on a pinned/magnetic fixture. The robot shapes its arms
    for the approach while still away from the fixture, stops `stage` metres short of its
    standing spot (square on to the fixture when it can reach from there), drives straight
    in, measures again where the item sits in its hands, then holds the item front-up,
    slides its back edge onto the pins, lowers it flat, lets go and backs the hands out.
    let_fall_m: let go with the held side still that far up, where the wrists would otherwise rest on a table."""
    r = ctx.robot
    hands = held_hands(ctx, item)
    if len(hands) != 2:
        return SkillResult(False, [Check("start_two_hands_hold", False, source="robot")], "start:not_held")
    S_p, S_R = ctx.world.seat_pose(fixture)
    f = ctx.tools.feature(item, edge)
    edge_c = S_p + S_R @ np.array(f["pos"], float)
    edge_ax = S_R @ np.array(f.get("axis", [1, 0, 0]), float)
    ignore = item_bodies(ctx, item)

    def poses(rel):
        """Hand poses for the approach, given where the item sits in the hands."""
        seated = hands_for_item_pose(rel, S_p, S_R)
        ang = _lifting_sign(seated, edge_c, edge_ax) * np.radians(tilt_deg)
        tilted = rotate(seated, edge_c, edge_ax, ang)
        lifted = shift(tilted, [0, 0, above])
        back = -np.mean([R[:, 2] for _, R in seated.values()], axis=0)
        back[2] = 0
        back /= np.linalg.norm(back)
        return shift(lifted, back * pull + [0, 0, 0.02]), lifted, tilted, seated, ang, back

    # hand poses relative to the item, measured now (hardware: wrist cameras or markers)
    rel0 = item_grasp_rel(ctx, item, hands)
    pre, lifted, tilted, seated, ang, back = poses(rel0)
    targets = {h: [pre[h], lifted[h], tilted[h], seated[h]] for h in hands}
    # Placing needs exact hand poses: with a looser tolerance the hands may be a few
    # degrees off and the item lands skewed.
    tol = 0.002
    here = r.base_pose()
    if r.reachable_here(targets, ignore=ignore, tol=tol) is not None:
        ctx.note("seat: reachable from here", base=here)
        r.move_hands(pre, 1.5, steps=4)
    else:
        # where to stand: square on to the fixture if the arms reach from there
        yaw_in = float(np.arctan2(-back[1], -back[0]))
        side = np.array([-back[1], back[0]])
        base = None
        for lat in (0.0, 0.05, -0.05, 0.10, -0.10):
            for dist in (0.46, 0.54, 0.38, 0.62, 0.30):
                xy = S_p[:2] + back[:2] * dist + side * lat
                b = (float(xy[0]), float(xy[1]), yaw_in)
                if getattr(r, "keep_out", None) is not None and r.keep_out(*b):
                    continue
                if r.reachable_from(b, targets, ignore=ignore, tol=tol) is not None:
                    base = b
                    break
            if base is not None:
                break
        square_on = base is not None
        if base is None:
            plan = r.plan(targets, near=S_p[:2], ignore=ignore, tol=tol, nearest=True, carried=carried_bodies(ctx))
            if plan is None:
                return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
            base = tuple(float(v) for v in plan.base)
        ctx.note("seat: standing spot", base=base, square_on=square_on)
        # Shape the arms here as they must be at that spot, so the item does not have to
        # be turned next to the fixture (turning it there caught it on the printer's frame).
        r.move_hands(_same_poses_from(pre, base, here), 1.5, steps=5)
        carried = carried_bodies(ctx)
        short = None
        for back_off in (stage, 0.66 * stage, 1.33 * stage, 0.0):
            sp = (base[0] - back_off * np.cos(base[2]), base[1] - back_off * np.sin(base[2]), base[2])
            if getattr(r, "keep_out", None) is not None and r.keep_out(*sp):
                continue
            if r.path_to(*sp, carried=carried) is not None:
                short = sp
                break
        if short is None:
            return SkillResult(False, [Check("clear_route_found", False, getattr(r, "last_route_block", None), None,
                                             "robot", "no way to the fixture keeps the item clear of things")],
                               "no_clear_route")
        for spot, label in ((short, "to just short of the fixture"), (base, "straight in")):
            fail = drive(ctx, spot, label)
            if fail:
                return fail
    # at the fixture: the item may have slipped in the fingers on the way, so measure again
    rel = item_grasp_rel(ctx, item, hands)
    slip = max(float(np.linalg.norm(rel[h][0] - rel0[h][0])) for h in hands)
    pre, lifted, tilted, seated, ang, back = poses(rel)
    e = [r.move_hands(pre, 0.8, steps=2)]
    e.append(r.move_hands(lifted, 1.2, steps=4))
    e.append(r.move_hands(tilted, 0.8, steps=3))
    st = {h: r.planned[h] for h in hands}
    # stop with the held side let_fall_m above its seat: it drops that far when the fingers open
    down = ang - np.sign(ang) * let_fall_m / max(0.05, np.mean([np.linalg.norm(np.cross(st[h][0] - edge_c, edge_ax)) for h in hands]))
    e.append(move_rigid(ctx, st, lambda s, t: rotate(s, edge_c, edge_ax, -down * t), max(1, int(tilt_deg)), 0.4 * tilt_deg))
    r.wait(0.3)
    for h in hands:  # open just enough to let go: a wide-open finger can reach the hand's own arm
        r.set_gripper(h, release_opening)
    out = {h: (p - R[:, 2] * 0.06, R) for h, (p, R) in {h: r.planned[h] for h in hands}.items()}
    r.move_hands(out, 1.0, steps=3)
    r.move_hands(shift(out, [0, 0, 0.05]), 0.8)
    for h in hands:
        ctx.memory.get("held", {}).pop(h, None)
    r.wait(0.5)
    se = ctx.world.seat_error(item, fixture)
    worst = max(max(x.values()) for x in e)
    checks = [
        Check("max_tcp_error_mm", worst < 0.010, round(worst * 1000, 1), 10.0, "robot",
              "hands reached each pose of the approach; a large error means the item caught on something"),
        Check("seat_xy_error_mm", se["xy_mm"] < 2.0, round(se["xy_mm"], 2), 2.0,
              "sim_state", real_robot="printer camera: sheet edge vs bed edge; or the printer's first-layer check"),
        Check("seat_height_error_mm", abs(se["height_mm"]) < 1.5, round(se["height_mm"], 2), 1.5, "sim_state",
              real_robot="printer camera / probe (MK3S's SuperPINDA) before printing"),
        Check("seat_yaw_deg", abs(se["yaw_deg"]) < 1.0, round(se["yaw_deg"], 2), 1.0, "sim_state",
              real_robot="printer camera: the sheet's edges parallel to the bed's"),
        Check("seat_tilt_deg", se["tilt_deg"] < 0.5, round(se["tilt_deg"], 2), 0.5, "sim_state",
              real_robot="printer camera / probe"),
        Check("touching_fixture", ctx.world.touching(item, fixture), None, None, "sim_state",
              real_robot="grippers open and the item stays put"),
    ]
    return SkillResult.from_checks(checks, "seat:", {"slip_in_hands_mm": round(slip * 1000, 1)})


def _bases_near(base):
    """A base pose, then others close round it."""
    x, y, yaw = base
    yield base
    for r in (0.04, 0.08, 0.12, 0.18):
        for a in np.arange(0, 2 * np.pi, np.pi / 3):
            for t in (0.0, 0.15, -0.15):
                yield (x + r * np.cos(a), y + r * np.sin(a), yaw + t)


def _stick_up(ctx: Context, item: str, home):
    """A tool with something long standing up from where the hand holds it, like the rod of a wand: (bottom, top) of that
    with the tool at `home`, lifted by 10 cm at most. None for other tools."""
    tip = ctx.tools.get(item).get("features", {}).get("tip")
    if tip is None or tip["pos"][2] < 0.5:
        return None
    return np.asarray(home, float) + [0, 0, 0.25], np.asarray(home, float) + [0, 0, tip["pos"][2] + 0.10]


def _roomy_line(r, hand, poses, seed, ignore):
    """Robot.arm_line from this arm shape, with room between the arm's own parts if that can be had: a line that only just misses
    the robot itself on paper ends up pressing on it once the pose is corrected by a few mm."""
    for gap in (0.012, 0.006, None):
        line = r.arm_line(hand, poses, seed=seed, ignore=ignore, tol=0.006, self_gap=gap)
        if line is not None:
            return line
    return None


def _can_roll_in(r, hand, q, base) -> bool:
    """Whether the last 4 cm to `base`, with the arm already in shape `q`, keep the room every drive keeps."""
    if not hasattr(r, "way_in_clear"):
        return True
    x, y, yaw = base
    return r.way_in_clear((x - 0.04 * np.cos(yaw), y - 0.04 * np.sin(yaw), yaw), base, {hand: q}, n=2)


def shape_then_drive_in(ctx: Context, hand: str, poses, base, back: float, ignore, label: str, stick=None):
    """Stand at `base` (or close to it) with the hand at the first of `poses`, in an arm shape that can
    go on through the others in straight lines (see Robot.arm_line). The arm unfolds up to `back`
    metres short and the base then drives straight in with the arm as it is: an unfolding arm
    sweeps a wide arc (the pitch arm's most of all), and close up that arc goes through whatever
    stands there. stick: (bottom, top) of something that stands up there, which the rest of the robot, such as
    the other arm, has to keep clear of. Returns (None or a failed SkillResult, the legs still to go: joint waypoints for each pose)."""
    r = ctx.robot
    line = tight = None
    for picky in ((True, False) if stick is not None else (False,)):
        for b in _bases_near(base):
            if r.keep_out is not None and r.keep_out(*b) or picky and not r.clear_of_stick(hand, *stick, b):
                continue
            line = r.arm_line(hand, poses, base=b, ignore=ignore, self_gap=0.006 if picky else None)
            if line is not None and _can_roll_in(r, hand, line[0][0], b):
                break
            tight, line = tight or (line and (b, line)), None  # the arm fits there, but the base would find no clear route in
        if line is not None:
            break
        if tight:  # nowhere better: the drive decides
            b, line = tight
            break
        if picky:
            ctx.note("no place to stand with the other arm clear of it")
    else:
        return SkillResult(False, [Check("one_arm_shape_found", False, r.last_unreachable, source="robot")], "no_arm_line"), None
    x, y, yaw = b
    fail = None
    for bk in (back, 0.7 * back, 0.4 * back, 0.0):  # less where the room is tight
        away = (x - bk * np.cos(yaw), y - bk * np.sin(yaw), yaw)
        if r.keep_out is not None and r.keep_out(*away):
            continue
        fail = drive(ctx, away, label + ", short of it")
        if not fail:
            break
    else:
        return fail or SkillResult(False, [Check("room_to_unfold", False, source="robot")], "no_room"), None
    q0 = line[0][0]
    if not r.arm_to(hand, q0):
        return SkillResult(False, [Check("arm_path_found", False, r.last_unreachable, source="robot")], "no_arm_path"), None
    for k in range(3):
        fail = drive(ctx, b, label)
        if fail:
            return fail, None
        # the base stops a little off: the same shape, for where it really stands
        line = _roomy_line(r, hand, poses, q0, ignore)
        if line is not None:
            break
        ctx.note("arm line lost after arriving", why=r.last_unreachable, stands=r.base_pose(), wanted=b)
        drive(ctx, away, label + ", short of it again")
    else:
        return SkillResult(False, [Check("one_arm_shape_found", False, r.last_unreachable, source="robot")], "no_arm_line_after_arriving"), None
    r.follow_line(hand, line[0], 0.8, poses[0])
    return None, line[1:]


@skill(start="the hand is empty; the tool's grasp point is reachable",
       success="the hand holds the tool and lifted it at least 5 cm",
       recovery="re-plan with another base pose; if the tool slid, look again and re-grasp",
       hands="one", tags=("tool", "pick"))
@keeps_roll
def pick_tool(ctx: Context, item: str, hand: str = "left", point: str = "side", lift: float = 0.08,
              pre_distance: float = 0.08, from_above: bool = True, square: bool = False,
              park_other: bool = True, back: float = 0.0):
    """Pick a tool from the tool database at one of its grasp points, and lift it. The
    other arm, if it holds nothing, is parked at its side first (unless park_other is false: an
    arm out at the side takes room, and can leave no place to stand at a wall). from_above=False goes
    straight to the approach point, for tall things that are taken from the side. square=True stands facing the
    way the hand goes in, so that back_away then draws the tool out of a holder that is
    open to the front. back > 0 (it implies from_above=False) is for a tall thing with furniture
    round it: the arm takes its shape that many metres short, the base drives in, and the hand goes
    on in straight lines without the arm changing shape."""
    r = ctx.robot
    if park_other:
        park_idle(ctx, hand)
    from_above = from_above and not back
    look(ctx, item)

    def aim():
        p, R = grasp_tcp(ctx, item, point)
        return p, R, (p - R[:, 2] * pre_distance, R), (p + lift * _way_out(ctx, item), R)

    # Where it was believed to be from afar is only good enough to go there. Look again on arrival, and if the
    # hand can't reach it from here as it really stands, stand better.
    for go in range(5):
        p, R, pre, up = aim()
        pi, Ri = ctx.world.pose(item)
        with room_for(ctx, item, pi, _yaw(Ri), hand, (Ri.T @ (p - pi), Ri.T @ R)):
            # arms that fold come down onto `pre` from 15 cm above it (reach_from_above): that must work too
            high = lambda pre, R: [(pre[0] + [0, 0, 0.15], R)] if getattr(r, "folding_arms", False) and from_above else []  # noqa: E731
            plan = r.plan({hand: high(pre, R) + [pre, (p, R), up]}, near=p[:2], ignore=() if back else item_bodies(ctx, item), carried=carried_bodies(ctx),
                          straight_in=not from_above and not back, heading=float(np.arctan2(R[1, 2], R[0, 2])) if square else None, heading_tol=0.05)
        if plan is None:
            return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
        width = float(abs(np.array(ctx.tools.get(item)["size_m"]) @ np.abs(ctx.world.pose(item)[1].T @ R[:, 1])))
        legs = None
        if back:
            if sees(ctx) and go == 0:  # look from short of it, before the arm unfolds
                x, y, yaw = plan.base
                x, y = x - back * np.cos(yaw), y - back * np.sin(yaw)
                drive(ctx, (x, y, _seen_past_the_arms(ctx, item, (x, y, yaw))), "to where the tool can be seen from near")
                look(ctx, item)
                continue
            r.set_gripper(hand, min(r.max_opening, width + 0.03))
            fail, legs = shape_then_drive_in(ctx, hand, [pre, (p, R), up], plan.base, back, (), "to the tool", stick=_stick_up(ctx, item, ctx.world.pose(item)[0]))
        else:
            fail = drive(ctx, plan.base, "to the tool")
        if fail:
            return fail
        if back or not sees(ctx):
            break
        if "stand" in ctx.tools.get(item)["location"]:  # the stand hasn't moved: if it shows up elsewhere, the robot stands otherwise than it thought
            ctx.world.stand_by_fixed(ctx.tools.get(item)["location"]["stand"])
        moved, turned = look_again(ctx, item)
        p, R, pre, up = aim()
        straight = not from_above  # the way in is a straight line then: an arm that must fold over on it would hit what is there
        if (moved < 0.002 and turned < 0.01 and not straight) or (moved < 0.05 and r.reachable_here({hand: high(pre, R) + [pre, (p, R), up]}, ignore=item_bodies(ctx, item), straight_in=straight) is not None):
            break
    home, home_R = ctx.world.pose(item)
    below = ctx.tools.get(item)["location"]
    if sees(ctx) and ctx.world.seen.get(item) is not None and below.get("on") and below["on"] not in ctx.world.seen:
        # what it lies on can't be seen yet, but must be right below it
        ctx.world.place(below["on"], home - home_R @ np.array(below["from_it"], float), home_R)
    arrived = True
    # down onto the approach point from above: a straight line from the carry pose can
    # sweep the tool off its stand (it did, on one layout)
    if legs is None:
        r.set_gripper(hand, min(r.max_opening, width + 0.03))
        shapes = None
        if from_above:
            reach_from_above(ctx, {hand: pre})
        else:
            # in the arm shape that can go straight on from there: any other shape for the same pose may have to fold over on
            # the way in, and the pitch robot once did, into the wall behind a mop. A straight line there from the carry pose
            # can sweep the hand through that wall too
            want, skip = {hand: [pre, (p, R), up]}, item_bodies(ctx, item)
            near = r.reachable_here(want, ignore=skip)
            for start in [None] + ([near[hand][0]] if near else []) + r.arm_shapes(hand):
                shapes = r.reachable_here(want, straight_in=True, ignore=skip, **({} if start is None else {"start": {hand: start}}))
                if shapes:
                    break
            if shapes is None or not r.arm_to(hand, shapes[hand][0]):
                shapes = None
                r.move_hands({hand: pre}, 2.0, steps=6)
        r.move_hands({hand: (p, R)}, 1.0, steps=3, **({"joints": {hand: shapes[hand][1]}} if shapes else {}))
    else:
        r.follow_line(hand, legs[0], 1.5, (p, R))
    r.close_gripper(hand)
    # found by camera, a handle is some mm beside the middle of the fingers, and closing pulls the hand over. That is made good by
    # where the item then is in the hand, so it only fails for more than such a look is off
    closed = after_closing_checks(ctx, {hand: p}, limit=0.012 if sees(ctx) else 0.004)
    z0 = ctx.world.pose(item)[0][2]
    if legs is None:
        r.move_hands({hand: up}, 1.0, steps=3)
    else:
        r.follow_line(hand, legs[1], 1.0, up)
    checks = [Check("base_arrived", arrived, source="robot")] + closed + holding_checks(ctx, item, [hand])
    dz = ctx.world.pose(item)[0][2] - z0
    checks.append(Check("lifted_m", dz > 0.05, round(float(dz), 3), 0.05, "sim_state",
                        real_robot="hand height plus gripper still stalled short of closed"))
    res = SkillResult.from_checks(checks, "pick:")
    if res.ok:
        ctx.memory.setdefault("held", {})[hand] = item
        rel = item_grasp_rel(ctx, item, [hand])[hand]
        ctx.memory.setdefault("tool_in_hand", {})[hand] = {"item": item, "rel": rel}
        if sees(ctx):  # it goes back to where it was seen, not to where somebody once noted it down
            loc = ctx.tools.get(item)["location"]
            if "on" in loc or "pos" not in loc or np.linalg.norm(home - loc["pos"]) > 0.15:
                pass  # its home is another thing, or it was not at home
            else:
                ctx.tools.set_location(item, home, float(np.degrees(_yaw(home_R))))
    return res


def _way_out(ctx, item):
    """Which way a tool comes out of what it stands in: straight up, unless its place says otherwise (`pull`, in the world)."""
    return np.array(ctx.tools.get(item)["location"].get("pull", [0.0, 0.0, 1.0]), float)


def _tool_hand_pose(tool_rel, tool_pos, tool_R):
    """Hand TCP pose that puts the held tool at (tool_pos, tool_R)."""
    rp, rR = tool_rel
    return np.asarray(tool_pos) + tool_R @ rp, tool_R @ rR


@skill(start="the hand holds a wiping tool; the surface is free of objects",
       success="every row was wiped with the tool pressed onto the surface (robot: rows done, and the hand held "
               "up by the surface on each); in sim also: >= min_coverage of the dirt spots cleaned",
       recovery="wipe again with rows offset by half a pad width; raise the printer's Z or re-plan the base for "
                "rows it could not reach; if the pad never pressed, look for where the surface really is",
       hands="one", tags=("tool", "wipe", "clean"))
def wipe_area(ctx: Context, surface_item: str, hand: str = "left", rows: int = 4, deflection: float = 0.0015,
              margin: float = 0.0, passes: int = 1, min_coverage: float = 0.9, row_overrun: float = 0.01,
              max_press: float = 0.006):
    """Wipe a flat rectangular surface (the tool database's `surface` feature of an item)
    with the tool in `hand`, in side-to-side rows from front to back. At the start of each
    row the tool is lowered in 0.5 mm steps until the surface holds the hand up by
    `deflection` metres (commanded height below the measured one: with position-controlled
    servos that is the pressing force, about 4 N per mm on the simulated AhaRobot), at most
    `max_press` past where the surface should be. The tool is kept square to the surface,
    in the orientation it was picked up in, and stays inside the `surface` rectangle
    (plus `margin`) across the rows."""
    r = ctx.robot
    park_idle(ctx, hand)
    tool = ctx.memory.get("tool_in_hand", {}).get(hand)
    if tool is None:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    f = ctx.tools.feature(surface_item, "surface")
    p, R = ctx.world.pose(surface_item)
    c = p + R @ np.array(f["center"], float)
    hx, hy = np.array(f["half_size"], float)
    ts = np.array(ctx.tools.get(tool["item"])["size_m"], float)
    ys = np.linspace(-hy + ts[1] / 2 - margin, hy - ts[1] / 2 + margin, rows)
    xs = (-hx + ts[0] / 2 - row_overrun, hx - ts[0] / 2 + row_overrun)
    ignore = item_bodies(ctx, tool["item"]) + item_bodies(ctx, surface_item)

    def hand_at(x, y, dz):  # tool centre at surface point (x, y), its underside dz above the surface
        return _tool_hand_pose(tool["rel"], c + R @ [x, y, ts[2] / 2 + dz], R)

    def row_poses(y):
        return [hand_at(xs[0], y, 0.03), hand_at(xs[0], y, -max_press), hand_at(xs[1], y, -max_press), hand_at(xs[1], y, 0.03)]

    def spot_for(ys_, tol):
        """Where to stand for these rows: first with 15 mm of reach to spare at both ends of a row, as the base
        stops a few mm off and a hand at the edge of its reach then falls short."""
        for spare in (0.015, 0.0):
            want = []
            for y in ys_:
                want += [hand_at(xs[0] - spare, y, 0.03), hand_at(xs[0] - spare, y, -max_press), hand_at(xs[1] + spare, y, -max_press)]
            p = r.plan({hand: want}, near=c[:2], ignore=ignore, tol=tol, carried=carried_bodies(ctx))
            if p is not None:
                return p
        return None

    def held_up():  # how far the measured hand is above where the commands put it
        return float(r.tcp_pose(hand)[0][2] - r.commanded_tcp()[hand][2])

    plan = spot_for((ys[0], ys[-1]), 0.008)
    if plan is not None:
        fail = drive(ctx, plan.base, "to the surface")
        if fail:
            return fail
    done_rows, skipped, pressed = 0, {}, []
    for n in range(passes + 1):  # the last time round: only rows out of reach so far, each from a spot of its own
        again, skipped = (sorted(skipped), {}) if n == passes else (range(rows), skipped)
        for i in again:
            y = ys[i]
            a_up, a, b, b_up = row_poses(y)
            if n == passes:
                spot = spot_for((y,), 0.005)
                if spot is None:
                    skipped[i] = "no standing spot for this row alone"
                    continue
                fail = drive(ctx, spot.base, f"to wipe row {i}")
                if fail:
                    return fail
            if r.reachable_here({hand: [a_up, a, b]}, ignore=ignore, tol=0.008) is None:
                skipped[i] = getattr(r, "last_unreachable", None)
                continue
            r.move_hands({hand: a_up}, 1.0, steps=3)
            free = held_up()  # sag with nothing under the tool
            depth, push = -0.001, 0.0
            while depth <= max_press:
                r.move_hands({hand: hand_at(xs[0], y, -depth)}, 0.12, correct=0)
                r.wait(0.05)
                push = held_up() - free
                if push >= deflection:
                    break
                depth += 0.0005
            depth = min(depth, max_press)
            pressed.append(round(push * 1000, 2))
            r.move_hands({hand: hand_at(xs[1], y, -depth)}, 1.6, steps=6, correct=0)
            r.move_hands({hand: b_up}, 0.4, correct=0)
            done_rows += 1
    # straight up a little, clear of the surface
    hp, hR = r.tcp_pose(hand)
    r.move_hands({hand: (hp + [0, 0, 0.03], hR)}, 0.5)
    left, total = ctx.world.dirt_left() if hasattr(ctx.world, "dirt_left") else (None, None)
    cov_rows = done_rows / (rows * passes)
    checks = [Check("rows_wiped_fraction", cov_rows >= min_coverage, round(cov_rows, 2), min_coverage, "robot",
                    f"rows skipped as unreachable: {skipped}; base plan found: {plan is not None}"),
              Check("rows_pressed_mm", bool(pressed) and min(pressed) >= 0.8 * deflection * 1000, pressed,
                    round(0.8 * deflection * 1000, 2), "robot",
                    "how far the surface held the hand up at the start of each row (mm); small = the tool was not "
                    "pressing (hardware: servo load or current gives the same signal)")]
    checks += holding_checks(ctx, tool["item"], [hand])
    if total:
        frac = 1 - left / total
        checks.append(Check("dirt_cleaned_fraction", frac >= min_coverage, round(frac, 2), min_coverage, "sim_state",
                            real_robot="not measurable directly; before/after printer-camera images, or first-layer quality"))
    return SkillResult.from_checks(checks, "wipe:", {"skipped_rows": sorted(skipped)})


def back_out(ctx):
    """Straight out to where there is more room, as far as 0.8 m, without turning. True if it moved."""
    r, carried = ctx.robot, carried_bodies(ctx)
    x, y, yaw = r.base_pose()
    for far in (0.8, 0.5, 0.3):
        for off in np.radians((180, 165, 195, 150, 210, 120, 240, 90, 270, 60, 300)):
            to = (x + far * np.cos(yaw + off), y + far * np.sin(yaw + off), yaw)
            if not (r.keep_out and r.keep_out(*to)) and r.route_clear([to], carried)[0]:
                return not drive(ctx, to, "out to open floor")
    return False


def _jiggle(r, hand, place, by, down=0.004):
    """Shift and turn a lid a little each way while it rests on its rim, until its edge drops in: a few mm off, it would
    stay lying on top, and a picture shows that badly."""
    p, R = place
    for x, y, turn in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (0, 0, 0)):
        r.move_hands({hand: (p + [by * x, by * y, -down], rot_about([0, 0, 1], np.radians(2.5) * turn) @ R)}, 0.5, steps=2, correct=0)



def _line_from_here(ctx: Context, hand: str, poses, item: str):
    r = ctx.robot
    return _roomy_line(r, hand, poses, np.array([r.d.ctrl[a] for a in r.ctrl.aids[SIDE[hand]]]), item_bodies(ctx, item))


def _lower(ctx: Context, hand: str, qs, place, caught: float = np.inf) -> float | None:
    """Follow the joint waypoints down to `place`, but stop and go back up when the arm meets something: a joint then falls
    behind by much more than it does in free air. Once it is `caught` metres down, the thing stands in its cup, and sticks only because
    it is held a little askew: then ease off and leave it there to be let go of. Returns the worst lag (rad) or None if it had to go back
    (r.lowered: from how far down, m)."""
    r = ctx.robot

    def lag():
        a = r.ctrl.aids[SIDE[hand]]
        return np.array([r.d.ctrl[i] for i in a])[1:] - np.array([r.d.qpos[i] for i in r.ctrl.qadr[SIDE[hand]]])[1:]

    free, worst, done, top = lag(), 0.0, [], float(r.tcp_pose(hand)[0][2])
    start = np.array([r.d.ctrl[i] for i in r.ctrl.aids[SIDE[hand]]])
    for q in qs:
        r.move_joint_targets({hand: q}, 1.5 / len(qs))
        done.append(q)
        worst = max(worst, float(np.abs(lag() - free).max()))
        if worst > LAG_RAD:
            down = r.lowered = top - float(r.tcp_pose(hand)[0][2])
            if down > caught:
                ctx.note("put back: stuck in its cup, so let go there", lag_rad=round(worst, 3), down_m=round(down, 3))
                r.move_joint_targets({hand: 0.5 * (np.asarray(q) + np.asarray(done[-2] if len(done) > 1 else start))}, 0.4)
                return worst
            ctx.note("put back: met something on the way down", lag_rad=round(worst, 3), down_m=round(down, 3), after=f"{len(done)} of {len(qs)}")
            for b in [*done[-2::-1], start]:
                r.move_joint_targets({hand: b}, 1.5 / len(qs))
            return None
    r.follow_line(hand, [], 1.0, place)
    return worst


FEEL = 0.012  # m: how far to the side to feel for the cup. With the wand that far off, the cup's mouth still guides it home
LAG_RAD = 0.10  # measured: 0.001 to 0.04 in free air, 0.13 and more with the wand 4 cm off its cup
# how far down it stuck, rise 0.1, cup 88 mm deep with its mouth: 27 mm with the wand 12 mm off, 20 mm at 25 off, 17 mm at 40 off (on the rim)


@skill(start="the hand holds the tool",
       success="the tool is back within 3 cm of its home position from the tool database and the hand is empty",
       recovery="if it fell, pick it up again (pick_tool) and retry", hands="one", tags=("tool", "place"))
@keeps_roll
def put_back_tool(ctx: Context, item: str, hand: str = "left", rise: float = 0.06, park_other: bool = True,
                  out_distance: float = 0.08, back: float = 0.0, spot: str = "", again_from_further: bool = False):
    """Put a held tool back at its home position from the tool database (same orientation
    it was picked up in) and update its last-seen entry. It comes down from `rise` metres above
    (more than the depth of a cup it stands in). back > 0: the arm takes its shape that far short
    of the place and the base drives in (for a tall tool, or things standing round its place).
    With `spot`, put it at that one of the item's `spots` instead (say, a lid on the floor for
    now); its home stays the same. again_from_further: set by itself on a second try."""
    r = ctx.robot
    if park_other:
        park_idle(ctx, hand)
    loc = ctx.tools.get(item)["spots"][spot] if spot else ctx.tools.get(item)["location"]
    if "on" in loc:
        look(ctx, loc["on"])
    tool = ctx.memory.get("tool_in_hand", {}).get(hand)
    if tool is None or tool["item"] != item:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    if sees(ctx):  # work can have turned it in the fingers
        tool["rel"] = item_grasp_rel(ctx, item, [hand])[hand]

    def aim():
        home, yaw = home_of(ctx, loc)
        place = _tool_hand_pose(tool["rel"], home + [0, 0, 0.003], np.array(loc["R"], float) if "R" in loc else rot_about([0, 0, 1], yaw))
        return home, yaw, {hand: [(place[0] + rise * _way_out(ctx, item), place[1]), place, (place[0] - place[1][:, 2] * out_distance, place[1])]}

    home, home_yaw, targets = aim()
    hp, hR = r.tcp_pose(hand)
    arrived, legs, backed = True, None, False
    js = None if back else r.reachable_here(targets, ignore=item_bodies(ctx, item), tol=0.008)
    stood = False  # it has found the stand that the tool goes into
    if js is not None and "stand" in loc and sees(ctx):  # no drive needed, so it looks from here
        stood = ctx.world.stand_by_fixed(loc["stand"])
        js = r.reachable_here(targets, ignore=item_bodies(ctx, item), tol=0.008) if stood else None
    for _ in range(3):
        if js is not None:
            break
        higher = (hp + [0, 0, max(0.0, targets[hand][0][0][2] - hp[2])], hR)
        if back:  # planned, as the arm can be in any shape after work, and straight up can take it into the robot itself
            q = r.reachable_here({hand: [higher]}, ignore=item_bodies(ctx, item), tol=0.012)
            if q is None or not r.arm_to(hand, q[hand][0]):
                ctx.note("put back: not raised first", why=r.last_unreachable)
        else:
            r.move_hands({hand: higher}, 1.0, steps=3)
        with room_for(ctx, item, home, home_yaw, hand, tool["rel"]):
            plan = r.plan(targets, near=home[:2], ignore=item_bodies(ctx, item), carried=carried_bodies(ctx),
                          straight_in=bool(ctx.tools.get(item).get("footprint")))
        if plan is None and not backed and not back:  # no way out from between things: again from where there is more room
            backed = back_out(ctx)
            if backed:
                hp, hR = r.tcp_pose(hand)
                continue
        if plan is None:
            return SkillResult(False, [Check("base_pose_found", False, source="robot")], "no_base_pose")
        if back:
            fail, legs = shape_then_drive_in(ctx, hand, targets[hand], plan.base, back, item_bodies(ctx, item), "to the tool's home", stick=_stick_up(ctx, item, home))
        else:
            fail = drive(ctx, plan.base, "to the tool's home")
            js = plan.joint_targets
        if fail:
            return fail
        if not back and "stand" in loc and sees(ctx):  # its home is where the stand is
            if ctx.world.stand_by_fixed(loc["stand"]):
                stood, js = True, r.reachable_here(targets, ignore=item_bodies(ctx, item), tol=0.008)
                continue
            if not stood and back_out(ctx):  # what it holds hides the stand: a look from further back, and there again
                stood = ctx.world.stand_by_fixed(loc["stand"])
                ctx.note("put back: looked for the stand from further back", stand=loc["stand"], found=stood)
                if stood:
                    js = None
                    continue
            elif not stood:
                ctx.note("put back: its stand doesn't show well enough", stand=loc["stand"])
        if back or "on" not in loc or not sees(ctx):
            break
        moved, turned = look_again(ctx, loc["on"])
        home, home_yaw, targets = aim()
        if moved > 0.002 or turned > 0.01:  # not quite where it seemed from afar
            js = r.reachable_here(targets, ignore=item_bodies(ctx, item), tol=0.008)
    if legs is None and js is None:
        return SkillResult(False, [Check("base_pose_found", False, "lost it on arrival", source="robot")], "no_base_pose")
    above, place, out = targets[hand]
    # arms that reach a pose in several shapes: planned round the robot itself, in the shapes that were checked
    shapes = js[hand] if legs is None and getattr(r, "folding_arms", False) and r.arm_to(hand, js[hand][0]) else None
    way = lambda i: {} if shapes is None else {"joints": {hand: shapes[i]}}  # noqa: E731
    if legs is None:
        try:
            r.move_hands({hand: above}, 1.5 if shapes is None else 0.5, steps=4, **way(0))
        except SelfContactRefused as e:  # the straight way there leads through the robot itself: once more from further back
            ctx.note("put back: the arm would meet the robot itself", why=str(e))
            if again_from_further or not back_out(ctx):
                return SkillResult(False, [Check("way_to_home_clear", False, str(e), source="robot")], "put_back:own_parts_in_the_way")
            return put_back_tool(ctx, item, hand, rise, park_other, out_distance, back, spot, again_from_further=True)
        if "on" in loc and sees(ctx):  # it must fit: compare the two from close by, as it hangs in the hand now
            look(ctx, loc["on"], item, turned=False)
            tool["rel"] = item_grasp_rel(ctx, item, [hand])[hand]
            home, home_yaw, targets = aim()
            js = r.reachable_here(targets, ignore=item_bodies(ctx, item), tol=0.008)
            if js is not None:
                above, place, out = targets[hand]
                shapes = None if shapes is None else js[hand]
                r.move_hands({hand: above}, 0.5, steps=2, **way(0))
        r.move_hands({hand: place}, 0.8, steps=3, **way(1))
        if loc.get("jiggle_m"):
            _jiggle(r, hand, place, loc["jiggle_m"])
    else:
        again = ctx.memory.setdefault("met_something", set())
        look_at_held = ctx.memory.get("look_at_held", {}).get(item) if sees(ctx) and item in again else None
        if look_at_held is not None and look_at_held():  # how it stands in the hand now, over its place
            tool["rel"] = item_grasp_rel(ctx, item, [hand])[hand]
            home, home_yaw, targets = aim()
            above, place, out = targets[hand]
            line = _line_from_here(ctx, hand, targets[hand], item)
            if line is None:
                return SkillResult(False, [Check("one_arm_shape_found", False, r.last_unreachable, source="robot")], "no_arm_line_after_looking")
            r.follow_line(hand, line[0], 0.8, above)
            legs = line[1:]
        depth = loc.get("cup_depth_m")  # of the cup it stands in, if it does, with a mouth that guides it
        worst = _lower(ctx, hand, legs[0], place)
        if worst is None and depth is not None:
            # on the rim of its cup, or caught in the mouth of it: a little to the side, and feel again. Let go in the mouth only
            # if it went in nowhere, and where it got furthest down: from there it slides home often, but not always
            a = FEEL * np.sqrt(0.5)
            felt, caught = [(r.lowered, legs, place)], rise - depth + 0.014
            for dx, dy in ((FEEL, 0), (-FEEL, 0), (0, FEEL), (0, -FEEL), (a, a), (-a, -a), (a, -a), (-a, a)):
                to = [(q + [dx, dy, 0.0], A) for q, A in (above, place, out)]
                line = _line_from_here(ctx, hand, to, item)
                if line is None:
                    continue
                r.follow_line(hand, line[0], 0.5, to[0])
                worst = _lower(ctx, hand, line[1], to[1])
                legs = line[1:]
                if worst is not None:
                    ctx.note("put back: felt its way into the cup", to_the_side_m=(round(dx, 3), round(dy, 3)))
                    break
                felt.append((r.lowered, legs, to[1]))
            if worst is None:
                far, legs, at = max(felt, key=lambda o: o[0])
                if far > caught:
                    worst = _lower(ctx, hand, legs[0], at, caught)
        again.discard(item)
        if worst is None:  # it is still in the hand, for another try
            again.add(item)
            return SkillResult(False, [Check("way_down_free", False, source="robot", detail="the arm fell behind: the tool met something")], "put_back:met_something")
        ctx.note("put back: way down", lag_rad=round(worst, 3))
    put = ctx.world.pose(item)
    r.set_gripper(hand, min(r.max_opening, r.gripper_opening(hand) + 0.03))
    if legs is None:
        r.move_hands({hand: out}, 0.8, steps=2, **way(2))
    else:
        r.follow_line(hand, legs[1], 1.5)
        r.planned.pop(hand, None)
    ctx.memory.get("held", {}).pop(hand, None)
    ctx.memory.get("tool_in_hand", {}).pop(hand, None)
    r.wait(0.3)
    let_go(ctx, item, float(home[2]), put)
    p, _ = ctx.world.pose(item)
    ctx.tools.mark_seen(item, p, place=spot or "home")
    err, tol = float(np.linalg.norm(p - home)), loc.get("tol_m", 0.03)  # tol_m: for a loose stand it can lean about in
    return SkillResult.from_checks([Check("base_arrived", arrived, source="robot"),
                                    Check("tool_home_error_m", err < tol, round(err, 3), tol, "sim_state",
                                          real_robot="head camera finds the tool on its stand")], "put_back:")


@skill(start="hands hold nothing that is still attached to something",
       success="both arms folded at the carry pose (joint error < 0.05 rad or m)",
       recovery="move one arm at a time; check what the arm is touching; if a parked arm still has no clear way "
                "in, drive somewhere with more room first", tags=("safety",))
def tuck_arms(ctx: Context, max_back: float = 0.4, planned: bool = False):
    """Raise both hands straight up and fold the arms to the carry pose (safe for driving).
    An arm that was parked at its side only swings back in if its way is clear. If it is
    not (the robot stands close to a machine or a wall), the base first backs straight
    away, up to max_back metres, to the nearest spot where it is.
    Folded arms can still be over a machine: use stand_clear before starting one.
    planned: each arm first takes a planned way to the carry pose, for arms left in an unusual
    shape, which would hit the robot itself when folded straight."""
    r = ctx.robot
    if planned:
        for h in r.hands:
            if h not in r.parked and not r.arm_to(h, r._home(h)):
                ctx.note("tuck: no planned way", hand=h, why=r.last_unreachable)
    e = r.retract()
    checks = []
    stuck = sorted(getattr(r, "parked", ()))
    if stuck:
        x, y, yaw = r.base_pose()
        backed = None
        for dist in np.arange(0.1, max_back + 1e-6, 0.1):
            base = (x - dist * np.cos(yaw), y - dist * np.sin(yaw), yaw)
            if not all(r.can_unpark(h, base) for h in stuck):
                continue
            fail = drive(ctx, base, "straight back, to make room for the parked arm to fold in")
            if fail is None:
                backed = float(dist)
                e = r.retract()
            break
        ctx.note("tuck: a parked arm had no clear way to fold in", hands=stuck, backed_away_m=backed)
        left = sorted(getattr(r, "parked", ()))
        checks.append(Check("parked_arms_folded_in", not left, backed, max_back, "robot",
                            f"{' and '.join(stuck)} arm parked at its side had something in its way; "
                            + (f"folded in after backing away {backed:.1f} m" if not left else
                               f"still parked ({', '.join(left)}): no clear way within {max_back} m straight back")))
    checks += [Check(f"{h}_joint_error", v < 0.05, round(v, 3), 0.05, "robot") for h, v in e.items()]
    return SkillResult.from_checks(checks, "tuck:")
