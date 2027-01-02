"""Picking loose things up off any surface and putting them somewhere, without being told
where to hold them: grasps come from the thing's shape as it lies now. Written for clearing a
floor; `pick_up`, `put_in`, `put_on` and `put_back_where_found` know nothing about floors."""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, QhullError

from ..robot import SIDE
from ..core import Check, Context, SkillResult, skill
from ..robot import rot_about, tcp_frame
from ..simple_env import CHASSIS
from ..eyes import look, sees
from ..loose import eyes_for, home_of
from .manipulation import carried_bodies, drive as drive_straight_there, holding_checks, item_bodies, park_idle

DOWN = np.array([0.0, 0.0, -1.0])


def drive(ctx: Context, goal, label: str = "base", arms=()):
    """As _drive, and when something pushes the base on the way: back off the way it came, look where it is, find another way."""
    for k in range(3):
        fail = _drive(ctx, goal, label, arms)
        if not fail or fail.outputs["drive"].get("stopped") != "bumped" or k == 2:
            return fail
        r = ctx.robot
        ctx.note("bumped", label=label, at=[round(v, 3) for v in r.base_pose()], felt=round(r.felt))
        back, r.bump_force, keep = r.trail[-8:][0], None, r.bump_force
        r._drive_leg(*back, speed=0.1, timeout=4.0)
        r.bump_force = keep
        ctx.world.arrived()
    return fail


def _drive(ctx: Context, goal, label: str, arms=()):
    """Drive to a base pose; None once there. On a long way the wheels can lead the robot 14 cm astray, enough to hit a door
    frame or a table. So when it goes by its own eyes it stops about every 1.2 m to see where it is."""
    if sees(ctx):
        for _ in range(4):
            x, y, _a = ctx.robot.base_pose()
            way = ctx.robot.path_to(*goal, carried=carried_bodies(ctx))
            if way is None or np.hypot(goal[0] - x, goal[1] - y) < 1.6:
                break
            for wx, wy, wyaw in way:  # the first stretch that is long
                long = float(np.hypot(wx - x, wy - y))
                if long > 1.6:
                    wx, wy = x + 1.2 / long * (wx - x), y + 1.2 / long * (wy - y)
                if long > 0.5:
                    break
                x, y = wx, wy
            if np.hypot(wx - goal[0], wy - goal[1]) < 0.3 or drive_straight_there(ctx, (wx, wy, wyaw), "part of the way"):
                break
    return drive_straight_there(ctx, goal, label, arms)


def closing_in(R, axis=0) -> float:
    """Which way one axis of a pose points, seen from above (rad). Axis 1 of a hand is the direction its fingers close in."""
    return float(np.arctan2(R[1, axis], R[0, axis]))


TIP = 0.025  # m the fingertips reach past the TCP
FINGER_W = 0.024  # m, half the width of a finger along the hand's x
FINGER_T = 0.040  # m, room a finger needs beside the thing (its thickness and some spare)
PALM = 0.052  # m from the TCP back to the wrist housing, which is 20 cm wide
FLOOR_GAP = 0.003  # m kept under the fingertips


# ----------------------------------------------------------------------------- grasps
def grasps_from_above(points, max_opening: float, support_z: float, n_dirs: int = 24, obstacles=None, stiff: bool = True, spare: float = 0.035) -> list[dict]:
    """Ways to pinch a thing straight from above, best first, from points on its surface.

    For each direction the fingers can open along, the strip of the thing under the fingers
    is split where there are gaps, so a box too wide to span is held by one wall. A grasp
    must leave room for both fingers and for the wrist housing above, and a stiff thing is
    held by faces that lie along the fingers. spare: how much wider than the thing the hand opens. Best: close to the
    thing's middle, thin, and with the fingers well down its sides."""
    P = np.asarray(points, float)
    # its middle, going by where it is thick: a charger is held by its brick, not its cable
    mid = np.average(P, axis=0, weights=np.clip(P[:, 2] - support_z, 1e-4, None) ** 2)
    out = []
    for th in np.pi * np.arange(n_dirs) / n_dirs:
        o, a = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
        u, v = (P[:, :2] - mid[:2]) @ o, (P[:, :2] - mid[:2]) @ a
        Q = None if obstacles is None or not len(obstacles) else np.c_[(obstacles[:, :2] - mid[:2]) @ o, (obstacles[:, :2] - mid[:2]) @ a, obstacles[:, 2]]
        for off in np.arange(np.floor(v.min() / 0.01) * 0.01, v.max() + 1e-6, 0.01):
            s = np.abs(v - off) < FINGER_W
            if s.sum() < 6:
                continue
            s &= P[:, 2] > P[s, 2].max() - 0.055  # what lies deeper than the fingers go doesn't count
            if s.sum() < 6:
                continue
            us, zs = u[s], P[s, 2]
            order = np.argsort(us)
            cut = np.flatnonzero(np.diff(us[order]) > 0.03)
            groups = np.split(order, cut + 1)
            for k, grp in enumerate(groups):
                lo, hi, top = us[grp].min(), us[grp].max(), zs[grp].max()
                w = hi - lo
                if len(grp) < 4 or w + 0.012 > max_opening:
                    continue
                # the sides must run along the fingers: a corner or a taper is squeezed out of them
                sides = [us[grp][(v[s][grp] - off) * q > 0] for q in (-1, 1)]
                if min(map(len, sides)) < 3 or max(abs(sides[0].min() - sides[1].min()), abs(sides[0].max() - sides[1].max())) > 0.012 + 0.15 * w:
                    continue
                # nor does a corner that points straight at a finger hold
                ends = [us[grp][(v[s][grp] - off) * q > 0.012] for q in (-1, 1)]
                if stiff and min(map(len, ends)) and max(hi - min(e.max() for e in ends), max(e.min() for e in ends) - lo) > 0.013:
                    continue
                z = max(support_z + TIP + FLOOR_GAP, top - 0.030)
                if top < z - TIP + 0.008:  # the fingertips would pass over it
                    continue
                open_to = min(max_opening, w + spare)
                half = open_to / 2
                c = (lo + hi) / 2
                # other parts of the thing in the way of the fingers or the wrist housing
                near = np.abs(v - off) < 0.03
                fing = near & (np.abs(u - c) > half - 0.004) & (np.abs(u - c) < half + FINGER_T) & (P[:, 2] > z - TIP)
                palm = (np.abs(v - off) < 0.10) & (np.abs(u - c) < 0.10) & (P[:, 2] > z + PALM)
                if fing.any() or palm.any():
                    continue
                if Q is not None and ((np.abs(Q[:, 1] - off) < 0.035) & (np.abs(Q[:, 0] - c) < half + FINGER_T + 0.01) & (Q[:, 2] > z - TIP)).any():
                    continue
                deep = min(top - (z - TIP), 0.05)
                xy = mid[:2] + c * o + off * a
                # a finger that would meet something much lower than the rest has a cable beside a plug, not the plug
                edge = min(zs[grp][us[grp] < lo + 0.006].max(), zs[grp][us[grp] > hi - 0.006].max())
                loose = 0.06 if edge - support_z < 0.35 * (top - support_z) else 0.0
                cost = loose + float(np.hypot(c, off)) + 0.15 * w - 0.5 * deep + (0.05 if top - support_z < 0.6 * (P[:, 2].max() - support_z) else 0.0)
                out.append({"pos": np.array([*xy, z]), "R": tcp_frame(DOWN, [*o, 0.0]), "width": float(w), "opening": float(open_to), "cost": cost})
    out.sort(key=lambda q: q["cost"])
    picked = []  # different ones first: skip near copies of a better grasp
    for q in out:
        if all(np.linalg.norm(q["pos"] - p["pos"]) > 0.025 or abs(q["R"][:, 1] @ p["R"][:, 1]) < 0.8 for p in picked):
            picked.append(q)
    return picked


def _others(ctx: Context, item: str, near, radius=0.35):
    pts = [ctx.world.surface_points(o) for o in ctx.world.loose_objects() if o != item]
    pts = [p for p in pts if np.min(np.hypot(*(p[:, :2] - np.asarray(near)[:2]).T)) < radius]
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def _floor_points(ctx: Context, held: str):
    """Points on everything loose and low, the thing being picked too."""
    pts = [ctx.world.surface_points(o) for o in ctx.world.loose_objects() if o not in ctx.memory.get("held", {}).values()]
    pts = [p[::4] for p in pts if p[:, 2].min() < 0.05]
    return np.concatenate(pts) if pts else None


def _held(ctx: Context, item: str):
    return next((h for h, it in ctx.memory.get("held", {}).items() if it == item), None)


def fold_way_out(ctx: Context, enough: int = 300) -> bool:
    """Boxed in only because of how far the arms stick out (beside a doorway it drove through with them folded): fold them again."""
    r, held = ctx.robot, carried_bodies(ctx)
    if r.navigator is None or r.navigator.count(r, held) >= enough:
        return False
    with r.folded(held) as fold:
        ok = fold is not None and fold.navigator.count(r, fold.carried) >= enough
    return ok and r._fold_arms(fold.shapes, held)


def arm_for_driving(ctx: Context, hand: str, enough: int = 300):
    """Fold the empty arm. If the folded arm leaves the base boxed in where it stands (between
    furniture an elbow can be what sticks out), use the drawn-in shape it carries things in instead."""
    r = ctx.robot
    r.fold_arm(hand)
    nav = getattr(r, "navigator", None)
    if nav is None or nav.count(r) >= enough:
        return
    first = nav.count(r)
    shape = r.carry_shape(hand)
    if shape is not None and r.shape_arm(hand, shape, 1.0) and nav.count(r) <= first:
        r.fold_arm(hand)
    if nav.count(r) < enough and not fold_way_out(ctx):
        r.back_out()
    ctx.note("boxed in", places_folded=first, places_now=nav.count(r))


def raise_until_free(ctx: Context, hand: str, enough: int = 300):
    """If what the hand holds boxes the robot in (a cable hanging among chairs), lift it higher."""
    r = ctx.robot
    nav = getattr(r, "navigator", None)
    if nav is None:
        return
    first = now = nav.count(r, carried_bodies(ctx))
    start = z = r.tcp_pose(hand)[0][2]
    while now < enough and r.raise_hand(hand, 0.1):
        now, z = nav.count(r, carried_bodies(ctx)), r.tcp_pose(hand)[0][2]
    if now < enough and fold_way_out(ctx, enough):
        now = nav.count(r, carried_bodies(ctx))
    if first < enough:
        ctx.note("held thing boxed in", places=first, places_now=now, raised_m=round(float(z - start), 2))


# ----------------------------------------------------------------------------- looking
@skill(start="the cameras can see the area", success="everything loose on the area is listed, with where it lies",
       recovery="look again from another side", status="candidate", tags=("perception", "floor"))
def survey_loose(ctx: Context, on: str = "floor", save_as: str = "to_pick", below: float = 0.15, expect_clear: bool = False,
                 ignore: list | None = None):
    """List the loose things lying on the floor and remember where each was found. Things
    on a mat or in a basket where they belong are left out. With expect_clear the check
    fails if anything is there (except what is named in ignore)."""
    found, home, E = [], [], eyes_for(ctx)
    if E:
        E.survey()
    memory = ctx.memory.setdefault("found_at", {})
    leave = ctx.memory.get("leave_alone", lambda i: False)  # things the person wants the robot to work around
    for i in ctx.world.loose_objects():
        P = ctx.world.surface_points(i)
        if P[:, 2].min() > below or is_home(ctx, i) or leave(i):
            continue
        found.append(i)
        if i not in memory:
            p, R = ctx.world.pose(i)
            memory[i] = {"pos": p.tolist(), "R": R.tolist(), "yaw": float(np.arctan2(R[1, 0], R[0, 0]))}
        (home if home_of(ctx, i) else []).append(i)
    ctx.memory[save_as] = list(found)
    img = ctx.rec.snapshot("survey", cameras=["top"]) if ctx.rec else []
    left = [i for i in found if i not in (ignore or [])]
    if E and E.fooled:
        left.append(f"something at {E.fooled}")
    checks = [Check("floor_clear" if expect_clear else "things_found", (not left) if expect_clear else True, found,
                    "nothing" if expect_clear else None, "sim_state", real_robot="a detector on the head camera while driving through the room")]
    return SkillResult.from_checks(checks, "survey:", {"found": found, "have_a_home": home, "no_home": [i for i in found if i not in home], "image": img})


def is_home(ctx: Context, item: str) -> bool:
    """Whether a thing is where its house tool entry says it belongs."""
    home = home_of(ctx, item) or {}
    return bool(home.get("in") and ctx.world.inside(item, home["in"]) or home.get("on") and on_top(ctx, item, home["on"]))


def on_top(ctx: Context, item: str, surface: str) -> bool:
    """Lying on a flat top: its middle over it, and most of it on it (the end of a cable may hang down)."""
    t = ctx.tools.get(surface)["top"]
    P = ctx.world.surface_points(item)
    loc = rot_about([0, 0, 1], -t["yaw"]) @ (P.mean(0) - t["center"])
    up = P[:, 2] - t["center"][2]
    return bool(np.all(np.abs(loc[:2]) < t["half_size"]) and np.mean(up > -0.01) > 0.6 and up.max() > 0 and up[up > -0.01].min() < 0.03)


# ----------------------------------------------------------------------------- picking
def _as_aimed(r, hand, plan, z):
    """The plan with the arm as it was aimed just now, with the hand at height z: further moves go straight up or down from there."""
    now = [float(r.d.ctrl[a]) for a in r.ctrl.aids[SIDE[hand]]]
    return {**plan, "q": np.array(now[1:]), "z0": z - now[0]}


@skill(start="the hand is empty", success="the hand holds the thing and lifted it to carrying height",
       recovery="look again and try the next grasp; if none reaches, come back once other things are out of the way, or ask a person",
       hands="one", status="candidate", tags=("pick", "floor", "tidy"))
def pick_up(ctx: Context, item: str, hand: str = "right", carry_height: float = 1.0, tries: int = 3, choosy: bool = False, avoid: list | None = None):
    """Pick up a loose thing from wherever it lies, pinching it from above. Works out where to
    hold it from its shape, tries the next best grasp when one slips, and lifts it straight up
    to carry_height. choosy: only near its middle and straight across, so that it goes down again
    as it was; otherwise an end or corner that is less far to drive to will do. avoid: ways of holding it that were no use
    (the direction the fingers close in, rad from the thing's own x axis): others are taken if there are any."""
    r = ctx.robot
    held = ctx.memory.get("held", {})
    if hand in held and held[hand] != item:  # left over from a step that went wrong
        put_down_nearby(ctx, held[hand])
    if held.get(hand) == item:  # an earlier try to put it down failed
        return SkillResult.from_checks(holding_checks(ctx, item, [hand]), "pick:", {"already": "in the hand"})
    if hand in held:
        return SkillResult(False, [Check("start_hand_empty", False, held[hand], source="robot")], "start:hand_full")
    E = eyes_for(ctx)
    if E and not ctx.world.known(item):  # lost sight of: look round for it
        E.survey(stops=5)
    if E and not ctx.world.known(item):
        return SkillResult(False, [Check("start_seen", False, item, source="robot")], "start:not_seen")
    park_idle(ctx, hand)
    log, last = [], None
    if E and not E.sure(item):  # from across the room it was only roughly seen
        E.closer(item)
    glances = 0
    short = 0  # times the hand couldn't be brought over it: the base had come to stand otherwise than planned
    while len(log) - short < tries:
        if E and log and "gap_mm" in log[-1]:  # it slipped: where is it now?
            if not E.closer(item):
                ctx.world.forget(item)
                log.append({"why": "no longer seen"})
                break
        P = ctx.world.surface_points(item)
        tops = [t["top"]["center"][2] for k, t in ctx.tools.items.items() if "top" in t and on_top(ctx, item, k)]
        support = max([float(P[:, 2].min()), *tops])  # the end of a cable can hang below what it lies on
        cands = grasps_from_above(P, r.max_opening, support, obstacles=_others(ctx, item, P.mean(0)),
                                   spare=0.05 if E else 0.035)  # what was only seen may be a few mm beside and bigger than thought
        used = [q["at"] for q in log if q.get("at") is not None]
        new = [c for c in cands if all(np.linalg.norm(c["pos"] - P.mean(0) - np.array(q)) > 0.015 for q in used)]
        cands = new or (cands if E else [])  # it has looked again since, so the same place may do after all
        if not cands:
            log.append({"why": "no grasp fits its shape"})
            break
        if avoid:
            own = closing_in(ctx.world.pose(item)[1])
            good = [c for c in cands if c["cost"] < cands[0]["cost"] + 0.02]  # not for a grip near its edge, which tips it over
            cands = [c for c in good if all(abs(np.sin(closing_in(c["R"], 1) - own - a)) > 0.7 for a in avoid)] or cands
        near = [c for c in cands if c["cost"] < cands[0]["cost"] + (0.02 if choosy else 0.08)][:10]
        stats = {}
        options = [{"xy": c["pos"][:2], "yaw": float(np.arctan2(c["R"][1, 1], c["R"][0, 1])), "z_low": c["pos"][2], "z_high": c["pos"][2] + 0.25,
                    "cost": (80 if choosy else 12) * (c["cost"] - near[0]["cost"])} for c in near]
        plan = r.plan_down(hand, options, ignore=item_bodies(ctx, item), carried=carried_bodies(ctx), stats=stats, floor_points=_floor_points(ctx, item))
        if plan is None and (fold_way_out(ctx) or r.back_out()):  # it stands so close to something that no way out is clear
            plan = r.plan_down(hand, options, ignore=item_bodies(ctx, item), carried=carried_bodies(ctx), stats=stats, floor_points=_floor_points(ctx, item))
        if plan is None:
            ctx.note("no place to stand", item=item, **{k: str(v) for k, v in stats.items()})
            log.append({"why": "nowhere to stand", "stats": {k: str(v) for k, v in stats.items()}})
            break
        grasp = near[plan["option"]]
        fail = drive(ctx, plan["base"], f"to {item}", [dict(hand=hand, plan=plan, z=grasp["pos"][2] + 0.25)])
        if fail:
            log.append({"why": "did not get there"})
            last = fail
            break
        if E and glances < 2:
            glances += 1
            moved = E.glance(item)
            if moved > 0.01:
                ctx.note("not quite where it seemed", item=item, mm=round(moved * 1000), off_mm=E.off(item))
                continue
        if not E and sees(ctx) and glances < 2:  # a thing of known shape: look at it from here
            glances += 1
            was = ctx.world.pose(item)[0].copy()
            if not look(ctx, item).get(item) and getattr(ctx.world, "shifted", {}).get(item, 1.0) > 0.015:
                # not seen now, and never seen twice in the same place: no reaching in on that
                glances -= 1  # it has to be seen before the hand goes in
                log.append({"why": "not seen from close by"})
                ctx.note("not seen from close by", item=item)
                continue
            moved = float(np.linalg.norm(ctx.world.pose(item)[0] - was))
            if moved > 0.004:
                ctx.note("not quite where it seemed", item=item, mm=round(moved * 1000))
                continue
        grasp = near[plan["option"]]
        pos = grasp["pos"]
        lay = ctx.world.pose(item)
        r.set_gripper(hand, grasp["opening"])
        if not r.shape_arm(hand, plan, pos[2] + 0.25):
            log.append({"why": "no clear way for the arm"})
            r.back_out()
            r.fold_arm(hand)
            continue
        off = r.move_down_up(hand, plan, pos[2] + 0.08, 0.8, goal=pos[:2])
        if (E and off > 0.02 or not E and sees(ctx) and off > 0.012) and short < 2:  # plan again from where it stands now, rather than close beside it
            short += 1
            log.append({"why": "the hand stays beside it", "off_mm": round(off * 1000)})
            ctx.note("the hand stays beside it", item=item, off_mm=round(off * 1000), base_off=[round(a - b, 3) for a, b in zip(r.base_pose(), plan["base"])])
            r.move_down_up(hand, plan, pos[2] + 0.30, 0.8)
            r.fold_arm(hand)
            continue
        if not E and sees(ctx):  # go down from where it was aimed just now, not back to where the plan had it
            plan = _as_aimed(r, hand, plan, pos[2] + 0.08)
        blocked = False
        for above, secs in ((0.08, 0.0), (0.02, 0.6)):  # the last bit slowly: the hand dips a little as it stops
            if secs:
                r.move_down_up(hand, plan, pos[2] + above, secs)
            short_by = float(r.tcp_pose(hand)[0][2] - pos[2] - above)
            if short_by > 0.015:  # it stands on something, which isn't where it was thought to be: no pressing on
                ctx.note("something under the hand", item=item, short_mm=round(1000 * short_by))
                blocked = True
                break
        if blocked:
            log.append({"why": "something under the hand"})
            r.move_down_up(hand, plan, pos[2] + 0.35, 1.0)
            r.fold_arm(hand)
            continue
        err = r.move_down_up(hand, plan, pos[2], 0.4, goal=pos[:2])
        gap = r.close_gripper(hand)
        if E:
            E.gripped(item, lay, pos, hand)
        r.move_down_up(hand, plan, pos[2] + 0.12, 0.7)
        # much thinner between the fingers than it looked: they caught an edge or a cable, not its body
        ok = gap > 0.5 * grasp["width"] - 0.005 and all(c.passed for c in holding_checks(ctx, item, [hand]))
        if ok:
            top = r.highest(hand, plan, carry_height)
            r.move_down_up(hand, plan, top, max(1.0, (top - pos[2]) / 0.3))
            r.wait(0.3)
            ok = all(c.passed for c in holding_checks(ctx, item, [hand]))
        entry = {"at": (pos - P.mean(0)).round(3).tolist(), "width_mm": round(grasp["width"] * 1000), "gap_mm": round(gap * 1000),
                 "tcp_error_mm": round(err * 1000, 1), "held": ok}
        log.append(entry)
        ctx.note("grasp", item=item, **entry)
        if ok:
            ctx.memory.setdefault("held", {})[hand] = item
            ctx.memory.setdefault("picked_from", {})[item] = (lay[0].copy(), lay[1].copy())  # by the last look before the hand closed on it
            if E:
                if item in ctx.memory.get("found_at", {}):  # where the part that is in the fingers lay at first
                    ctx.memory["found_at"][item].setdefault("gripped", [float(v) for v in pos])
                E.picked(item, r.tcp_pose(hand)[0])
            P = ctx.world.surface_points(item)
            carry_height += min(max(0.0, carry_height - 0.08 - float(P[:, 2].min())), 0.25)  # a thing that hangs down goes higher
            shape = r.carry_shape(hand, float(np.max(np.hypot(*(P[:, :2] - r.tcp_pose(hand)[0][:2]).T))) if len(P) else 0.12)
            if shape is not None:  # draw it in for the drive; if there's no clear way, drive as it is
                r.shape_arm(hand, shape, carry_height, seconds=2.5, held=item_bodies(ctx, item))
            raise_until_free(ctx, hand)
            break
        r.set_gripper(hand, r.max_opening)
        r.move_down_up(hand, plan, pos[2] + 0.35, 1.0)
        r.fold_arm(hand)
        r.wait(0.5)
    if _held(ctx, item) is None:
        if last is not None:
            last.outputs["grasps"] = log
            return last
        return SkillResult(False, [Check("picked", False, log, source="robot")], f"pick:{log[-1].get('why', 'slipped')}", {"grasps": log})
    low = float(ctx.world.surface_points(item)[:, 2].min())
    checks = holding_checks(ctx, item, [hand]) + [Check("lifted_clear_m", low > 0.15, round(low, 2), 0.15, "sim_state", "its lowest point above the floor",
                                                        real_robot="head camera sees the floor under the hand")]
    return SkillResult.from_checks(checks, "pick:", {"grasps": log, "tries": len(log) - short})


# ----------------------------------------------------------------------------- putting down
def _hangs(ctx: Context, item: str):
    """(point of a held thing to aim with, how far it hangs below the hand, whether it is limp).
    A stiff thing is aimed by its middle. One that dangles far below the hand (a cable) is
    aimed by the part in the fingers, since the rest will lie wherever it falls."""
    p, _ = ctx.robot.tcp_pose(_held(ctx, item))
    P = ctx.world.surface_points(item)
    hang = float(p[2] - P[:, 2].min())
    limp = hang > 0.16 and ctx.tools.items.get(item, {}).get("looks", {}).get("limp") is not False  # a tall bottle is known to be stiff
    return (p if limp else P.mean(0)), hang, limp


def _put(ctx: Context, item: str, goals, rise: float, low_gap: float, label: str, open_extra: float = 0.03, tcp_min: float | None = None, into: str | None = None):
    """Let go of a held thing at the easiest of `goals`: [(x, y, support height, turn)], where
    the thing's middle goes to (x, y), turned by `turn` from how it hangs now. `rise`: how far
    above that its lowest point comes in and leaves. Returns None, or the failed result."""
    r, hand = ctx.robot, _held(ctx, item)
    if hand is None:
        return SkillResult(False, [Check("start_holds_item", False, source="robot")], "start:not_held")
    p, R = r.tcp_pose(hand)
    aim, hang, limp = _hangs(ctx, item)
    off = aim - p
    full = hang
    if limp:  # the end that dangles touches down first: go on until the held part is nearly there
        hang = 0.04
    yaw0 = float(np.arctan2(R[1, 1], R[0, 1]))
    P = ctx.world.surface_points(item)
    wide = float(np.max(np.hypot(*(P[:, :2] - P.mean(0)[:2]).T)))  # half its size
    discs = np.array([[0.0, 0.0, wide]])
    if wide > 0.25 and not limp:  # one disc round a bat would keep the base further off than the arm is long: a row of small ones along it
        Q = P[:, :2] - P.mean(0)[:2]
        k = [int(np.argmax(np.hypot(*Q.T)))]
        while len(k) < 14:
            k.append(int(np.argmax(np.min([np.hypot(*(Q - Q[j]).T) for j in k], axis=0))))
        discs = np.c_[Q[k], np.full(len(k), 0.04)]
    options = []
    for x, y, z, turn in goals:
        o = rot_about([0, 0, 1], turn) @ [off[0], off[1], 0.0]
        mid = rot_about([0, 0, 1], turn) @ [*(P.mean(0) - aim)[:2], 0.0]
        low = z + hang + low_gap
        if tcp_min is not None:
            low = max(low, tcp_min)
        options.append({"xy": (x - o[0], y - o[1]), "yaw": yaw0 + turn, "either_way": False, "clear": np.c_[(discs[:, :2] @ rot_about([0, 0, 1], turn)[:2, :2].T) + [x + mid[0], y + mid[1]], discs[:, 2]] if z < 0.05 else None, "z_low": low, "z_high": max(z + rise + min(full, 0.55 if limp else 0.25), low + 0.03)})

    def lost():
        ctx.memory["held"].pop(hand, None)
        r.set_gripper(hand, r.max_opening)
        r.fold_arm(hand)
        if eyes_for(ctx):
            eyes_for(ctx).let_go(item, dropped=True)
        return SkillResult(False, [Check("still_held", False, source="robot")], "put:lost_on_the_way")

    avoid = []
    bodies = item_bodies(ctx, item)
    for k in range(4 if limp else 3):
        if limp and k >= 2:
            bodies = []  # a cable end that brushes over the table does no harm; don't let it rule out every place
        stats = {}
        plan = r.plan_down(hand, options, ignore=item_bodies(ctx, item), carried=carried_bodies(ctx), stats=stats, floor_points=_floor_points(ctx, item), avoid=avoid)
        if plan is None and not avoid and (fold_way_out(ctx) or r.back_out()):  # boxed in where the last step ended
            plan = r.plan_down(hand, options, ignore=item_bodies(ctx, item), carried=carried_bodies(ctx), stats=stats, floor_points=_floor_points(ctx, item))
        if plan is None:
            ctx.note("no place to put it from", item=item, where=label, places=len(goals), **{k: str(v) for k, v in stats.items()})
            return SkillResult(False, [Check("base_pose_found", False, {k: str(v) for k, v in stats.items()}, source="robot", detail=f"{len(goals)} places")],
                               "put:arm_blocked" if avoid else "put:nowhere_to_stand")
        o = options[plan["option"]]
        fail = drive(ctx, plan["base"], f"to {label}", [dict(hand=hand, plan=plan, z=o["z_high"], seconds=2.5, held=bodies)])
        if fail:
            return fail
        if not all(c.passed for c in holding_checks(ctx, item, [hand])):
            return lost()
        if r.shape_arm(hand, plan, o["z_high"], seconds=2.5, held=bodies):
            # the thing may have shifted in the hand on the way: aim it, not the hand
            want = np.array(goals[plan["option"]][:2]) - (_hangs(ctx, item)[0] - r.tcp_pose(hand)[0])[:2]
            want = want if np.linalg.norm(want - o["xy"]) < 0.08 else o["xy"]
            if eyes_for(ctx) or not sees(ctx) or limp:
                break
            # By camera the base stops a cm or two off, and aiming makes up for that: no longer quite the way down that was
            # planned. A wrist came down on the bottle next door, stuck there, and the hand let go 10 cm up. So look again first.
            r.move_down_up(hand, plan, o["z_high"], 0.3, goal=want)
            plan = _as_aimed(r, hand, plan, o["z_high"])
            if r._arm_path_clear(hand, [np.r_[o["z_low"] + 0.03 - plan["z0"], plan["q"]]], held=bodies, room=0.008):
                # aimed before it touches down: once it stands, friction holds it, aiming winds the arm up, and the
                # opening hand springs aside (10 cm, measured) and knocks it over
                r.move_down_up(hand, plan, o["z_low"] + 0.03, 1.2, goal=want)
                plan = _as_aimed(r, hand, plan, o["z_low"] + 0.03)
                r.move_down_up(hand, plan, o["z_low"], 0.5)
                high = float(r.tcp_pose(hand)[0][2]) - o["z_low"]
                if high < 0.02:
                    break
                ctx.note("didn't get down", item=item, where=label, still_up_mm=round(1000 * high))
                r.move_down_up(hand, plan, o["z_high"], 0.8)
        ctx.note("arm blocked", by=getattr(r, "arm_block", None), at=[round(v, 3) for v in plan["base"]], where=label)
        avoid.append(plan["base"])
        r.back_out()
    else:
        return SkillResult(False, [Check("arm_way_clear", False, source="robot")], "put:arm_blocked")
    if not all(c.passed for c in holding_checks(ctx, item, [hand])):
        return lost()
    if eyes_for(ctx) or not sees(ctx) or limp:
        r.move_down_up(hand, plan, o["z_low"], 1.2, goal=want)
    r.set_gripper(hand, min(r.max_opening, r.gripper_opening(hand) + open_extra), 0.8)
    r.wait(0.3)
    r.move_down_up(hand, plan, o["z_low"] + 0.10, 0.8)
    r.move_down_up(hand, plan, max(o["z_high"], o["z_low"] + 0.10), 0.8)
    ctx.memory["held"].pop(hand, None)
    arm_for_driving(ctx, hand)
    if eyes_for(ctx):
        eyes_for(ctx).let_go(item, into)
    return None


@skill(start="a hand holds the thing", success="the thing is inside the container and the hand is empty",
       recovery="if it missed, pick it up again; if the container is out of reach, try the other side", hands="one", status="candidate",
       tags=("place", "container", "tidy"))
def put_in(ctx: Context, item: str, container: str):
    """Drop a held thing into an open container (hamper, basket, bin)."""
    c, half, Rc = ctx.world.container_opening(container)
    yaw = float(np.arctan2(Rc[1, 0], Rc[0, 0]))
    goals = [(c[0], c[1], c[2] - 0.12, t) for t in np.arange(-6, 6) * np.pi / 6]
    fail = _put(ctx, item, goals, 0.16, 0.0, container, tcp_min=c[2] + 0.045, into=container)
    if fail:
        return fail
    return SkillResult.from_checks([Check("inside", ctx.world.inside(item, container), container, None, "sim_state", f"turned {yaw:.2f}",
                                          real_robot="head camera looks into the container")], "put_in:")


def _outline(points):
    """The tightest rectangle round a thing seen from above: (angle of its first side, half sizes, centre)."""
    P, best = np.asarray(points)[:, :2], None
    for th in np.arange(0, np.pi / 2, np.pi / 36):
        Q = P @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])  # in axes turned by th
        lo, hi = Q.min(0), Q.max(0)
        if best is None or np.prod(hi - lo) < best[0]:
            best = (np.prod(hi - lo), th, (hi - lo) / 2, np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ (lo + hi) / 2)
    return best[1:]


def _filled(xy, step=0.02):
    """Points all over the ground a thing covers, seen from above, from points on it. Of an open box the camera may
    have seen the rim alone, and the room inside is not free."""
    xy = np.asarray(xy, float)
    lo, hi = xy.min(0), xy.max(0)
    grid = np.stack(np.meshgrid(*(np.arange(a, b, step) for a, b in zip(lo, hi))), -1).reshape(-1, 2)
    try:
        return np.concatenate([xy, grid[Delaunay(xy).find_simplex(grid) >= 0]])
    except QhullError:  # all in a line
        return xy


def _reaches_floor(ctx: Context, item: str, surface: str) -> bool:
    """Whether a thing's cable is long enough to hang from that top down to the floor, in the vacuum's way."""
    long = (ctx.tools.get(item).get("looks") or {}).get("length") or 0.0
    return long > ctx.tools.get(surface)["top"]["center"][2]


def free_spots(ctx: Context, item: str, surface: str, step=0.04, margin=0.02, gap=0.05, part=1.0):
    """Places [(x, y, turn)] on a flat top where the thing fits beside what is there, square to
    the edges, those nearest the robot first; and the height of the top. (x, y) is where the
    point that _hangs aims with goes. With part < 1 only that much of its half size has to be on
    the top: its ends may stick out over the edge."""
    t = ctx.tools.get(surface)["top"]
    P = ctx.world.surface_points(item)
    th, ext, mid = _outline(P)
    aim = P.mean(0)
    if _held(ctx, item):
        aim, _, limp = _hangs(ctx, item)
        if limp:
            ext, mid = np.maximum(ext, 0.10), aim[:2]
    cable = _reaches_floor(ctx, item, surface)
    c, Rz = np.array(t["center"], float), rot_about([0, 0, 1], t["yaw"])
    others = [ctx.world.surface_points(o) for o in ctx.world.loose_objects() if o != item]
    others = [_filled((o[:, :2] - c[:2]) @ Rz[:2, :2]) for o in others if o[:, 2].min() < c[2] + 0.05 and o[:, 2].max() > c[2]]
    bx, by, _ = ctx.robot.base_pose()
    out = []
    for k in range(4):
        turn = t["yaw"] + k * np.pi / 2 - th
        e = ext if k % 2 == 0 else ext[::-1]
        room = np.array(t["half_size"]) - part * e - margin
        if cable and (room >= 0).all():  # well away from the edges, as far as the top allows
            room = np.minimum(room, np.maximum(np.array(t["half_size"]) - 0.20, 0.0))
        if (room < 0).any():
            continue
        back = rot_about([0, 0, 1], turn)[:2, :2] @ (aim[:2] - mid)
        for x in np.unique(np.r_[np.arange(-room[0], room[0], step), room[0]]):
            for y in np.unique(np.r_[np.arange(-room[1], room[1], step), room[1]]):
                if all((np.maximum(np.abs(o - [x, y]) - e, 0) ** 2).sum(1).min() > gap**2 for o in others):
                    w = c[:2] + Rz[:2, :2] @ [x, y] + back
                    out.append((float(w[0]), float(w[1]), float(turn)))
    out.sort(key=lambda q: np.hypot(q[0] - bx, q[1] - by))
    spread = []  # a few that are not next to each other
    for q in out:
        if all(np.hypot(q[0] - s[0], q[1] - s[1]) > 0.12 or abs(np.sin((q[2] - s[2]) / 2)) > 0.1 for s in spread):
            spread.append(q)
    return spread, float(c[2])


@skill(start="a hand holds the thing", success="the thing lies on the surface and the hand is empty",
       recovery="if it fell off, pick it up again; if there is no room, use another surface", hands="one", status="candidate",
       tags=("place", "surface", "tidy"))
def put_on(ctx: Context, item: str, surface: str):
    """Set a held thing down on a flat top (table, cabinet, mat), in a free spot, the way up it was found."""
    fail = SkillResult(False, [Check("room_on_surface", False, surface, source="sim_state")], "put_on:no_room")
    # with room for the open fingers beside it, or else closer to its neighbours, or else with its ends over the edge
    for part, gap in ((1.0, 0.10), (1.0, 0.05), (0.6, 0.05)):
        spots, z = free_spots(ctx, item, surface, part=part, gap=gap)
        if spots:
            fail = _put(ctx, item, [(x, y, z, t) for x, y, t in spots[:40]], 0.08, 0.006, surface)
        if not fail or _held(ctx, item) is None:
            break
    if fail:
        return fail
    return SkillResult.from_checks([Check("on_surface", on_top(ctx, item, surface), surface, None, "sim_state", real_robot="head camera")], "put_on:")


@skill(start="a hand holds the thing; survey_loose saw where it lay", success="the thing is back within 10 cm of where it was found",
       recovery="pick it up and try again", hands="one", status="candidate", tags=("place", "floor", "tidy"))
def put_back_where_found(ctx: Context, item: str, limit: float = 0.10):
    """Put a held thing back on the floor where survey_loose first found it, turned as it was."""
    f = ctx.memory.get("found_at", {}).get(item)
    if f is None:
        return SkillResult(False, [Check("start_found_at_known", False, source="robot")], "start:unknown_place")
    p, R = ctx.world.pose(item)
    turn = f["yaw"] - float(np.arctan2(R[1, 0], R[0, 0]))
    goals = []
    for t in (0.0, 0.26, -0.26, np.pi, np.pi + 0.26, np.pi - 0.26):  # as it lay, or the other way round
        m = rot_about([0, 0, 1], turn + t) @ (_hangs(ctx, item)[0] - p)  # so that its own origin, not its middle, gets back
        goals.append((f["pos"][0] + m[0], f["pos"][1] + m[1], 0.0, turn + t))
    plug = f.get("gripped") if eyes_for(ctx) and _hangs(ctx, item)[2] else None
    if plug:  # a cable lies differently each time; its plug, which is what gets gripped, goes back to where that was
        goals = [(plug[0], plug[1], 0.0, turn + t) for t in np.arange(0, 2 * np.pi, 0.5)]
    fail = _put(ctx, item, goals, 0.15, 0.004, "where it was found")
    if fail:
        return fail
    e = float(np.hypot(*(ctx.world.pose(item)[0][:2] - np.array(f["pos"][:2]))))
    if plug:
        P = ctx.world.surface_points(item)
        e = float(np.hypot(*(P[P[:, 2] >= np.quantile(P[:, 2], 0.9), :2].mean(0) - plug[:2])))
    return SkillResult.from_checks([Check("back_within_m", e < limit, round(e, 3), limit, "sim_state", real_robot="head camera")], "put_back:")


@skill(start="a hand holds the thing", success="the thing is in its home, or back where it was found if it has none",
       recovery="as for put_in and put_back_where_found", hands="one", status="candidate", tags=("place", "tidy"))
def restore(ctx: Context, item: str):
    """For things set aside for a while. One with a home that could not be reached before
    goes there now that the floor is clear; the rest go back to where they were found."""
    if _held(ctx, item) is None:
        return SkillResult(False, [Check("start_holds_item", False, source="robot")], "start:not_held")
    home = home_of(ctx, item)
    if home:
        res = put_in(ctx, item, home["in"]) if home.get("in") else put_on(ctx, item, home["on"])
        if res.ok or _held(ctx, item) is None:
            return res
    return put_back_where_found(ctx, item)


def put_back_order(items, blocks, goals, far, served):
    """An order in which nothing set down cuts off what is still to be done: next is the
    farthest thing whose place, once taken, leaves all goals of the others within reach (or
    costs the fewest). blocks[i]: base poses lost once i lies in its place; goals[i]: places
    the hand must still get to for i; far[i]: how far its place is to drive; served(goal,
    blocked) -> bool."""
    left, order, blocked = sorted(items, key=lambda i: -far[i]), [], set()
    could = {(i, k): served(g, blocked) for i in left for k, g in enumerate(goals[i])}
    while left:
        def lost(i):
            b = blocked | blocks[i]
            return sum(could[j, k] and not served(g, b) for j in left if j != i for k, g in enumerate(goals[j]))

        nxt = min(left, key=lost)  # the first, so the farthest, of equals
        left.remove(nxt)
        order.append(nxt)
        blocked |= blocks[nxt]
    return order


@skill(start="the robot stands outside the doorway, arms folded, and the floor is clear", success="the things to put back are listed in a workable order",
       recovery="go to the doorway and plan again", status="candidate", tags=("plan", "tidy"))
def plan_put_back(ctx: Context, items_from: str = "waiting", save_as: str = "to_put_back"):
    """Order the things that wait to be put back. Those with a home come first, while the
    floor is clear (nearest first); then the ones that go back on the floor, from the far end
    towards the door, so that none of them ends up in the way to the next."""
    items = list(dict.fromkeys(ctx.memory.get(items_from, [])))
    for i, f in ctx.memory.get("found_at", {}).items():  # and whatever ended up somewhere else on the way
        if i not in items and ctx.world.pose(i)[0][2] > -1 and not is_home(ctx, i) and np.hypot(*(ctx.world.pose(i)[0][:2] - np.array(f["pos"][:2]))) > 0.10:
            items.append(i)
    home = [i for i in items if home_of(ctx, i)]
    rest = [i for i in items if i not in home]
    nav, r = getattr(ctx.robot, "navigator", None), ctx.robot
    here = np.array(r.base_pose()[:2])
    if nav is None:  # as the crow flies
        order = sorted(rest, key=lambda i: -np.hypot(*(np.array(ctx.memory["found_at"][i]["pos"][:2]) - here)))
    else:
        nav.survey(r)
        keys, poses, dist = nav.nodes()
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])

        def seen_from_base(xy):  # (ahead, to the left) of every base pose
            dx, dy = xy[0] - poses[:, 0], xy[1] - poses[:, 1]
            return c * dx + s * dy, c * dy - s * dx

        def serving(xy):  # where the right hand comes down in front of the base
            u, v = seen_from_base(xy)
            return (u > 0.42) & (u < 0.62) & (np.abs(v) < 0.15)

        known = {}

        def reached(blocked):
            k = frozenset(blocked)
            if k not in known:
                known[k] = nav.still_reached(k)
            return known[k]

        blocks, goals, far = {}, {}, {}
        for i in rest:
            f = ctx.memory["found_at"][i]
            p, R = ctx.world.pose(i)
            P = (ctx.world.surface_points(i) - p) @ R @ np.array(f["R"]).T + f["pos"]  # as it will lie
            hit = np.zeros(len(poses), bool)
            for q in P[::8]:
                u, v = seen_from_base(q)
                hit |= (u > CHASSIS[0][0] - 0.05) & (u < CHASSIS[0][1] + 0.05) & (v > CHASSIS[1][0] - 0.05) & (v < CHASSIS[1][1] + 0.05)
            blocks[i] = {keys[k] for k in np.flatnonzero(hit)}
            goals[i] = [{keys[k] for k in np.flatnonzero(serving(xy))} for xy in (P.mean(0), ctx.world.surface_points(i).mean(0))]
            at = serving(P.mean(0))
            far[i] = float(dist[at].min()) if at.any() else float(np.hypot(*(P.mean(0)[:2] - here)))
        order = put_back_order(rest, blocks, goals, far, lambda g, b: bool(g & reached(b)))
    home.sort(key=lambda i: np.hypot(*(ctx.world.pose(i)[0][:2] - here)))
    ctx.memory[save_as] = home + order
    return SkillResult.from_checks([Check("all_listed", len(home + order) == len(items), home + order, len(items), "sim_state")], "plan:",
                                   {"with_a_home": home, "back_on_the_floor": order})


def home_place(home):
    return (home or {}).get("in") or (home or {}).get("on")


@skill(start="a hand holds the thing", success="the thing lies on the floor near the robot and the hand is empty",
       recovery="move somewhere with more room", hands="one", status="candidate", tags=("place", "floor", "tidy"))
def put_down_nearby(ctx: Context, item: str, within: float = 1.5):
    """Set a held thing down on the nearest free piece of floor, to have the hand back."""
    others, fail = _floor_points(ctx, item), None
    for reach, step in ((within, 0.2), (within + 2.5, 0.35)):
        raise_until_free(ctx, _held(ctx, item))  # what the hand holds may be what keeps it here
        x, y, _ = ctx.robot.base_pose()
        goals = []
        for d in np.arange(0.4, reach, step):
            for a in np.arange(0, 2 * np.pi, 0.5):
                p = np.array([x + d * np.cos(a), y + d * np.sin(a)])
                if others is None or np.min(np.hypot(*(others[:, :2] - p).T)) > 0.3:
                    goals += [(p[0], p[1], 0.0, t) for t in (0.0, 1.0, -1.0)]
        fail = _put(ctx, item, goals, 0.15, 0.004, "free floor")
        if not fail or _held(ctx, item) is None:
            break
    if fail and _held(ctx, item) is not None and _lower_here(ctx, item, others):
        fail = None
    return fail or SkillResult.from_checks([Check("hand_empty", True, source="robot")])


def _lower_here(ctx: Context, item: str, others) -> bool:
    """The last way to have the hand back: down on the lift alone, the arm as it is, if the floor below is free."""
    r, hand = ctx.robot, _held(ctx, item)
    r.back_out()
    p = r.tcp_pose(hand)[0]
    q = np.array([r.d.ctrl[a] for a in r.ctrl.aids[hand[0]]])
    plan = {"z0": float(p[2] - q[0]), "q": q[1:]}
    z = _hangs(ctx, item)[1] + 0.004
    low = float(r.m.jnt_range[r.ctrl.jids[hand[0]][0]][0])
    P = ctx.world.surface_points(item)
    wide = float(np.max(np.hypot(*(P[:, :2] - p[:2]).T)))
    if z - plan["z0"] < low or (others is not None and len(others) and np.min(np.hypot(*(others[:, :2] - p[:2]).T)) < wide + 0.08):
        return False
    if r.arm_way(hand, plan, z, held=item_bodies(ctx, item)) is None:
        return False
    ctx.note("lowered where it stood", item=item)
    r.move_down_up(hand, plan, z, 2.0)
    r.set_gripper(hand, min(r.max_opening, r.gripper_opening(hand) + 0.03), 0.8)
    r.wait(0.3)
    r.move_down_up(hand, plan, z + 0.15, 1.0)
    ctx.memory["held"].pop(hand, None)
    arm_for_driving(ctx, hand)
    if eyes_for(ctx):
        eyes_for(ctx).let_go(item)
    return True


@skill(start="a hand holds the thing", success="the thing is where it belongs, or on the holding surface if it has no place of its own",
       recovery="as for put_in and put_on", hands="one", status="candidate", tags=("place", "tidy"))
def put_away(ctx: Context, item: str, no_home: list = ("cabinet",)):
    """Take a held thing to its home from the house tool list (into a container or onto a
    surface). A thing with no home goes on the first of the surfaces `no_home` that has
    room and can be reached, and onto the list `waiting`, to be put back later. So does a
    thing whose home can't be reached; if nothing can, it goes back on the floor."""
    if _held(ctx, item) is None:
        return SkillResult(False, [Check("start_holds_item", False, source="robot")], "start:not_held")
    home = home_of(ctx, item)
    surfaces = [no_home] if isinstance(no_home, str) else list(no_home)
    surfaces.sort(key=lambda s: _reaches_floor(ctx, item, s))  # low tops last for a thing with a long cable
    went, why, res = None, [], None
    if home:
        went = home_place(home)
        res = put_in(ctx, item, went) if home.get("in") else put_on(ctx, item, went)
        if not res.ok:
            why.append(f"{went}: {res.failure}")
    if (res is None or not res.ok) and _held(ctx, item):
        for place in surfaces:
            if _held(ctx, item) is None:
                break
            if place == home_place(home):
                continue
            r2 = put_on(ctx, item, place)
            if r2.ok:
                ctx.memory.setdefault("waiting", []).append(item)
                went, res = place, r2
                break
            why.append(f"{place}: {r2.failure}")
            res = res or r2
    if _held(ctx, item):  # nothing worked: don't keep it from the next job
        back = put_back_where_found(ctx, item)
        went = "where it was found"
        if _held(ctx, item):
            back, went = put_down_nearby(ctx, item), "the floor nearby"
        why.append(f"{went}: {'ok' if back.ok else back.failure}")
    elif not res.ok:
        went = "dropped"
    res.outputs.update(went_to=went, **({"tried": why} if why else {}))
    return res


# ----------------------------------------------------------------------------- the vacuum
@skill(start="the floor was surveyed", success="the vacuum took the start command, ran into nothing and could cover most of the open floor",
       recovery="pick up what it ran into and start it again", status="candidate", tags=("device", "floor"))
def run_vacuum(ctx: Context, min_cover: float = 0.95):
    """Start the robot vacuum. The robot should be out of its way first. With the phone app's hub, that asks the person or Home Assistant, and the robot
    waits until it is over (app/vacuum.py); what the simulated vacuum would have met is worked out either way."""
    from .. import control

    came = control.vacuum(ctx.robot.wait, lambda: [(i, *ctx.world.pose(i)[0][:2]) for i in ctx.world.loose_objects()
                                                   if ctx.world.surface_points(i)[:, 2].min() < 0.15 and not is_home(ctx, i)])
    out = {**ctx.devices["vacuum"].start(), **(came or {})}
    return SkillResult.from_checks([Check("ran_into_nothing", not out["ran_into"], out["ran_into"], "nothing", "sim_state", real_robot="the vacuum reports itself stuck"),
                                    Check("floor_covered", out["covered"] >= min_cover, out["covered"], min_cover, "sim_state",
                                          "share of the open floor its body can pass over", real_robot="the vacuum's own map")], "vacuum:", out)


@skill(start="a clear way there exists", success="the base is there, arms folded", recovery="tuck the arms and try again", status="candidate", tags=("base",))
def go_to(ctx: Context, place: str):
    """Drive the base to a named place from the house tool list (kind `place`), arms folded first."""
    loc = ctx.tools.get(place)["location"]
    for h in ctx.robot.hands:
        if h not in ctx.memory.get("held", {}):
            ctx.robot.fold_arm(h)  # stays as it is if there is no clear way to fold
    goal = (loc["pos"][0], loc["pos"][1], np.radians(loc.get("yaw_deg", 0.0)))
    fail = drive(ctx, goal, f"to {place}")
    if fail and fail.outputs["drive"].get("stopped") == "stalled":  # ran into something: back off a little and look for another way
        ctx.robot.push_ahead(-0.10)
        ctx.robot.push_ahead(0)
        fail = drive(ctx, goal, f"to {place}, again")
    return fail or SkillResult.from_checks([Check("arrived", True, source="robot")])
