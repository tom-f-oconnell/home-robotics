"""Candidate: move something that stands on the floor by pinching its rim and driving."""

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.eyes import look, sees
from homebot.robot import rot_about
from homebot.skills.manipulation import carried_bodies, drive, grasp_tcp, holding_checks, home_of, item_bodies, let_go, look_again, park_idle, reach_from_above, room_for


def _base_in_item(p, yaw, base):
    d = rot_about([0, 0, 1], -yaw) @ np.array([base[0] - p[0], base[1] - p[1], 0.0])
    return d[0], d[1], base[2] - yaw


def _base_from_item(p, yaw, rel):
    d = rot_about([0, 0, 1], yaw) @ np.array([rel[0], rel[1], 0.0])
    return float(p[0] + d[0]), float(p[1] + d[1]), float(yaw + rel[2])


def _ways(ctx, base, ends):
    """Clear ways to bring the held item to the spot: straight there, or back from the wall, along, and in again."""
    r, held = ctx.robot, carried_bodies(ctx)
    back = lambda b, d: (b[0] - d * np.cos(b[2]), b[1] - d * np.sin(b[2]), b[2])  # noqa: E731
    for d in (0.0, 0.5, 0.7, 0.9, 0.3):
        for e in ends:
            way = [back(base, d), back(e, d), e] if d else [e]
            if r.keep_out and any(r.keep_out(*w) for w in way):
                continue
            if r.route_clear(way, held)[0]:
                yield way


@skill(start="the hand is empty; the item stands on a hard floor and has a rim or edge to pinch",
       success="the item stands within `tolerance` of the spot, upright, and the hand is empty",
       recovery="try the other grasp point; if the hand slipped off, grip and drag again from where it stands now",
       hands="one", status="candidate", tags=("floor", "move"))
def drag_item(ctx, item: str, spot: str, hand: str = "right", tolerance: float = 0.05, unload: float = 0.004):
    """Slide a thing that stands on the floor to one of its `spots` in the tool list: pinch its
    rim, ease it up by a few mm to take some weight off the floor, and drive it there. Which way
    it faces at the end is left open, unless the spot has a yaw_deg."""
    res = None
    for grip in range(3):  # a soft arm lags behind the drag, so let go, look, and take it again if it is not there yet
        res = _drag_once(ctx, item, spot, hand, tolerance, unload)
        res.outputs["grips"] = grip + 1
        if res.ok or res.failure != "drag:item_at_spot_m":
            break
        if any(c.name == "item_upright" and c.passed is False for c in res.checks):
            break
    return res


def _drag_once(ctx, item, spot, hand, tolerance, unload):
    r = ctx.robot
    park_idle(ctx, hand)
    goal = ctx.tools.get(item)["spots"][spot]
    look(ctx, item, *[goal["on"]] * ("on" in goal))
    g, _ = home_of(ctx, goal)
    p0, R0 = ctx.world.pose(item)
    yaw0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
    ignore = item_bodies(ctx, item)
    why = []
    # Pull, don't push: the hand takes the rim on the side the item is going to, so that the item
    # trails behind the hand. Pushed from behind it swings round in the fingers, into the base.
    way_there = np.arctan2(*(g - p0)[1::-1])
    ahead = lambda q: float(np.dot(grasp_tcp(ctx, item, q)[0][:2] - p0[:2], [np.cos(way_there), np.sin(way_there)]))  # noqa: E731
    for point in sorted(ctx.tools.get(item)["grasp_points"], key=ahead, reverse=True):
        if ahead(point) < 0:
            break
        p, R = grasp_tcp(ctx, item, point)
        up = (p + [0, 0, 0.12], R)
        rel = (R0.T @ (p - p0), R0.T @ R)
        # leave room for where it stands now, and for where it swings to once it trails behind the hand
        trail = p0 + ((p - p0) * [1, 1, 0] - np.linalg.norm((p - p0)[:2]) * np.array([np.cos(way_there), np.sin(way_there), 0]))
        with room_for(ctx, item, trail, yaw0, hand, rel), room_for(ctx, item, p0, yaw0, hand, rel):
            for off in (0.35, 0.72):  # rad: face the way it is going, more or less
                plan = r.plan({hand: [up, (p, R)]}, near=p[:2], ignore=ignore, carried=carried_bodies(ctx), heading=way_there, heading_tol=off)
                if plan is not None:
                    break
        if plan is None:
            why.append(f"{point}: no base pose to grasp from")
            continue

        def ends(base):
            """Where the base must stand at the end: the same place seen from the item, for any turn of the item."""
            q, Rq = ctx.world.pose(item)
            yaw = float(np.arctan2(Rq[1, 0], Rq[0, 0]))
            rel = _base_in_item(q, yaw, base)
            turns = [np.radians(goal["yaw_deg"])] if "yaw_deg" in goal else [yaw + a for a in np.radians(np.arange(-180, 180, 15))]
            out = [e for e in (_base_from_item(g, y, rel) for y in turns) if not (r.keep_out and r.keep_out(*e))]
            return sorted(out, key=lambda e: abs((e[2] - base[2] + np.pi) % (2 * np.pi) - np.pi))

        if not ends(plan.base):
            why.append(f"{point}: nowhere to stand at the spot")
            continue
        fail = drive(ctx, plan.base, "to the item")
        if fail:
            return fail
        if sees(ctx):
            moved, turned = look_again(ctx, item)
            p, R = grasp_tcp(ctx, item, point)
            if r.reachable_here({hand: [(p + [0, 0, 0.12], R), (p, R)]}, ignore=ignore) is None:
                return SkillResult(False, [Check("item_at_spot_m", False, f"it stands {1000 * moved:.0f} mm from where it seemed", source="robot")], "drag:item_at_spot_m")
        r.set_gripper(hand, min(r.max_opening, 0.07))
        reach_from_above(ctx, {hand: (p, R)}, rise=0.15)
        r.close_gripper(hand)
        checks = holding_checks(ctx, item, [hand])
        if not checks[0].passed:
            return SkillResult.from_checks(checks, "drag:")
        ctx.memory.setdefault("held", {})[hand] = item
        r.move_hands({hand: (r.tcp_pose(hand)[0] + [0, 0, unload], R)}, 0.6, correct=0)
        arrived = Check("route", False)
        r.pace, r.dragging = 0.4, True
        slipped = False
        for _ in range(2):  # the item turns a little in the fingers on the way: look again and correct
            way = next(_ways(ctx, r.base_pose(), ends(r.base_pose())), None)
            for leg in way or []:
                arrived = drive(ctx, leg, "dragging it to the spot")
                look(ctx, item)
                slipped = not holding_checks(ctx, item, [hand])[0].passed or ctx.world.pose(item)[1][2, 2] < 0.97
                if arrived is not None or slipped:
                    break
            if way is None or slipped or (arrived is None and np.hypot(*(ctx.world.pose(item)[0] - g)[:2]) < tolerance):
                break
        r.pace, r.dragging = 1.0, False
        checks += holding_checks(ctx, item, [hand])
        ctx.memory["held"].pop(hand, None)
        hp, hR = r.tcp_pose(hand)
        r.move_hands({hand: (hp - [0, 0, unload], hR)}, 0.4, correct=0)
        r.set_gripper(hand, 0.07)
        r.move_hands({hand: (hp + [0, 0, 0.18], hR)}, 1.0, steps=3)
        r.wait(0.3)
        let_go(ctx, item, float(p0[2]))
        q, Rq = ctx.world.pose(item)
        e = float(np.hypot(*(q - g)[:2]))
        ctx.tools.set_location(item, q, float(np.degrees(np.arctan2(Rq[1, 0], Rq[0, 0]))))
        ctx.tools.mark_seen(item, q, place=spot)
        checks += [Check("base_arrived", arrived is None, source="robot"),
                   Check("item_at_spot_m", e < tolerance, round(e, 3), tolerance, "sim_state", real_robot="head camera"),
                   Check("item_upright", Rq[2, 2] > 0.99, round(float(Rq[2, 2]), 3), 0.99, "sim_state", real_robot="head camera")]
        return SkillResult.from_checks(checks, "drag:", {"grasp_point": point})
    return SkillResult(False, [Check("base_pose_found", False, why, source="robot")], "no_base_pose")
