"""Candidate: move something that stands on the floor by pinching its rim and driving."""

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.robot import rot_about
from homebot.skills.manipulation import carried_bodies, drive, grasp_tcp, holding_checks, item_bodies, park_idle, reach_from_above, room_for


def _base_in_item(p, yaw, base):
    d = rot_about([0, 0, 1], -yaw) @ np.array([base[0] - p[0], base[1] - p[1], 0.0])
    return d[0], d[1], base[2] - yaw


def _base_from_item(p, yaw, rel):
    d = rot_about([0, 0, 1], yaw) @ np.array([rel[0], rel[1], 0.0])
    return float(p[0] + d[0]), float(p[1] + d[1]), float(yaw + rel[2])


@skill(start="the hand is empty; the item stands on a hard floor and has a rim or edge to pinch",
       success="the item stands within `tolerance` of the spot, upright, and the hand is empty",
       recovery="try the other grasp point; if the hand slipped off, grip and drag again from where it stands now",
       hands="one", status="candidate", tags=("floor", "move"))
def drag_item(ctx, item: str, spot: str, hand: str = "right", tolerance: float = 0.05, unload: float = 0.004):
    """Slide a thing that stands on the floor to one of its `spots` in the tool list: pinch its
    rim, ease it up by a few mm to take some weight off the floor, and drive it there. Which way
    it faces at the end is left open, unless the spot has a yaw_deg."""
    r = ctx.robot
    park_idle(ctx, hand)
    goal = ctx.tools.get(item)["spots"][spot]
    g = np.array(goal["pos"], float)
    p0, R0 = ctx.world.pose(item)
    yaw0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
    ignore = item_bodies(ctx, item)
    why = []
    for point in ctx.tools.get(item)["grasp_points"]:
        p, R = grasp_tcp(ctx, item, point)
        up = (p + [0, 0, 0.12], R)
        with room_for(ctx, item, p0, yaw0, hand, (R0.T @ (p - p0), R0.T @ R)):
            plan = r.plan({hand: [up, (p, R)]}, near=p[:2], ignore=ignore, carried=carried_bodies(ctx))
        if plan is None:
            why.append(f"{point}: no base pose to grasp from")
            continue
        rel = _base_in_item(p0, yaw0, plan.base)
        # where the base must stand at the end: the same place seen from the item, for any turn of the item
        turns = [np.radians(goal["yaw_deg"])] if "yaw_deg" in goal else [yaw0 + a for a in np.radians(np.arange(-180, 180, 15))]
        ends = [_base_from_item(g, y, rel) for y in turns]
        ends = [e for e in ends if not (r.keep_out and r.keep_out(*e))]
        ends.sort(key=lambda e: abs((e[2] - plan.base[2] + np.pi) % (2 * np.pi) - np.pi))
        if not ends:
            why.append(f"{point}: nowhere to stand at the spot")
            continue
        fail = drive(ctx, plan.base, "to the item")
        if fail:
            return fail
        r.set_gripper(hand, min(r.max_opening, 0.07))
        reach_from_above(ctx, {hand: (p, R)}, rise=0.15)
        r.close_gripper(hand)
        checks = holding_checks(ctx, item, [hand])
        if not checks[0].passed:
            return SkillResult.from_checks(checks, "drag:")
        ctx.memory.setdefault("held", {})[hand] = item
        r.move_hands({hand: (r.tcp_pose(hand)[0] + [0, 0, unload], R)}, 0.6, correct=0)
        arrived = None
        for e in ends[:6]:
            arrived = drive(ctx, e, "dragging it to the spot")
            if arrived is None:
                break
        checks += holding_checks(ctx, item, [hand])
        ctx.memory["held"].pop(hand, None)
        hp, hR = r.tcp_pose(hand)
        r.move_hands({hand: (hp - [0, 0, unload], hR)}, 0.4, correct=0)
        r.set_gripper(hand, 0.07)
        r.move_hands({hand: (hp + [0, 0, 0.18], hR)}, 1.0, steps=3)
        r.wait(0.3)
        q, Rq = ctx.world.pose(item)
        e = float(np.hypot(*(q - g)[:2]))
        ctx.tools.set_location(item, q, float(np.degrees(np.arctan2(Rq[1, 0], Rq[0, 0]))))
        ctx.tools.mark_seen(item, q, place=spot)
        checks += [Check("base_arrived", arrived is None, source="robot"),
                   Check("item_at_spot_m", e < tolerance, round(e, 3), tolerance, "sim_state", real_robot="head camera"),
                   Check("item_upright", Rq[2, 2] > 0.99, round(float(Rq[2, 2]), 3), 0.99, "sim_state", real_robot="head camera")]
        return SkillResult.from_checks(checks, "drag:", {"grasp_point": point})
    return SkillResult(False, [Check("base_pose_found", False, why, source="robot")], "no_base_pose")
