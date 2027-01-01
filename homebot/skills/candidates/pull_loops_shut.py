"""Candidate: close a drawstring bag that stands in its can by pulling up its tape loops."""

from contextlib import nullcontext

import numpy as np

from homebot.robot import SIDE
from homebot.core import Check, SkillResult, skill
from homebot.eyes import look
from homebot.skills.manipulation import carried_bodies, drive, grasp_tcp, holding_checks, item_bodies, park_idle, reach_from_above


def moved_by(ctx, can, loop):
    """Look at the loop again; how far is it from where it was thought to be (m)?"""
    p, _ = ctx.world.pose(loop)
    look(ctx, can)
    look(ctx, loop)
    return float(np.linalg.norm(ctx.world.pose(loop)[0] - p))


@skill(start="the hand is empty; the tape loops stick out from the hem of the bag",
       success="each loop was pulled up until it held the hand back; the bag's mouth is less than 9 cm across after letting go",
       recovery="pull the loop that slipped again; if the mouth springs open, hold both loops with two hands, or put a clip on them",
       hands="one", status="candidate", tags=("bag", "trash"))
def pull_loops_shut(ctx, loops: list, can: str, hand: str = "right", height: float = 0.38, max_pull: float = 0.006):
    """Cinch a drawstring bag in its can: take each tape loop in turn and pull it up and in over
    the middle of the can, until it is `height` above the rim or holds the hand back by
    `max_pull` metres (a rise in servo load on the real robot), then let go."""
    with ctx.world.stays(can) if hasattr(ctx.world, "stays") else nullcontext():
        return _pull(ctx, loops, can, hand, height, max_pull)


def _pull(ctx, loops, can, hand, height, max_pull):
    r = ctx.robot
    park_idle(ctx, hand)
    checks, out = [], {}
    for loop in loops:
        look(ctx, can)
        look(ctx, loop)
        p, R = grasp_tcp(ctx, loop, "top")
        c, _, _ = ctx.world.container_opening(can)
        way = [p, c + [0, 0, height]]
        rim = p + [0, 0, 0.10]  # straight up first, so the hem comes over the rim
        ignore = item_bodies(ctx, can)
        plan = r.plan({hand: [(p + [0, 0, 0.12], R), (p, R), (rim, R), (way[1], R)]}, near=c[:2], ignore=ignore, tol=0.01,
                      carried=carried_bodies(ctx))
        if plan is None:
            return SkillResult(False, checks + [Check("base_pose_found", False, loop, source="robot")], "no_base_pose")
        fail = drive(ctx, plan.base, "to the loop")
        if fail:
            return fail
        r.set_gripper(hand, 0.06)
        js = plan.joint_targets[hand]
        if moved_by(ctx, can, loop) > 0.002:  # from near it shows better
            old, (p, R), (c, _, _) = p, grasp_tcp(ctx, loop, "top"), ctx.world.container_opening(can)
            way, rim = [p, c + [0, 0, height]], p + [0, 0, 0.10]
            q = r.reachable_here({hand: [(p + [0, 0, 0.12], R), (p, R), (rim, R), (way[1], R)]}, ignore=ignore, tol=0.01)
            if q is not None:
                js = q[hand]
            else:
                ctx.note("loop is not where it seemed, and out of the planned way", moved=np.round(p - old, 3).tolist())
        if r.arm_to(hand, js[0]):  # planned round the robot's own column and head
            r.move_hands({hand: (p, R)}, 1.0, steps=3, joints={hand: js[1]})
        else:
            reach_from_above(ctx, {hand: (p, R)}, rise=0.12)
        r.close_gripper(hand)
        checks += holding_checks(ctx, loop, [hand])
        if not checks[-1].passed:
            return SkillResult.from_checks(checks, "cinch:")
        drop = lambda: float(r.commanded_tcp()[hand][2] - r.tcp_pose(hand)[0][2])  # noqa: E731
        free, pull, reached = drop(), 0.0, 0.0
        steps = [(p + t * (rim - p), js[1] + t * (js[2] - js[1])) for t in np.linspace(0.2, 1, 5)]
        steps += [(rim + t * (way[1] - rim), js[2] + t * (js[3] - js[2])) for t in np.linspace(0.1, 1, 10)]
        for q, j in steps:  # in the arm shapes the plan checked: folding over here would hit the head
            r.move_hands({hand: (q, R)}, 0.35, correct=0, joints={hand: j})
            pull, reached = drop() - free, float(r.tcp_pose(hand)[0][2] - c[2])
            if pull > max_pull:
                break
        r.wait(0.3)
        checks += holding_checks(ctx, loop, [hand])
        out[loop] = {"height_over_rim_m": round(reached, 3), "held_back_mm": round(1000 * pull, 1)}
        r.set_gripper(hand, 0.05)
        up = np.array(j, float)  # off the loop with the lift alone, the arm holds its shape
        up[0] = min(up[0] + 0.12, r.m.jnt_range[r.ctrl.jids[SIDE[hand]][0], 1])
        r.move_joint_targets({hand: up}, 1.2)
        r.wait(0.3)
    return SkillResult.from_checks(checks, "cinch:", out)
