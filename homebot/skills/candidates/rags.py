"""Candidates: take a fresh rag, dampen it at the tap without wringing, wipe a flat top with it, drop it in the robot's own tub, and
empty that tub into the hamper. The rags and what is assumed about them: sim/household/cloth.py.

One rag per wipe, none is rinsed or wrung: a rag gets a measured dose of water by how fast it is drawn through a thin stream."""

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.robot import rot_about, tcp_frame
from homebot.skills.manipulation import carried_bodies, drive, holding_checks, item_bodies, item_grasp_rel, park_idle, pick_tool

from .pouring import _arc, _back_off, _behind, _go, _no_spot, _short_of

OTHER = {"left": "right", "right": "left"}
WET = {"slightly damp": 0.5, "damp": 1.0}  # g of water per g of cloth. ASSUMED amounts; wipes sold or tested wet hold 1.5 to 3.5
TRICKLE_DEG = 12.0  # lever: about 20 ml/s at this tap. A real tap needs measuring once: seconds to fill a cup at this angle


def _pointing(yaw, pitch, roll):
    """A hand heading along yaw and down by pitch, rolled by roll (0: the fingers open level)."""
    a = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    h = np.cross(a, [0, 0, 1.0])
    return tcp_frame(a, rot_about(a, roll) @ h / np.linalg.norm(h))


def _at_counter(ctx, hand, options, near_x, label, ignore=(), gap=0.036, reach=0.6, smooth=True):
    """Stand square to the counter, as close as the base may get, with the shoulder about straight in front of the work, where
    the hand gets to every pose of one of `options` (lists of poses), and go there with the arm over its first pose. near_x: where along the counter the work is; spots nearest the robot come first.
    Returns (failed result or None, index of the option, joint targets)."""
    from homebot.simple_env import CHASSIS

    r = ctx.robot
    t = ctx.tools.get(next(i for i, it in ctx.tools.items.items() if i.startswith("counter_") and "top" in it))["top"]
    c, a = np.array(t["center"][:2], float), t["yaw"]
    ux, uy = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])  # along the counter, and towards the wall
    at = c - uy * (t["half_size"][1] + gap + CHASSIS[0][1])
    here = np.array(r.base_pose()[:2])
    side = float(r.shoulder(hand)[1])  # the shoulder is this far to the left of the base's middle line
    spots = []
    for dx in np.arange(-reach, reach + 0.01, 0.05):
        p = at + ux * (near_x - c @ ux + dx)
        # an arm that reaches far to the side is nearly straight and aims badly: rather drive a little
        spots.append((float(0.3 * np.hypot(*(p - here)) + abs(near_x - c @ ux - (p - c) @ ux + side)), (float(p[0]), float(p[1]), float(a + np.pi / 2))))
    why = {}
    for _, b in sorted(spots):
        if r.keep_out is not None and r.keep_out(*b):
            continue
        for i, poses in enumerate(options):
            q = r.reachable_from(b, {hand: poses}, ignore=ignore, tol=0.008, smooth=smooth)
            if q is None:
                k = str(r.last_unreachable)[:70]
            elif not r.way_in_clear(_short_of(ctx, b)[0], b, {hand: q[hand][0]}, carried=list(ignore)):
                k = f"way in: {r.last_way_in[:2]}"
            else:
                return _go(ctx, b, {hand: (q[hand][0], poses[0])}, label), i, q[hand]
            why[k] = why.get(k, 0) + 1
    return _no_spot(dict(sorted(why.items(), key=lambda kv: -kv[1])[:6])), None, None


def _turn_lever(ctx, lever, deg, hand, over=0.24, back=0.12):
    """Tip the tap's lever to deg. It stands at the back of the counter beside the spout, so the hand comes over the top and from the lever's side."""
    r = ctx.robot
    p = ctx.world.pose(lever)[0]
    opts = []
    for off in (15, 30, 45, -15, -30, -45):
        way = _arc(ctx, lever, np.radians(90 + off), deg - ctx.world.joint_deg(lever), n=3)
        opts.append([_behind(way[0], back, over), _behind(way[0], back), *way, _behind(way[-1], back), _behind(way[-1], back, over)])
    fail, i, _ = _at_counter(ctx, hand, opts, p[0], "to the lever", ignore=item_bodies(ctx, lever) + carried_bodies(ctx), smooth=False)
    if fail:
        return fail
    P = opts[i]
    r.set_gripper(hand, 0.075, 0.3)
    r.move_hands({hand: P[1]}, 0.9, steps=3)
    way = P[2:-2]
    r.move_hands({hand: way[0]}, 0.8, steps=3)
    for k in range(3):
        r.close_gripper(hand)
        for w in way[1:]:
            r.move_hands({hand: w}, 0.4, correct=1)
        r.set_gripper(hand, 0.075, 0.4)  # wide, or a finger drags it along on the way out
        if abs(ctx.world.joint_deg(lever) - max(deg, 0)) < 2.5:
            break
        way = _arc(ctx, lever, float(np.arctan2(way[0][1][1, 2], way[0][1][0, 2])), deg - ctx.world.joint_deg(lever), n=3)
    r.move_hands({hand: P[-2]}, 0.8, steps=3)
    r.move_hands({hand: P[-1]}, 0.9, steps=3)
    _back_off(ctx, 0.25)
    return None


def _rag_in(ctx, hand):
    it = ctx.memory.get("held", {}).get(hand)
    return it if it and "rag" in ctx.tools.get(it).get("name", "") else None


def tuck_rag(ctx, hand, z=1.30):
    """Up, clear of everything that stands on the counter, and in close, for driving along it."""
    r = ctx.robot
    r.raise_arm(hand, max(0.0, z - r.tcp_pose(hand)[0][2]))
    r.swing_to(hand, r.home_joints(hand), carried=carried_bodies(ctx))


@skill(start="the hand is empty; the box has a fresh rag", success="the hand holds one rag by its fold", recovery="take the next one",
       hands="one", status="candidate", tags=("cloth", "pick"))
def fetch_rag(ctx, hand: str = "right", box: str = "rag_box"):
    """Take the next fresh rag out of its box: fingers down on both sides of the fold, pinch, lift it straight out."""
    used = ctx.memory.setdefault("rags_used", [])
    last = None
    for rag in ctx.tools.get(box)["rags"]:
        if rag in used:
            continue
        used.append(rag)
        last = pick_tool(ctx, rag, hand=hand, point="top", lift=0.17)
        if last.ok:
            last.outputs["rag"] = rag
            tuck_rag(ctx, hand)
            return last
        ctx.memory["held"].pop(hand, None)
    return last or SkillResult(False, [Check("fresh_rag_left", False, source="robot")], "start:no_rag_left")


@skill(start="one hand holds a dry rag, the other is empty", success="the rag holds the water asked for, within 40%, and nothing dripped outside the sink",
       recovery="too dry: once more through the stream. Too wet: put it with the used ones and take another", status="candidate", tags=("cloth", "water", "tap"))
def dampen_rag(ctx, hand: str = "right", wetness: str = "damp", tap: str = "tap"):
    """Open the tap to a trickle with the free hand, go and draw the rag through the stream, at the speed that gives the dose. The hand is level
    and points at the stream, so that the water falls on the rag just past the fingertips and the palm stays 9 cm (4 in) away."""
    from household.cloth import DRY_G, WIDTH

    r = ctx.robot
    rag, other = _rag_in(ctx, hand), OTHER[hand]
    if rag is None or other in ctx.memory.get("held", {}):
        return SkillResult(False, [Check("start_rag_in_one_hand", False, source="robot")], "start:hands")
    t = ctx.tools.get(tap)
    lever, out = t["lever"], np.array(t["outlet"], float)
    dose, side = WET[wetness] * DRY_G, WIDTH / 2 + 0.045
    fail = _turn_lever(ctx, lever, TRICKLE_DEG, other)
    if fail:
        return fail
    opened = ctx.world.joint_deg(lever)
    flow = t["flow_ml_s"] * np.clip((opened - 2.9) / 42.1, 0.02, 1)
    speed = flow * WIDTH / dose
    park_idle(ctx, hand)

    opts = []
    for yaw in np.pi / 2 + np.radians((0, 25, -25)):
        for roll in (np.pi / 2, -np.pi / 2):
            for pitch in np.radians((0, 30)):
                for sgn in (1, -1):
                    R = _pointing(yaw, pitch, roll)
                    u = np.array([-np.sin(yaw), np.cos(yaw), 0.0]) * sgn
                    at = out - [0, 0, 0.085] - 0.013 * R[:, 2]
                    a, b = (at - side * u, R), (at + side * u, R)
                    opts.append([_behind(a, 0.10, 0.03), a, b, _behind(b, 0.10, 0.03)])
    fail, i, _ = _at_counter(ctx, hand, opts, out[0], "to the tap", ignore=item_bodies(ctx, rag))
    if not fail:
        near_a, a, b, near_b = opts[i]
        r.move_hands({hand: near_a}, 0.5, steps=2)
        r.move_hands({hand: a}, 0.6, steps=2)
        secs, dt = 2 * side / speed, 0.05
        for k in range(int(secs / dt)):
            f = (k + 1) * dt / secs
            r.stream_hand(hand, (a[0] + f * (b[0] - a[0]), a[1]), dt)
        r.move_hands({hand: near_b}, 0.6, steps=2, correct=0)
        r.wait(1.5)  # what runs off falls into the sink
        r.raise_arm(hand, 0.12)
        _back_off(ctx, 0.25)
        tuck_rag(ctx, hand)
    left = _shut(ctx, lever, other)
    if fail:
        return fail
    checks = holding_checks(ctx, rag, [hand]) + [Check("tap_shut_deg", left < 3, round(left, 1), 3, "sim_state", real_robot="camera: no stream under the outlet")]
    w = ctx.memory["env"].props.get("rags") if "env" in ctx.memory else None
    got = w.ml(rag) if w else None
    if w:
        checks.append(Check("water_ml", 0.6 * dose < got < 1.4 * dose, round(got, 1), round(dose, 1), "sim_state", real_robot="the wrist or lift motor's load, or weigh a few rags by hand once"))
    return SkillResult.from_checks(checks, "dampen:", {"ml": None if got is None else round(got, 1), "asked_ml": dose, "opened_deg": round(opened, 1), "speed_cm_s": round(100 * speed, 1)})


def _shut(ctx, lever, hand):
    """Shut the tap, trying twice. Returns where the lever ended (degrees)."""
    for _ in range(2):
        if ctx.world.joint_deg(lever) < 2.5:
            break
        if _turn_lever(ctx, lever, -3.0, hand):
            break
    return ctx.world.joint_deg(lever)
