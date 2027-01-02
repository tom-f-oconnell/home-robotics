"""Candidates: take a fresh rag, dampen it at the tap without wringing, wipe a flat top with it, put it in the tub on
the robot's tray, and bring the used ones to the hamper. The rags and what is assumed about them: sim/household/cloth.py.

One rag per wipe, none is rinsed or wrung: a rag gets a measured dose of water by how fast it is drawn through a thin stream."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from homebot import looking
from homebot.core import Check, SkillResult, skill
from homebot.robot import SelfContactRefused, rot_about, tcp_frame
from homebot.skills.manipulation import carried_bodies, drive, holding_checks, item_bodies, item_grasp_rel, park_idle, pick_tool

from .pouring import _arc, _back_off, _behind, _feel, _find, _go, _no_spot, _short_of, see_from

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
    if abs((np.array(r.base_pose()[:2]) - at) @ uy) < 0.15:  # a base that can't go sideways needs room to turn
        _back_off(ctx, 0.35)
    goal = at + ux * (near_x - c @ ux + side) - uy * 0.45
    for _ in range(4):  # far along the counter: in hops, as the route search only looks about 1.5 m
        v = goal - r.base_pose()[:2]
        if np.linalg.norm(v) < 1.0:
            break
        x, y = r.base_pose()[:2] + v * min(1.0, 0.9 / np.linalg.norm(v))
        if drive(ctx, (float(x), float(y), float(a + np.pi / 2)), "along the counter"):
            break
    here = np.array(r.base_pose()[:2])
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
    _look(ctx)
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
        _feel(ctx, lever, hand)
        r.set_gripper(hand, 0.075, 0.4)  # wide, or a finger drags it along on the way out
        if abs(ctx.world.joint_deg(lever) - max(deg, 0)) < 2.5:
            break
        way = _arc(ctx, lever, float(np.arctan2(way[0][1][1, 2], way[0][1][0, 2])), deg - ctx.world.joint_deg(lever), n=3)
    r.move_hands({hand: P[-2]}, 0.8, steps=3)
    r.move_hands({hand: P[-1]}, 0.9, steps=3)
    _back_off(ctx, 0.25)
    return None


def _look(ctx, name=None):
    """If the robot goes by its cameras: go where the thing can be seen and look for it. Without a name: where do I stand?"""
    if not looking.seeing(ctx):
        return
    w = ctx.world
    if name is not None and w._nth(name) is not None:
        _find(ctx, name)
        return
    if name is not None:
        see_from(ctx, name)
        looking.head(ctx, name)
    elif w.b.unsure[:2].max() > 0.004:
        w.b.since = max(w.b.since, 1.0)
        w.calibrate()
        w.face_ahead()
        w.arrived()
    w.face_ahead()


def _rag_in(ctx, hand):
    it = ctx.memory.get("held", {}).get(hand)
    return it if it and "rag" in ctx.tools.get(it).get("name", "") else None


FOLDED_BACK = ((-0.2, 1.0, -1.5), (-0.6, 1.2, -1.0), (-0.8, 1.0, -1.5))  # rad: shoulder, elbow, wrist; the hand is then within 14 cm of the base's middle


def tuck_rag(ctx, hand, z=1.30, aside=False):
    """Up, clear of everything that stands on the counter, and in close, for driving along it. aside: folded up over the robot's own
    base, where it doesn't meet the wall behind a shallow top."""
    r = ctx.robot
    r.raise_arm(hand, max(0.0, z - r.tcp_pose(hand)[0][2]))
    held = carried_bodies(ctx)

    def to(q):
        return r.swing_to(hand, q, carried=held)

    if aside:
        for fold in FOLDED_BACK:
            q = np.array(r.home_joints(hand))
            q[0] = r.arm_joints(hand)[0]
            q[1:4] = fold if hand == "right" else np.negative(fold)
            if np.abs(r.arm_joints(hand) - q)[1:4].max() < 0.1 or to(q):
                return
        ctx.note("rag not folded back", by=getattr(r, "arm_block", None), joints=r.arm_joints(hand).round(2).tolist())
    to(r.home_joints(hand))
    r.raise_arm(hand, max(0.0, z - r.tcp_pose(hand)[0][2]))  # the stretched arm may not have had room to go up


@skill(start="the hand is empty; the box has a fresh rag", success="the hand holds one rag by its fold", recovery="take the next one",
       hands="one", status="candidate", tags=("cloth", "pick"))
def fetch_cloth(ctx, hand: str = "right", box: str = "rag_box"):
    """Take the next fresh rag out of its box: fingers down on both sides of the fold, pinch, lift it straight out."""
    used = ctx.memory.setdefault("rags_used", [])
    last = None
    for rag in ctx.tools.get(box)["rags"]:
        if rag in used:
            continue
        used.append(rag)
        _look(ctx, rag)
        last = pick_tool(ctx, rag, hand=hand, point="top", lift=0.17)
        if last.ok:
            last.outputs["rag"] = rag
            ctx.memory.setdefault("rags_out", []).append(rag)
            tuck_rag(ctx, hand)
            return last
        ctx.memory["held"].pop(hand, None)
    return last or SkillResult(False, [Check("fresh_rag_left", False, source="robot")], "start:no_rag_left")


@skill(start="one hand holds a dry rag, the other is empty", success="the rag holds the water asked for, within 40%, and nothing dripped outside the sink",
       recovery="too dry: once more through the stream. Too wet: put it with the used ones and take another", status="candidate", tags=("cloth", "water", "tap"))
def dampen_cloth(ctx, hand: str = "right", wetness: str = "damp", tap: str = "tap"):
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
    _look(ctx)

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


@skill(start="the right hand holds a damp rag, the left is empty", success="a squirt of soap is on the rag, none beside it",
       recovery="press once more; without soap, plain damp microfiber still takes off most of the dirt", hands="both", status="candidate", tags=("cloth", "soap"))
def soap_cloth(ctx, hand: str = "right", bottle: str = "soap_bottle", presses: int = 1):
    """Hold the rag under the soap bottle's spout with one hand and press the pump with the shut fingertips of the other. The spout points over
    the sink, so that what misses the rag falls in there."""
    r, rag, other, t0 = ctx.robot, _rag_in(ctx, hand), OTHER[hand], ctx.robot.d.time
    if rag is None or other in ctx.memory.get("held", {}):
        return SkillResult(False, [Check("start_rag_in_one_hand", False, source="robot")], "start:hands")
    _look(ctx, bottle)
    it = ctx.tools.get(bottle)
    p, R = ctx.world.pose(bottle)
    tip, top, stroke = p + R @ np.array(it["spout"], float), p + [0, 0, it["pump_h"] + 0.015], it["pump_travel"]  # the TCP is 15 mm behind the tips
    yaw0 = np.pi / 2
    under, press = [], []
    for low in (0.050, 0.070):
        for pitch in np.radians((0, 30)):
            for yaw in yaw0 + np.radians((0, 20, -20, 40)):
                for roll in (np.pi / 2, -np.pi / 2):
                    Q = _pointing(yaw, pitch, roll)
                    at = (tip - [0, 0, low] - 0.013 * Q[:, 2], Q)
                    under.append([_behind(at, 0.12, 0.13), _behind(at, 0.12), at])  # in over the counter's edge high, then down and under
    for a in (0, 90, 45, -45, 180, -90):
        F = tcp_frame(np.array([0, 0, -1.0]), [np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0])
        at = top + F[:, 0] * 0.006
        press.append([(at + [0, 0, 0.04], F), (at - [0, 0, stroke], F)])
    r.retract(keep=(hand,))
    _back_off(ctx, 0.35)
    r.set_gripper(other, 0.0, 0.3)
    ignore = (*item_bodies(ctx, rag), *item_bodies(ctx, bottle))
    why, fail, there, tries = {}, None, False, 0
    for dx in (0.0, 0.06, -0.06, 0.12, -0.12, 0.18, -0.18, 0.24, -0.24):
        b = (float(tip[0] + dx), STAND_Y - 0.01, yaw0)  # STAND_Y counts from the front edge, which is y = 0 of this counter
        if r.keep_out is not None and r.keep_out(*b):
            continue
        ups = [u for u in under if r.reachable_from(b, {hand: u}, ignore=ignore, tol=0.008) is not None][:4]
        ons = [o for o in press if r.reachable_from(b, {other: o}, ignore=ignore, tol=0.006) is not None][:4] if ups else []
        why[f"{dx:+.2f}"] = (len(ups), len(ons), str(r.last_unreachable)[:60])
        for u, o in [(u, o) for u in ups for o in ons]:
            q = r.reachable_from(b, {hand: [*u, u[-1]], other: [o[0]] * 3 + [o[1]]}, ignore=ignore, tol=0.008)
            if q is None:
                why[f"{dx:+.2f} both"] = str(r.last_unreachable)[:70]
                continue
            try:
                fail = _go(ctx, b, {hand: (q[hand][0], u[0]), other: (q[other][0], o[0])}, "to the soap")
            except SelfContactRefused as e:  # the last bit would bring the two arms together
                fail = SkillResult(False, [Check("arms_apart", False, str(e), source="robot")], "arms_meet")
                _back_off(ctx, 0.35)
                r.retract(keep=(hand,))
            there = fail is None
            if there:
                break
            tries += 1
            why[f"{dx:+.2f} way in {tries}"] = f"{fail.failure} {getattr(r, 'arm_block', None)}"[:90]
            if tries % 2 == 0:  # the same spot with another arm shape once, then the next spot
                break
        if there or tries >= 8:
            break
    if not there:
        ctx.note("not under the soap", why=why)
        return fail or _no_spot(why)
    r.move_hands({hand: u[1]}, 0.7, steps=3)
    r.move_hands({hand: u[2]}, 0.7, steps=3)
    for _ in range(presses):
        r.move_hands({other: o[1]}, 0.7, steps=2, correct=1)
        r.move_hands({other: o[0]}, 0.5, correct=0)
    r.wait(0.5)
    r.move_hands({hand: u[1]}, 0.6, steps=2, correct=0)
    r.move_hands({hand: u[0]}, 0.6, steps=2, correct=0)
    _back_off(ctx, 0.35)
    r.retract(keep=(hand,))
    tuck_rag(ctx, hand)
    w = ctx.memory["env"].props.get("rags") if "env" in ctx.memory else None
    got = w.soap[rag] if w else None
    checks = holding_checks(ctx, rag, [hand])
    if w:
        checks.append(Check("soap_on_rag_ml", got >= 0.9 * presses, got, presses, "sim_state", real_robot="camera: a white or coloured blob on the rag"))
    return SkillResult.from_checks(checks, "soap:", {"ml": got, "seconds": round(float(r.d.time - t0), 1)})


def _shut(ctx, lever, hand):
    """Shut the tap, trying twice. Returns where the lever ended (degrees)."""
    for _ in range(2):
        if ctx.world.joint_deg(lever) < 2.5:
            break
        if _turn_lever(ctx, lever, -3.0, hand):
            break
    return ctx.world.joint_deg(lever)


# ------------------------------------------------------------------ used rags
FINGER_OUT = 0.029  # m from a finger's inside face to the outside of its thick part, 4 cm above the tip, which goes into the tub with it


def _in_tub_poses(ctx, tub, k, rag=None):
    """Hand poses, straight down, as [(position, rotation, opening)], best first. Without rag: where to let go of the k-th one. With it: ways to
    pinch its gripped part as it lies there, across whichever of its sides are level, with room for the open fingers between the tub's walls."""
    from household.cloth import GRIP_H, GRIP_T, GRIP_W, USED_HALF

    p, R = ctx.world.pose(tub)
    down, out = np.array([0, 0, -1.0]), []
    if rag is None:
        ways = [(p + R @ [(0.0, 0.020)[k % 2], 0.0, 0.110], R[:, 0], 0.0)]
    else:
        q, Q = ctx.world.pose(rag)
        ways = []
        for j, wide in sorted(enumerate((GRIP_W, GRIP_T, GRIP_H)), key=lambda a: a[1]):
            w = Q[:, j] * [1, 1, 0]
            if np.linalg.norm(w) < 0.6:
                continue
            w /= np.linalg.norm(w)
            wide = float(np.abs(w @ Q) @ [GRIP_W, GRIP_T, GRIP_H])
            for spare in (0.030, 0.022, 0.016, 0.008):  # as wide open as the tub's walls allow, and shifted away from a wall the rag lies against
                opening = min(wide + spare, 0.066)
                side = np.abs(R.T @ w)[:2] * (opening / 2 + FINGER_OUT) + np.abs(R.T @ np.cross([0, 0, 1.0], w))[:2] * 0.010  # half the room the open fingertips take
                most = np.array(USED_HALF) - 0.0045 - side
                off = (R.T @ (q - p))[:2]
                shift = R[:, :2] @ (np.clip(off, -most, most) - off)
                if np.all(most > 0) and abs(shift @ w) <= max(spare / 2 - 0.003, 0.001) and np.linalg.norm(shift) < 0.018:
                    at = q + shift
                    ways.append(([at[0], at[1], max(q[2], p[2] + 0.0195)], w, opening))  # the fingers reach 15 mm past the point between them
                    break
    for at, w, opening in ways:
        for off in (0, 20, -20, 40, -40) if rag else (0,):  # the fingers turn a soft thing straight between them
            for turn in (1, -1):
                F = tcp_frame(down, turn * (rot_about([0, 0, 1.0], np.radians(off)) @ w))
                out.append((np.asarray(at) + 0.006 * F[:, 0], F, opening))
    return out


def _feel_about(ctx, tub):
    """Hand poses to grope for a rag in the tub without having seen how it lies: in the middle first, then to both sides, high and low."""
    from household.cloth import USED_HALF

    p, R = ctx.world.pose(tub)
    out = []
    for z in (0.052, 0.030, 0.021):  # 15 mm less is where the fingertips are: the last is just off the bottom, for a rag lying flat
        for x in (0.0, 0.025, -0.025):
            for w, opening in ((R[:, 0], 0.066), (R[:, 0], 0.045), (R[:, 1], 0.045)):
                for turn in (1, -1):
                    F = tcp_frame(np.array([0, 0, -1.0]), turn * w)
                    if abs(x) + (opening / 2 + FINGER_OUT) * abs(w @ R[:, 0]) < USED_HALF[0] - 0.002:
                        out.append((p + R @ [x, 0.0, z] + 0.006 * F[:, 0], F, opening))
    return out


def _into_tub(ctx, hand, poses, carried=(), ignore=(), tight_last=True):
    """Swing the arm over the tub for the first of poses that it can make. Returns (joint waypoints down in two legs, opening), or None."""
    r = ctx.robot  # the tub rides along, so an arm shape that got into it once does so everywhere: those are tried first
    for p, F, opening, gap in [(*o, g) for g in (0.012, 0.001) for o in poses] if tight_last else [(*o, g) for o in poses for g in (0.012, 0.001)]:  # the tub counts as part of the robot: close by its walls if there is no better way
        way = dict(ignore=[*carried, *ignore], step=0.03, self_gap=gap, joint_step=0.5)
        line = [(p + [0, 0, 0.22], F), (p + [0, 0, 0.03], F), (p, F)]
        got = next((g for q in ctx.memory.setdefault("tub_shapes", []) for g in [r.arm_line(hand, line, seed=q, **way)] if g), None) or r.arm_line(hand, line, tries=12, **way)
        if got and (r.swing_to(hand, got[0][-1], carried=carried) or r.swing_to_pose(hand, None, 1.5, carried=carried, joints=got[0][-1])):
            ctx.memory["tub_shapes"].append(got[0][-1])
            return got, opening
    return None


@skill(start="a hand holds a used rag", success="the rag lies in the robot's own tub and the hand is empty", recovery="empty the tub first",
       hands="one", status="candidate", tags=("cloth", "put"))
def drop_used_cloth(ctx, hand: str = "right", tub: str = "used_rags"):
    """Put a used rag in the open tub on the robot's tray: straight down until most of it is inside, and let go."""
    r, rag = ctx.robot, _rag_in(ctx, hand)
    used = ctx.memory.setdefault("used_rags", [])
    room = len(used) < ctx.tools.get(tub)["holds"]
    if rag is None or not room:
        return SkillResult(False, [Check("start_rag_in_hand", rag is not None, source="robot"), Check("room_in_tub", room, source="robot")], "start:no_rag" if room else "start:tub_full")
    _back_off(ctx, 0.25)
    there = [b for u in used for b in item_bodies(ctx, u)] + list(item_bodies(ctx, tub))
    got = _into_tub(ctx, hand, _in_tub_poses(ctx, tub, len(used)), item_bodies(ctx, rag), there)
    if got is None:
        return SkillResult(False, [Check("arm_way_clear", False, str(r.last_unreachable)[:120], source="robot")], "drop_used:no_way")
    legs = got[0]
    r.glide(hand, legs[1] + legs[2], 2.0)
    r.wait(0.5)
    r.set_gripper(hand, r.gripper_opening(hand) + 0.02, 0.6)
    r.wait(0.3)
    ctx.memory["held"].pop(hand, None)
    used.append(rag)
    r.aboard = (*r.aboard, *item_bodies(ctx, rag))
    r.glide(hand, legs[2][::-1] + legs[1][::-1], 1.2)
    tuck_rag(ctx, hand)
    return SkillResult.from_checks([Check("in_tub", _in_tub(ctx, rag, tub), rag, None, "sim_state", real_robot="head camera looks into the tub")], "drop_used:")


def _in_tub(ctx, rag, tub):
    from household.cloth import USED_HALF, USED_H

    w = looking.judge(ctx)
    p, R = w.pose(tub)
    v = R.T @ (w.pose(rag)[0] - p)
    return bool(np.all(np.abs(v[:2]) < USED_HALF) and 0 < v[2] < USED_H + 0.03)


def _by_the_hamper(ctx, hamper):
    """Arms folded, stand in the open about a metre from the hamper, facing it. Stays where it is if there is no way."""
    r = ctx.robot
    h = ctx.world.pose(hamper)[0][:2]
    x, y, w = r.base_pose()
    tops = [t["top"] for i, t in ctx.tools.items.items() if i.startswith("counter_") and "top" in t]
    room = lambda p: min((float(np.linalg.norm(np.maximum(np.abs(p - t["center"][:2]) - t["half_size"][:2], 0))) for t in tops), default=9.0)  # noqa: E731
    spots = [h + d * np.array([np.cos(a), np.sin(a)]) for d in (1.0, 1.2, 0.85) for a in np.radians(range(0, 360, 20))]
    spots = [p for p in spots if room(p) > 0.75]
    _back_off(ctx, 0.25)
    for p in sorted(spots, key=lambda p: np.hypot(*(p - [x, y]))):
        b = (float(p[0]), float(p[1]), float(np.arctan2(*(h - p)[::-1])))
        if r.keep_out is not None and r.keep_out(*b):
            continue
        for _ in range(4):  # in hops: the route search looks about 1.5 m far
            at = np.array(r.base_pose()[:2])
            if np.linalg.norm(p - at) < 1.0 or drive(ctx, (*(at + 0.9 * (p - at) / np.linalg.norm(p - at)).tolist(), b[2]), "towards the hamper"):
                break
        if drive(ctx, b, "by the hamper") is None:
            return True
    return False


@skill(start="the right hand is empty; used rags lie in the tub", success="every used rag lies in the hamper", recovery="take the rest by hand",
       hands="one", status="candidate", tags=("cloth", "laundry"))
def empty_used_cloths(ctx, hamper: str = "laundry_hamper", hand: str = "right", tub: str = "used_rags"):
    """Take the used rags out of the tub, the last one in first, and drop them into the hamper. A hand that comes up with two at once brings both."""
    from homebot.skills.tidy import put_in

    r, used, out, blind, n = ctx.robot, ctx.memory.setdefault("used_rags", []), {}, looking.seeing(ctx), 0
    judge = looking.judge(ctx)
    if used:
        _by_the_hamper(ctx, hamper)  # room to swing the arm over the tub, which there isn't beside a counter
    for rag in [*used[::-1], *used[::-1]]:  # twice: reaching for one rag may bring up another instead
        if rag not in used:
            continue
        for k in range(8):
            there = [b for u in used for b in item_bodies(ctx, u)] + list(item_bodies(ctx, tub))
            if not _in_tub(ctx, rag, tub):
                out[rag] = "not in the tub"
                break
            tuck_rag(ctx, hand)
            if blind:  # a different place each time; both ways round of it
                spots = _feel_about(ctx, tub)
                at = 2 * (n % (len(spots) // 2))
                n += 1
                poses = spots[at:at + 2]
            else:
                q, grope = ctx.world.pose(rag)[0], _feel_about(ctx, tub)
                grope.sort(key=lambda o: round(float(np.linalg.norm(o[0] - [0, 0, 0.010] - q)), 2))  # where it lies first
                poses = _in_tub_poses(ctx, tub, 0, rag) + grope
                if k > 1:  # somewhere else each time, near where it lies
                    near = poses[:-len(grope) // 2]
                    poses = [near[i] for i in np.random.default_rng(k).permutation(len(near))] + poses[len(near):]
            got = _into_tub(ctx, hand, poses, (), there, tight_last=k < 2)
            if got is None:
                q, Q = ctx.world.pose(rag)
                T, B = ctx.world.pose(tub)
                out[rag] = f"no way: {str(r.last_unreachable)[:100]}, lies at {(1000 * B.T @ (q - T)).round().tolist()} mm, axes {(B.T @ Q).round(1).tolist()}"
                continue  # the search for an arm shape starts at random: the next try often finds one
            legs, opening = got
            r.set_gripper(hand, opening, 0.3)
            r.glide(hand, legs[1] + legs[2], 2.0)
            r.close_gripper(hand)
            r.glide(hand, legs[2][::-1] + legs[1][::-1], 1.5)
            took = [u for u in used if not _in_tub(ctx, u, tub)]  # real robot: a look into the tub, whose colour no rag has
            first = rag if rag in took or not took else took[0]
            took = [first] + [u for u in took if u != first]
            ctx.memory.setdefault("held", {})[hand] = first
            entry = ctx.tools.get(first)
            entry["attached_bodies"] = [b for u in took[1:] for b in item_bodies(ctx, u)]
            if not _in_tub(ctx, first, tub) and all(c.passed for c in holding_checks(ctx, first, [hand])):
                r.aboard = tuple(b for b in r.aboard if not any(b in item_bodies(ctx, u) for u in took))
                if blind:
                    p, F = r.tcp_pose(hand)
                    for u in took:
                        ctx.world.place(u, p, np.column_stack([F[:, 0], -F[:, 1], -F[:, 2]]))  # it hangs from the fingers
                tuck_rag(ctx, hand)
                res = put_in(ctx, first, hamper)
                if not res.ok and first in ctx.memory["held"].values():  # the way there was shut from here: from further off
                    _back_off(ctx, 0.35)
                    tuck_rag(ctx, hand)
                    res = put_in(ctx, first, hamper)
                if first in ctx.memory["held"].values():  # back into the tub, or the hand stays full for the rest of the chore
                    entry.pop("attached_bodies")
                    used[:] = [u for u in used if u not in took]
                    if len(used) < ctx.tools.get(tub)["holds"]:
                        drop_used_cloth(ctx, hand, tub)
                    out[rag] = res.failure
                    break
                for u in took:
                    out[u] = "in" if judge.inside(u, hamper) else res.failure or "missed the hamper"
                    used.remove(u)
                entry.pop("attached_bodies")
                break
            entry.pop("attached_bodies")
            ctx.memory["held"].pop(hand, None)
            r.set_gripper(hand, 0.06, 0.4)
            out[rag] = "not gripped"
    return SkillResult.from_checks([Check("used_rags_in_hamper", all(v == "in" for v in out.values()), out, "all", "sim_state", real_robot="head camera looks into the hamper")], "empty_used:", {"rags": out})


# ------------------------------------------------------------------ wiping
PRESS_M = 0.0045  # m the roll of cloth is squeezed (it is 14 mm thick): about 3 N (0.7 lbf) on 3 cm2, 10 kPa; wiping tests use 0.7 to 14 kPa
ROLL_M = (0.022, 0.007)  # the cloth bunched under the fingertips: how far its middle is beyond the TCP, and its radius
LANE = 0.024  # m between strokes; a fingertip presses 26 mm
SPEED = 0.22  # m/s
BESIDE = 0.042  # m from the middle of a stroke to what stands there: half the rag's width. Nearer, its loose ends jammed and pulled it out of the fingers
HANG = 0.12  # m, the fingertips this high keep the hanging rag clear of the top; with the hand straight down the arm gets 1 cm higher at most
STAND_Y = -0.105  # m: middle of the base to the front edge, standing flat against the counter
LEAN = (0.30, 0.55, 45.0)


def _wipe_pose(S, x, y, z, turn, flip, up=0.0, most=LEAN[2]):
    """TCP pose that lays the rag on the point (x, y) of a top at height z and presses PRESS_M into it. The fingers open away from the robot, so
    that the two loose ends trail back under the finger nearest to it, as under a flat hand. Near the robot the hand points down; further
    out than LEAN[0] from the shoulder (S) it leans over, up to `most` degrees at LEAN[1]: that is what gains the reach. turn: degrees
    from straight towards the wall, to the right, in which it opens and leans."""
    near, far, _ = LEAN
    a = np.radians(most) * np.clip((np.hypot(x - S[0], y - S[1]) - near) / (far - near), 0, 1)
    c, s = np.cos(a), np.sin(a)
    w = np.array([np.sin(np.radians(turn)), np.cos(np.radians(turn))])
    R = tcp_frame(np.array([*(s * w), -c]), [*(-c * w), -s])
    if flip:
        R = np.column_stack([-R[:, 0], -R[:, 1], R[:, 2]])
    return np.array([x, y, z + ROLL_M[1] - PRESS_M + up]) - ROLL_M[0] * R[:, 2] + 0.006 * R[:, 0], R


def lane_poses(S, x, y0, y1, z, turn, flip, edge=True, most=LEAN[2]):
    """One stroke from y0 out to y1. At the front edge it starts in front of it, so that the loose ends trail from the first centimetre.
    Returns (poses, how many of them are the way down)."""
    P = lambda y, up=0.0: _wipe_pose(S, x, y, z, turn, flip, up, most)  # noqa: E731
    down = [P(y0 - 0.02, HANG), P(y0 - 0.02, 0.02), P(y0 - 0.002, 0.005)] if edge else [P(y0 - 0.06, HANG), P(y0 - 0.06, 0.05)]
    n = max(1, int(np.ceil((y1 - y0 - 0.02) / 0.05)))
    return down + [P(y) for y in np.linspace(y0 + 0.008 if edge else y0, y1, n + 1)], len(down)


def _free_spans(blocks, x, lo, hi, side):
    """The parts of the line at x from lo to hi that stay `side` away from every outline in blocks (x0, x1, y0, y1)."""
    spans = [(lo, hi)]
    for x0, x1, y0, y1 in blocks:
        if x0 - side < x < x1 + side:
            out = []
            for a, b in spans:
                out += [(a, min(b, y0 - 0.018)), (max(a, y1 + 0.018), b)]
            spans = [(a, b) for a, b in out if b - a > 0.03]
    return spans


def _stands_on(ctx, surface):
    """Outline (x0, x1, y0, y1) of everything that stands on a top, by id."""
    t = ctx.tools.get(surface)["top"]
    c, h = np.array(t["center"], float), np.array(t["half_size"], float)
    held = ctx.memory.get("held", {}).values()
    out = {}
    for i, it in ctx.tools.items.items():
        if i in held or not (it.get("kind") == "loose" or "stays" in it) or not ctx.world.bodies(i):
            continue
        P = ctx.world.surface_points(i)
        if abs(P[:, 2].min() - c[2]) < 0.03 and P[:, 0].max() > c[0] - h[0] and P[:, 0].min() < c[0] + h[0] and P[:, 1].max() > c[1] - h[1] and P[:, 1].min() < c[1] + h[1]:
            out[i] = (*np.quantile(P[:, 0], (0, 1)), *np.quantile(P[:, 1], (0, 1)))
    return out


@lru_cache(maxsize=1)
def _lanes():
    """Strokes the right arm can make in one go, by how far to the side of its shoulder. Worked out by sim/counter_wiping/lanes.py."""
    return json.loads((Path(__file__).resolve().parents[2] / "data/wipe_lanes.json").read_text())


def _best(dx):
    return max((g["top"] for g in _lanes() if abs(g["dx"] - dx) < 0.011), default=0.0)


def _stands(ctx, hand, xs, edge_y, near=None):
    """Where to stand, one after the other along the counter, so that every stroke in xs is made by the arm shape that gets furthest out.
    near: only strokes from .. to this far to the right of the shoulder. Returns (stands with their strokes, strokes without a stand)."""
    r = ctx.robot
    sh = r.shoulder(hand)
    left, out = list(xs), []
    spots = [(float(b), edge_y + STAND_Y, np.pi / 2) for b in np.arange(min(xs) - 0.5, max(xs) + 0.5, 0.04)]
    spots = [b for b in spots if r.keep_out is None or not (r.keep_out(*b) or r.keep_out(b[0], b[1] - 0.35, b[2]))]

    def top(x, b):
        dx = x - b[0] + sh[1]
        return _best(dx) if near is None or near[0] <= dx <= near[1] else 0.0

    for least in (0.52, 0.45):  # first only strokes that get nearly as far as any do, then what that leaves over
        while left and spots:
            def worth(b):
                return sum(max(0.0, top(x, b) - 0.35) for x in left if top(x, b) >= least)

            b = max(spots, key=worth)
            mine = [x for x in left if top(x, b) >= least]
            if len(mine) < (4 if least > 0.5 else 1):  # not worth driving there just for a few cm more
                break
            left = [x for x in left if x not in mine]
            out.append((b, mine))
    return sorted(out, key=lambda s: s[0][0]), left


@skill(start="a hand holds a damp rag; small things were moved off the top",
       success="every stroke that is not blocked was made with the rag pressed on the top", recovery="wipe what was missed from another standing place",
       hands="one", status="candidate", tags=("cloth", "wipe", "clean"))
def wipe_top(ctx, surface: str, kind: str = "soap", hand: str = "right"):
    """Wipe a counter in strokes from the front edge out towards the wall, each beside the last. The hand points down near the robot and leans
    over further out, which gains 10 cm (4 in) of reach. The arm's own joint sensors keep the fingertips at the height that squeezes the rag
    by a set amount; the top's height has to be known to about a millimetre. What can't be moved is wiped around. kind is only for the
    record (which pass it is)."""
    r = ctx.robot
    rag = _rag_in(ctx, hand)
    if rag is None or hand != "right":
        return SkillResult(False, [Check("start_rag_in_right_hand", False, source="robot")], "start:no_rag")
    env = ctx.memory.get("env")
    if env is not None and "tally" in env.props:
        env.props["tally"].kind_of[rag] = kind
    park_idle(ctx, hand)
    t = ctx.tools.get(surface)["top"]
    c, h, z = np.array(t["center"][:2], float), np.array(t["half_size"], float), float(t["center"][2])
    lo, hi = c - h, c + h
    blocks = _stands_on(ctx, surface)
    for k, (x0, x1, y1) in enumerate(t.get("fronts", ())):  # a strip in front of a sink, only y1 deep, goes with this top
        lo, hi = np.minimum(lo, [x0, lo[1]]), np.maximum(hi, [x1, hi[1]])
        blocks[f"sink_{k}"] = (x0 + 0.03, x1 - 0.03, y1, hi[1] + 1.0)
    n = int(np.ceil((hi[0] - lo[0] - 0.026) / LANE))
    xs = [float(x) for x in np.linspace(lo[0] + 0.013, hi[0] - 0.013, n + 1)]
    ignore = item_bodies(ctx, rag)
    near_bodies = [n for k in blocks if k in ctx.tools.items for n in item_bodies(ctx, k)]
    shallow = 2 * h[1] < 0.55  # m: the folded hand is carried about 0.5 m in front
    if shallow or r.tcp_pose(hand)[0][2] < 1.25:  # or it couldn't be raised beside the tap
        _back_off(ctx, 0.25)
        tuck_rag(ctx, hand, aside=shallow)
    missed, errs, done, n_stands, t0 = [], [], 0.0, 0, r.d.time
    for near in (None, (-0.03, 0.07)):  # then what was left out once more, from right in front of it, where the arm manages nearly everything
        again = [m for m in missed if m[3] in ("no place to stand", "no stroke found", "no clear route")]
        if near:
            if not again:
                break
            missed = [m for m in missed if m not in again]
        stands, nowhere = _stands(ctx, hand, xs if near is None else sorted({m[0] for m in again}), lo[1], near)
        missed += [(x, float(lo[1]), float(hi[1]), "no place to stand") for x in nowhere]
        if stands and abs(r.base_pose()[0] - stands[0][0][0]) > abs(r.base_pose()[0] - stands[-1][0][0]):
            stands.reverse()
        n_stands += len(stands)
        for b, mine in stands:
            if abs(r.base_pose()[1] - b[1]) < 0.15 and abs(r.base_pose()[0] - b[0]) > 0.02:
                _back_off(ctx, 0.35)
            fail = None
            for spot in ((b[0], b[1] - 0.35, b[2]), b):
                while fail is None and abs(r.base_pose()[0] - spot[0]) > 1.0:  # in hops: the route search looks about 1.5 m far
                    at = r.base_pose()
                    fail = drive(ctx, (at[0] + 0.9 * float(np.sign(spot[0] - at[0])), spot[1], b[2]), "along the counter")
                fail = fail or drive(ctx, spot, "to wipe")
                if shallow and not fail and spot is not b:  # here there is room for it
                    tuck_rag(ctx, hand, aside=True)
            if fail:
                missed += [(x, float(lo[1]), float(hi[1]), fail.checks[0].value) for x in mine]
                continue
            d_, m_ = _strokes(ctx, hand, mine, blocks, lo[1], hi[1], z, ignore, errs, near_bodies)
            done += d_
            missed += m_
            tuck_rag(ctx, hand, aside=shallow)  # high enough to pass over what stands there
            if r.gripper_opening(hand) < 0.003:
                break
        if r.gripper_opening(hand) < 0.003:
            break
    _back_off(ctx, 0.25)
    want = done + sum(q - p for _, p, q, _ in missed)
    e = np.abs(errs) * 1000 if errs else np.full(1, 99.0)
    why = {}
    for x, p, q, w in missed:
        why[w] = round(why.get(w, 0) + q - p, 2)
    checks = holding_checks(ctx, rag, [hand])
    checks += [Check("strokes_done", done > 0.75 * want, round(done / max(want, 1e-6), 3), 0.75, "robot", f"metres of strokes left out, by reason: {why}"),
               Check("height_kept_mm", float(np.quantile(e, 0.9)) < 1.5, round(float(np.quantile(e, 0.9)), 2), 1.5, "robot",
                     "fingertips off the height they should have while wiping, 9 of 10 readings are within this")]
    return SkillResult.from_checks(checks, "wipe:", {"seconds": round(float(r.d.time - t0)), "metres": round(done, 1), "stands": n_stands, "left_out_m": why, "around": sorted(blocks)})


def _strokes(ctx, hand, xs, blocks, y0, y1, z, ignore, errs, near=()):
    """All strokes from one standing place. near: bodies that the arm keeps 8 mm (0.3 in) away from: pressing, it bends a little. Returns (metres wiped, [(x, from, to, why) left out]); errs gets the height errors."""
    r = ctx.robot
    bx, by, yaw = r.base_pose()
    sh = r.shoulder(hand)
    S = np.array([bx + np.cos(yaw) * sh[0] - np.sin(yaw) * sh[1], by + np.sin(yaw) * sh[0] + np.cos(yaw) * sh[1]])
    dt = 0.04

    def follow(qs, speed, trim, keep):
        """Along joint waypoints about 2 cm apart at a steady pace; the lift makes good what the height is off by the joint sensors."""
        prev = r.arm_joints(hand) - np.r_[trim, np.zeros(len(qs[0]) - 1)]
        for q in qs:
            n = max(1, int(round(0.02 / speed / dt)), int(np.ceil(np.abs(q - prev)[1:].max() / 1.2 / dt)))  # where a joint has far to turn, slower
            for k in range(n):
                w = prev + (q - prev) * (k + 1) / n
                r._straight({hand: w + np.r_[trim, np.zeros(len(q) - 1)]}, dt)
                if keep:
                    e = float(r.commanded_tcp()[hand][2] - trim - r.tcp_pose(hand)[0][2])
                    trim = float(np.clip(trim + 0.15 * e, -0.006, 0.006))
                    errs.append(e)
            prev = q
        return trim

    def plan(x, a, b):
        """The furthest stroke from a that the arm makes at x."""
        rows = sorted((g for g in _lanes() if abs(g["dx"] - (x - S[0])) < 0.031), key=lambda g: (-g["top"], abs(g["dx"] - (x - S[0]))))
        for g in rows[:5]:
            top = min(b, y0 + g["top"])
            if top - a < 0.05:
                continue
            for most in ((41.0, 43.0) if y1 - y0 < 0.55 else (43.0, LEAN[2])):  # at 45 the wrist is 0.4 mm off the top, at 41 10 mm (0.4 in) and as far from the wall
                W, n_down = lane_poses(S, x, a, top, z, g["turn"], g["flip"], edge=a < y0 + 0.01, most=most)
                got = r.arm_line(hand, W, seed=np.array(g["q"]), ignore=ignore, step=0.02, self_gap=0.012, joint_step=0.5)
                if got and near and r.arm_room(hand, [q for leg in got for q in leg], near) < 0.008:
                    got, r.last_unreachable = None, "the arm too close to what stands there"
                if got:
                    return got, n_down, top, {**g, "lean": most}
        return None, 0, a, None

    done, missed = 0.0, []
    for x in xs:
        for a, b in _free_spans(blocks.values(), x, y0, y1 - 0.02, BESIDE):
            if abs(r.base_pose()[1] - by) > 0.006 and np.hypot(r.base_pose()[0] - bx, r.base_pose()[1] - by) < 0.05:  # the strokes push the base back bit by bit
                drive(ctx, (bx, by, yaw), "back up to the counter")
            got, n_down, top, g = plan(x, a, b)
            if got is not None and not (r.swing_to(hand, got[0][-1], carried=ignore) or r.swing_to_pose(hand, None, 1.2, carried=ignore, joints=got[0][-1])):
                got, r.last_unreachable = None, f"no clear way for the arm: {getattr(r, 'arm_block', None)}"
            if got is None:
                behind = a > y0 + 0.01
                missed.append((x, float(a), float(b), "behind something" if behind else "no stroke found"))
                ctx.note("stroke left out", x=x, start=float(a), why=str(r.last_unreachable))
                continue
            trim = follow([q for leg in got[1:n_down] for q in leg], 0.15, 0.0, False)
            follow([q for leg in got[n_down:] for q in leg], SPEED, trim, True)
            ctx.note("stroke", turn=g["turn"], flip=g["flip"], lean=g["lean"], x=round(x, 3), dx=round(float(x - S[0]), 3), top=round(float(top), 3), err_mm=[round(1000 * e, 1) for e in errs[-int((top - a) / SPEED / dt)::10]])
            done += top - a
            if b - top > 0.01:
                missed.append((x, float(top), float(b), "out of reach"))
            q = r.arm_joints(hand)
            r.move_joint_targets({hand: q + np.r_[HANG - 0.02, np.zeros(len(q) - 1)]}, 0.6)
            if r.gripper_opening(hand) < 0.003:  # shut on nothing: the rag has slipped out
                ctx.note("rag lost", x=round(x, 3))
                return done, missed + [(q, float(y0), float(y1), "rag lost") for q in xs if q > x]
    return done, missed


# ------------------------------------------------------------------ the whole chore
OWN = ("rag_box", "soap_bottle")  # stand there for this chore: wiped around, but nothing to ask the person about


def _flag(ctx, item, surface, code, words, m2, chore="wipe_counters"):
    """Put what stayed on the counter on the household's map, for the person to look at."""
    home, ids = ctx.memory.get("home"), ctx.memory.setdefault("home_ids", {})
    if home is None:
        return
    p, R = ctx.world.pose(item)
    e = ctx.tools.get(item)
    if item not in ids:
        ids[item] = home.see(e["name"], pos=[float(v) for v in p], size=e["size_m"], yaw=float(np.arctan2(R[1, 0], R[0, 0])), on=surface).id
    if home.may_move(ids[item], default="none") != "no":
        home.flag(ids[item], chore=chore, code=code, why=words, surface=surface, blocked_m2=m2)


@skill(start="both hands are empty; fresh rags in their box, room in the tub", success="every top was wiped with each kind of rag, and what was moved stands where it stood",
       recovery="call it again for the tops that were missed", status="candidate", tags=("cloth", "wipe", "clean", "tidy"))
def wipe_counters(ctx, tops: list, kinds: list = ("soap", "water"), hamper: str = "laundry_hamper", wetness: str = "damp", spare: str | None = None,
                  chore: str = "wipe_counters"):
    """Wipe counters one after the other. What is small and moves about goes onto the next top meanwhile, and back afterwards. Each pass has its
    own fresh damp rag. What can't or mustn't be moved is wiped around and flagged on the map (ctx.memory["home"], a home_objects.Home).
    spare: the top that takes the small things, if not the next one. chore: what the map calls it."""
    from homebot.skills.tidy import put_in

    from .set_aside import can_move, put_anywhere, set_aside, set_back

    r, checks, rows, moved, flagged = ctx.robot, [], {}, {}, {}
    for n, top in enumerate(tops):
        t0, out = r.d.time, []
        other = spare or tops[(n + 1) % len(tops)]
        for k, (x0, x1, y0, y1) in sorted(_stands_on(ctx, top).items(), key=lambda q: q[1][2]):  # the front ones first
            _look(ctx, k if k not in OWN else None)
            yes, why = can_move(ctx, k)
            if yes:
                res = set_aside(ctx, k, other)
                if not res.ok and k in _stands_on(ctx, top):
                    res = set_aside(ctx, k, other)
                if not res.ok and k in ctx.memory.get("held", {}).values():
                    put_anywhere(ctx, k)
                if res.ok or k in ctx.memory.get("stood", {}):
                    out.append(k)
                if res.ok:
                    continue
                why = ("no_room" if "no_room" in res.failure else "out_of_reach" if "stand" in res.failure else "dropped", res.failure)
            if k in OWN:
                continue
            flagged[k] = {"on": top, "code": why[0], "why": why[1], "blocked_m2": round(float((x1 - x0) * (y1 - y0)), 3)}
            _flag(ctx, k, top, why[0], why[1], flagged[k]["blocked_m2"], chore)
        t1 = r.d.time
        rows[top] = {"moved": out, "aside_s": round(t1 - t0)}
        for kind in kinds:
            if len(ctx.memory.setdefault("used_rags", [])) >= ctx.tools.get("used_rags")["holds"]:
                empty_used_cloths(ctx, hamper)  # what stays behind is tried again at the end
            t1 = r.d.time
            for fn, how in ((fetch_cloth, {}), (dampen_cloth, {"wetness": wetness})):
                res = fn(ctx, **how)
                if not res.ok:
                    break
            tap = next((c for c in res.checks if c.name == "tap_shut_deg"), None)
            if tap is not None and not tap.passed:
                park_idle(ctx, "right")
                left = _shut(ctx, ctx.tools.get("tap")["lever"], "left")
                checks.append(Check("tap_shut_deg", left < 3, round(left, 1), 3, "sim_state", real_robot="camera: no stream under the outlet"))
            if kind == "soap" and "right" in ctx.memory.get("held", {}):
                try:
                    res = soap_cloth(ctx)
                except SelfContactRefused as e:
                    res = SkillResult(False, [], f"arms_meet: {e}")
                    _back_off(ctx, 0.35)
                    r.retract(keep=("right",))
                    tuck_rag(ctx, "right")
                if not res.ok:  # damp microfiber alone still takes off most of the dirt
                    checks.append(Check(f"{top}_soap", False, res.failure, source="robot"))
            if "right" in ctx.memory.get("held", {}):  # a rag that got a bit more or less water than asked for still wipes
                t2 = r.d.time
                res = wipe_top(ctx, top, kind)
                rows[top][kind] = {k: res.outputs.get(k) for k in ("seconds", "metres", "left_out_m")} | {"rag_s": round(t2 - t1), "strokes_done": next((c.value for c in res.checks if c.name == "strokes_done"), None)}
                drop = drop_used_cloth(ctx)
                if not drop.ok and _rag_in(ctx, "right"):  # no room in the tub, or no way into it: then straight to the hamper
                    used = _rag_in(ctx, "right")
                    _by_the_hamper(ctx, hamper)
                    drop = put_in(ctx, used, hamper)
                checks += [Check(f"{top}_{kind}_{c.name}", c.passed, c.value, c.threshold, c.source) for c in res.checks + drop.checks]
            else:
                checks.append(Check(f"{top}_{kind}_rag_ready", False, res.failure, source="robot"))
        t3 = r.d.time
        for k in out[::-1]:
            _look(ctx, k)
            goal = np.array(ctx.memory["stood"][k]["pos"], float) if k in ctx.memory.get("stood", {}) else None
            res = set_back(ctx, k)
            if not res.ok:
                _look(ctx, k)  # where does it really stand?
                p, R = ctx.world.pose(k)
                off = 1000 * float(np.linalg.norm((p - goal)[:2])) if goal is not None else 1e3
                res = SkillResult(True, [], "", {"off_mm": round(off)}) if looking.seeing(ctx) and off < 20 and R[2, 2] > 0.95 else set_back(ctx, k)
            if not res.ok and k in ctx.memory.get("held", {}).values():
                put_anywhere(ctx, k)
            moved[k] = res.outputs.get("off_mm") if res.ok else res.failure
            checks.append(Check(f"{k}_back", res.ok, moved[k], source="robot"))
        rows[top]["back_s"] = round(r.d.time - t3)
        ctx.note("counter wiped", top=top, **rows[top])
    checks += empty_used_cloths(ctx, hamper).checks
    home = ctx.memory.get("home")
    return SkillResult.from_checks(checks, "wipe:", {"tops": rows, "moved": moved, "flagged": flagged, "summary": home.summary(chore) if home is not None else ""})
