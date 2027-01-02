"""Candidates: how light it is, and working a wall switch: toggle, rocker, slide dimmer, push button."""

import numpy as np

from homebot import alerts
from homebot.core import Check, SkillResult, skill
from homebot.robot import tcp_frame
from homebot.skills.manipulation import drive, item_bodies, park_idle, shape_then_drive_in

TIP = 0.015  # m the closed fingertips reach beyond the tool centre (stock gripper)
TIP_MID, TIP_HALF = -0.006, 0.010  # m along the tool's x axis: middle and half of their thickness
TOUCH = 0.0015  # m the hand is held back when it has touched the plate
MOST = 0.006  # m the switch may hold the hand back before it stops pushing
BRIGHTER = 1.6  # times as much light: it was this lamp


def measure_light(ctx) -> float:
    """Lux about the robot. By camera: from the exposure it chose and how bright the picture came out, so only to a factor of about two. The robot's own lamp goes off for the moment."""
    meter = ctx.memory["env"].props.get("light_meter") if "env" in ctx.memory else None
    if hasattr(ctx.world, "see"):
        cam = ctx.world.camera("head_cam", (540, 960))
        cam.lamp = False
        try:
            f = ctx.world.see("head_cam", (540, 960))
        finally:
            cam.lamp = True
        if f.light is not None:
            return float(f.light.lux)
    return float(meter()) if meter else float("nan")


def _face(ctx, item):
    """(place on the wall, way out of the wall)."""
    p, R = ctx.world.pose(item)
    return np.asarray(p, float), np.asarray(R, float)[:, 0]


def _look_for(ctx, item, along, updown):
    """Find the plate near where it is noted down; correct its place and kind. The Found, or None. A switch it has worked before is known by its
    kind, which then only has to be told from an outlet (a dimmer pushed to the top looks much like a rocker). When it isn't sure, it looks
    straight at what comes nearest to a switch."""
    from vision import switches

    p, n = _face(ctx, item)
    known = ctx.memory.get("switch_kinds", {}).get(item)
    ctx.world.calibrate()
    at, good = p, []
    for _ in range(2):
        ctx.world.turn_to([at])
        f = ctx.world.see("head_cam", (1080, 1920))
        got = switches.find(f, p, n, kinds=known and [known], along=along, updown=updown)
        ctx.note("looked for the switch", lux=round(f.light.lux, 2) if f.light else None,
                 seen=[(g.kind, round(g.plate, 2), round(g.like, 2), round(g.ahead, 2), np.round(g.pos - p, 3).tolist()) for g in got[:4]])
        good = [g for g in got if g.sure]
        maybe = [g for g in got if g.kind in switches.SWITCHES and g.like > 0.25]
        if good or not maybe:
            break
        at = max(maybe, key=lambda g: g.like).pos
    if not good:
        return None
    g = min(good, key=lambda g: np.linalg.norm(g.pos - p))
    e = ctx.memory["env"]
    e.belief.bm.body_pos[e.model.body(ctx.tools.get(item)["sim_body"]).id] += g.pos - p
    e.belief.refresh()
    return g


def _lost(ctx) -> bool:
    """By camera: whether it has driven some way since it last was sure of where it stands."""
    b = getattr(ctx.world, "b", None)
    return b is not None and bool(ctx.world.marks().marks.use.any()) and b.since >= ctx.world.marks().every


def _settle(ctx, at):
    """Close to a wall little of the door and the walls is in the picture, in dim light less still. If it isn't sure where it stands, it steps
    back to where it sees more, and comes again. Wheels alone were 10 cm off after 1.5 m, and a finger then presses beside the switch."""
    x, y, yaw = at
    for back in (0.4, 0.8):
        if not _lost(ctx):
            return None
        if not drive(ctx, (x - back * np.cos(yaw), y - back * np.sin(yaw), yaw), "back to see where it is"):
            ctx.note("looked where it is", sure=not _lost(ctx))
        fail = drive(ctx, at, "before the switch")
        if fail:
            return fail
    return SkillResult(False, [Check("knows_its_place", False, source="perception")], "lost") if _lost(ctx) else None


def _stand(ctx, p, n, dist, sides=(0, 0.15, -0.15, 0.3, -0.3)):
    yaw = float(np.arctan2(-n[1], -n[0]))
    side = np.cross([0, 0, 1.0], n)
    for d in (dist, dist + 0.15, dist - 0.1, dist + 0.3):
        for s in sides:
            b = p + d * n + s * side
            if not (ctx.robot.keep_out and ctx.robot.keep_out(b[0], b[1], yaw)) and ctx.robot.path_to(b[0], b[1], yaw) is not None:
                return drive(ctx, (b[0], b[1], yaw), "before the switch") or _settle(ctx, (b[0], b[1], yaw))
    return SkillResult(False, [Check("room_before_switch", False, source="robot")], "no_room")


@skill(start="the switch's place on the wall is known to about 25 cm, and the floor before it is free",
       success="the light the robot measures went up (or down, for on=False) by more than half",
       recovery="if nothing got brighter either way, its lamp may be off at the lamp itself or broken: tell the user",
       hands="one", status="candidate", tags=("light", "switch"))
def flip_switch(ctx, item: str, on: bool = True, hand: str = "right", within: float = 0.28):
    """Find a wall switch by camera, see what kind it is, work it with the closed fingertips, and check by the light itself.
    Toggle: push the lever over from below (above for off). Rocker: press its top (bottom). Dimmer: push the slide up (down).
    Button: press. A lever's side doesn't say whether the light is on where two switches work one lamp, so if the light didn't
    change, the other way is tried. Never touches an outlet or anything it isn't sure of."""
    r, checks = ctx.robot, []
    seeing = hasattr(ctx.world, "look")
    p, n = _face(ctx, item)
    kind = ctx.tools.get(item)["switch"]["kind"]
    park_idle(ctx, hand)
    fail = _stand(ctx, p, n, 0.95)
    if fail:
        return fail
    if seeing:
        got = _look_for(ctx, item, within, 0.10)
        got = got and (_look_for(ctx, item, 0.06, 0.06) or got)  # its place from a picture with it in the middle
        # from closer by, then from either side: the edge of a plate in the wall's own colour hardly shows from straight ahead
        for dist, sides in ((0.70, (0, 0.15, -0.15)), (0.80, (0.35, 0.25)), (0.80, (-0.35, -0.25))):
            if got is None and not _stand(ctx, p, n, dist, sides):
                got = _look_for(ctx, item, within, 0.10)
        if got is None:
            return SkillResult(False, [Check("switch_found", False, source="perception")], "switch_not_found")
        kind = got.kind
        checks.append(Check("switch_found", True, kind, source="perception"))
        p, n = _face(ctx, item)
    before = measure_light(ctx)
    r.set_gripper(hand, 0.0)
    R = tcp_frame(-n, np.cross([0, 0, 1.0], n))
    up = np.array([0, 0, 1.0])
    mid = R[2, 0] * TIP_MID  # how far the tips' middle is above the tool centre

    def at(z, off):  # tips' middle z above the switch's, their ends `off` from the wall
        return p + n * (off + TIP) + up * (z - mid), R

    lever, slide = kind == "toggle", kind == "dimmer"
    ways = [1, -1] if on else [-1, 1]
    if kind == "button":
        ways = [0]
    checked, after, feel = None, before, {}
    near = {1: -0.026 if lever else -0.045, -1: 0.026 if lever else 0.045} if lever or slide else {1: 0.024, -1: -0.024, 0: 0.0}
    out = 0.06
    poses = [at(0, out), at(0.045 if slide else 0.026, out), at(-0.045 if slide else -0.026, out), at(-0.045 if slide else -0.026, 0.010), at(0.0, 0.010)]
    ignore = item_bodies(ctx, item)
    plan = r.plan({hand: poses[:1] + poses[-1:]}, near=p[:2], ignore=ignore, heading=float(np.arctan2(-n[1], -n[0])), heading_tol=0.7)
    if plan is None:
        return SkillResult(False, checks + [Check("base_pose_found", False, r.last_unreachable, source="robot")], "no_base_pose")
    fail, _ = shape_then_drive_in(ctx, hand, poses, plan.base, 0.20, ignore, "to the switch")
    if fail:
        return fail

    def lag():  # how far the switch holds the hand back from where it is told to go
        return r.commanded_tcp()[hand] - r.tcp_pose(hand)[0]

    def press(z0, z1, off0, off1, most):
        """Straight from one place to the other in 1.5 mm steps, until the hand is held back by `most` m, or something gave way."""
        a, b = at(z0, off0)[0], at(z1, off1)[0]
        way = (b - a) / np.linalg.norm(b - a)
        free, top = lag() @ way, 0.0
        for s in np.append(np.arange(0.0015, np.linalg.norm(b - a), 0.0015), np.linalg.norm(b - a)):
            r.move_hands({hand: (a + s * way, R)}, 0.12, correct=0, fold=False)
            held = lag() @ way - free
            top = max(top, held)
            if held > most:
                break
        return round(1000 * top, 1)

    def off_the_plate(z):
        """Touch the plate beside the lever lightly, and say how far out to slide along it: after driving up, the robot knows the wall to some
        5 mm only, and fingertips pressed on the plate stick instead of moving the lever."""
        r.move_hands({hand: at(z, 0.022)}, 1.0, steps=3, correct=2, fold=False)
        free, off = lag() @ -n, 0.022
        while off > -0.008:
            off -= 0.001
            r.move_hands({hand: at(z, off)}, 0.12, correct=0, fold=False)
            if lag() @ -n - free > TOUCH:
                off += TOUCH
                break
        r.move_hands({hand: at(z, off + 0.004)}, 0.4, correct=0, fold=False)
        return off + 0.004

    for w in ways:
        z = near[w]
        r.move_hands({hand: at(z, out)}, 0.8, correct=2, fold=False)
        if lever or slide:
            off = off_the_plate(z)
            feel[w] = press(z, (-0.006 if lever else 0.012) * w, off, off, MOST)
        else:
            r.move_hands({hand: at(z, 0.022)}, 0.8, steps=2, correct=2, fold=False)
            feel[w] = press(z, z, 0.022, 0.004, MOST)
        r.wait(0.2)
        r.move_hands({hand: (r.tcp_pose(hand)[0] + n * out, R)}, 0.8, correct=0, fold=False)
        after = measure_light(ctx)
        ctx.note("worked the switch", way=w, switch=kind, lux=(round(before, 2), round(after, 2)), held_back_mm=feel[w])
        checked = after > BRIGHTER * before if on else after < before / BRIGHTER
        if checked:
            ctx.memory.setdefault("switch_kinds", {})[item] = kind
            break
    r.move_hands({hand: at(0, out)}, 0.6, correct=0, fold=False)
    x, y, yaw = r.base_pose()
    drive(ctx, (x - 0.25 * np.cos(yaw), y - 0.25 * np.sin(yaw), yaw), "back from the wall")
    checks.append(Check("light_changed", bool(checked), {"before_lux": round(before, 2), "after_lux": round(after, 2)}, BRIGHTER, "perception"))
    return SkillResult.from_checks(checks, "switch:", {"kind": kind, "held_back_mm": feel, "lux": after})


@skill(start="", success="the robot measures at least `lux`", recovery="the user has been told; do what can be done in the dark, or wait",
       hands="one", status="candidate", tags=("light", "switch"))
def need_light(ctx, lux: float, switch: str, hand: str = "right"):
    """Before work that needs light: measure it, and only if it is too dark turn on the light. The user is told if that fails."""
    have = measure_light(ctx)
    ctx.note("light here", lux=round(have, 2), needed=lux)
    if have >= lux:
        return SkillResult(True, [Check("light_enough", True, round(have, 2), lux, "perception")], None, {"turned_on": False})
    got = flip_switch(ctx, switch, True, hand)
    have = got.outputs.get("lux", have)
    name = ctx.tools.get(switch).get("name", switch)
    if got.ok and have >= lux:
        alerts.clear("light_" + switch, f"The light works again ({name}).")
        ctx.memory.setdefault("lights_turned_on", []).append(switch)
        return SkillResult(True, got.checks + [Check("light_enough", True, round(have, 2), lux, "perception")], None, {"turned_on": True})
    alerts.send("needs you", f"It is too dark for me to work (about {have:.2g} lux, I need {lux:g}) and I couldn't get the light on with the {name}. "
                "Could you turn on a light?", key="light_" + switch)
    return SkillResult(False, got.checks + [Check("light_enough", False, round(have, 2), lux, "perception")], "too_dark")


@skill(start="", success="lights that need_light turned on are off again", recovery="tell the user the light is still on", hands="one",
       status="candidate", tags=("light", "switch"))
def lights_back_off(ctx, hand: str = "right"):
    """After the work: turn off what need_light turned on, and nothing else."""
    checks = []
    for s in ctx.memory.pop("lights_turned_on", []):
        checks += flip_switch(ctx, s, False, hand).checks
    return SkillResult.from_checks(checks or [Check("nothing_to_turn_off", True, source="robot")], "lights:")
