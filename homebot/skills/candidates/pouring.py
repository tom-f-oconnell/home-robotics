"""Candidate skills for filling a container and pouring from it: working a hinged control
(tap lever, dispenser knob), holding a container under a tap, pouring into another one, and
taking a thing out from under something and putting it back there. They use tool list
fields: `mouth` (centre and radius of the rim), `opening`, `hinge`, `outlet`.

All of them keep the hand's heading on the line from the shoulder to the work, which suits
both arm types: AhaRobot's own arms and arms that only swing up and down."""

import numpy as np

from homebot import control
from homebot.core import Check, SkillResult, skill
from homebot.robot import rot_about, tcp_frame
from homebot.skills.manipulation import carried_bodies, drive, grasp_tcp, holding_checks, home_of, item_bodies, item_grasp_rel, let_go, park_idle

UP = np.array([0.0, 0.0, 1.0])
OTHER = {"left": "right", "right": "left"}
DISTS = (0.55, 0.50, 0.60, 0.45, 0.65, 0.70, 0.40)  # shoulder to work, in the order tried
SPARE = 0.008  # m: how much lower than it goes the turning hand must still clear everything
OVERSHOOT = 0.04  # how far past the rim water and kibble land (seen in simulation, from 10 to 15 cm up)
CARRY = (0.44, 1.15)  # where a held thing is carried: ahead of the shoulder, and height (m)


def _dir(yaw):
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def _hand(yaw, roll=0.0):
    """A level hand heading along yaw, its fingers opening to the right, rolled by `roll`."""
    a = _dir(yaw)
    return tcp_frame(a, rot_about(a, roll) @ np.cross(a, UP))


def _base_for(ctx, hand, point, yaw, dist, turn):
    """Base pose with the hand's shoulder `dist` behind the point along yaw, the base's own
    heading `turn` away from yaw."""
    s = ctx.robot.shoulder(hand)
    psi = yaw - turn
    c, sn = np.cos(psi), np.sin(psi)
    b = np.asarray(point, float)[:2] - dist * _dir(yaw)[:2] - np.array([c * s[0] - sn * s[1], sn * s[0] + c * s[1]])
    return float(b[0]), float(b[1]), float((psi + np.pi) % (2 * np.pi) - np.pi)


def _eyes(ctx):
    """Whether the robot goes by its cameras (homebot/eyes.py) instead of being told where things are."""
    return hasattr(ctx.world, "look")


def see_from(ctx, item, enough=0.85):
    """Drive to where the head camera has a free view of an item, if it hasn't now. Goes by the map the robot believes: rays from
    the camera to the item's upper rim must not meet furniture, other things or the robot's own arms. False if there is no such place."""
    import mujoco

    r, w = ctx.robot, ctx.world
    m, d = r.m, mujoco.MjData(r.m)
    d.qpos[:] = r.d.qpos
    cam, p = m.camera("head_cam").id, w.pose(item)[0]
    base = [int(m.joint(j).qposadr[0]) for j in ("base_x", "base_y", "base_yaw")]

    def seen(b):
        d.qpos[base] = b
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        return w.shows(item, d=d) if 0.35 < np.hypot(*(p - d.cam_xpos[cam])[:2]) < 1.9 else 0.0

    here = r.base_pose()
    if seen(here) >= enough:
        return True
    cands = []
    for dist in (0.75, 0.9, 1.05, 1.25):
        for way in np.arange(16) * np.pi / 8:
            for turn in np.radians((0, 30, -30, 60, -60)):
                b = (p[0] - dist * np.cos(way), p[1] - dist * np.sin(way), float((way + turn + np.pi) % (2 * np.pi) - np.pi))
                if r.keep_out is None or not r.keep_out(*b):
                    cands.append((np.hypot(b[0] - here[0], b[1] - here[1]) + 0.3 * abs((b[2] - here[2] + np.pi) % (2 * np.pi) - np.pi), b))
    tried = 0
    good = [(c, b, seen(b)) for c, b in sorted(cands)]
    most = max([g[2] for g in good] + [0.0])
    if most < enough:  # something always hides part of it, such as the spout above a cup
        enough = max(0.9 * most, 0.3)
        if seen(here) >= enough:
            return True
    for _, b, share in good:
        if share < enough:
            continue
        if r.path_to(*b, carried=carried_bodies(ctx)) is not None and drive(ctx, b, f"where {item} can be seen") is None:
            return True
        tried += 1
        if tried > 6:
            break
    ctx.note("no place to see it from", item=item)
    return False


def _find(ctx, item):
    """Before planning with an item: go where it can be seen and look. False if it isn't found and never has been in this run."""
    if not _eyes(ctx):
        return True
    b = ctx.world.b
    if b.unsure[:2].max() > 0.008:  # where it stands comes first: a thing seen from a wrong place is put in a wrong place
        b.since = max(b.since, 1.0)
        ctx.world.calibrate()
        ctx.world.face_ahead()
        ctx.world.arrived()
    loc = ctx.tools.get(item)["location"]
    if "on" in loc and item not in ctx.world.seen and item not in ctx.memory.get("held", {}).values():
        if _find(ctx, loc["on"]):  # most likely where it belongs, by the thing it belongs to
            ctx.world.place(item, home_of(ctx, loc)[0], ctx.world.pose(item)[1])
    known = item in ctx.world.seen and item not in ctx.memory.get("held", {}).values()
    if known and item in ctx.world.shifts and b.unsure[:2].max() > 0.008:
        return True  # its place is known better than the robot's own just now: looking from here would only spoil it
    if not see_from(ctx, item) and known:
        return True  # half hidden things are found in wrong places; there is another look on arrival
    got = ctx.world.look([item])[item] or item in ctx.world.seen
    ctx.world.face_ahead()  # a turned head gets in the arms' way
    return got


def _unseen(item):
    return SkillResult(False, [Check("item_seen", False, item, None, "perception", "the head camera didn't find it")], "start:item_not_seen")


def _shift(ctx, item, most=0.05):
    """Standing at the work, look at the item once more: how far it is from where the plan has it (m). Zero if it doesn't show."""
    if not _eyes(ctx):
        return np.zeros(3)
    was = ctx.world.pose(item)[0]
    ctx.world.look([item])
    ctx.world.face_ahead()
    by = (ctx.world.pose(item)[0] - was) * [1, 1, 0]
    ctx.note("second look", item=item, moved_mm=np.round(1e3 * by[:2], 1).tolist())
    return by if np.linalg.norm(by) < most else np.zeros(3)


def _moved(way, by):
    return [(p + by, R) for p, R in way]


def _feel(ctx, control, hand):
    """A hinged thing in the hand is where the hand has carried it: note its angle, for a robot that can't read it."""
    if not _eyes(ctx):
        return
    it = ctx.tools.get(control)
    (c, B), ax = ctx.world.pose(control), np.array(it["hinge"]["axis"], float)
    g = np.array(next(iter(it["grasp_points"].values()))["pos"], float)
    q = B.T @ (ctx.robot.tcp_pose(hand)[0] - c)
    g, q = g - ax * (g @ ax), q - ax * (q @ ax)
    by = np.arctan2(np.cross(g, q) @ ax, g @ q)
    name = it["sim_joint"]
    ctx.world.believe_joint(name, float(np.clip(np.radians(ctx.world.joint_deg(control)) + by, *ctx.robot.m.joint(name).range)))


def _stand(ctx, options, ignore=(), tol=0.006, room=None, limit=14, turns=(0, 15, -15, 30, -30, 50, -50), dists=DISTS):
    """Where to stand. `options` is a list of (hand, point, yaw, targets), where targets is the
    pose list per hand, or a function of the base pose that gives it (None = no good).
    Returns (base, targets, joint targets, option index) for the first spot whose poses, moves
    and route are clear, or (None, reasons). Spots near the robot are tried first."""
    r = ctx.robot
    x0, y0, w0 = r.base_pose()
    cands = []
    for i, (hand, point, yaw, targets) in enumerate(options):
        for turn in np.radians(turns):
            for k, dist in enumerate(dists):
                b = _base_for(ctx, hand, point, yaw, dist, turn)
                if r.keep_out is not None and r.keep_out(*b):
                    continue
                cost = np.hypot(b[0] - x0, b[1] - y0) + 0.3 * abs((b[2] - w0 + np.pi) % (2 * np.pi) - np.pi) + 0.1 * k + 0.15 * abs(turn)
                cands.append((float(cost), i, b))
    cands.sort(key=lambda c: c[0])
    why, routes = {}, 0
    for _, i, b in cands:
        t = options[i][3]
        t = t(b) if callable(t) else t
        if t is None:
            continue
        q = r.reachable_from(b, t, ignore=ignore, tol=tol, room=room, smooth=True)
        if q is None:
            w = str(getattr(r, "last_unreachable", ""))
            key = w.split(" err")[0] if w.startswith("ik") else w[:90]
            why[key] = why.get(key, 0) + 1
            continue
        back = _short_of(ctx, b)[0]
        if not r.way_in_clear(back, b, {h: v[0] for h, v in q.items()}, carried=list(carried_bodies(ctx)) + list(ignore)):
            key = f"way in: {r.last_way_in[:2]}"
            why[key] = why.get(key, 0) + 1
            continue
        if all(r.path_to(*c, carried=carried_bodies(ctx)) is None for c in _short_of(ctx, b)[:2]):
            blocked = f"no clear route: {(getattr(r, 'last_route_block', None) or {}).get('between')}"
            why[blocked] = why.get(blocked, 0) + 1
            routes += 1
            if routes >= limit:
                break
            continue
        return b, t, q, i
    why = dict(sorted(why.items(), key=lambda kv: -kv[1])[:6])
    ctx.note("no place to stand", spots=len(cands), why=why)
    return None, why


def _short_of(ctx, base, backs=(0.35, 0.25, 0.15, 0.0)):
    """Spots straight behind a standing spot, farthest first, where the base may stand."""
    out = [(base[0] - k * np.cos(base[2]), base[1] - k * np.sin(base[2]), base[2]) for k in backs]
    return [b for b in out if ctx.robot.keep_out is None or not ctx.robot.keep_out(*b)] or [base]


def _go(ctx, base, arms, label, level=False):
    """Drive to a standing spot with the arms already in their first poses: stop a little
    short of it, where there is room to swing them, then drive straight in. `arms` is
    {hand: (joint targets, first pose)}. Returns a failed result, or None once there."""
    r = ctx.robot
    fail = None
    for spot in _short_of(ctx, base):
        held = ctx.memory.get("held", {})
        swings = [dict(hand=h, q=q, carried=(carried_bodies(ctx) if len(held) == 1 else item_bodies(ctx, held[h])) if h in held else (),
                       level=level or h in held, slow=_care(ctx, held[h]) if h in held else 1.0) for h, (q, _) in arms.items()]
        fail = drive(ctx, spot, label, arms=swings)
        if fail:
            continue
        ok = all([r.swing_to(**s) for s in swings])
        fail = drive(ctx, base, label + ", straight in") if ok else None
        if ok and fail is None and _eyes(ctx):  # it knows better now where it stands
            if np.hypot(*(np.array(r.base_pose()) - base)[:2]) > 0.004:
                fail = drive(ctx, base, label + ", put right")
        if not ok:
            ctx.note("no place to swing the arm here", spot=spot, blocked_by=getattr(r, "arm_block", None))
            fail = SkillResult(False, [Check("arm_swung_out", False, None, None, "robot")], "no_clear_swing")
            continue
        if fail is None:
            r.move_hands({h: first for h, (_, first) in arms.items()}, 0.6 * max([_care(ctx, i) for i in held.values()] + [1.0]), steps=2)
            return None
    return fail


def _back_off(ctx, by=0.35, then=None):
    """Straight back from the furniture, arms as they are. then: a function of the base pose it backs off to, giving the
    arm moves that come next, to begin on the way (see drive)."""
    x, y, w = ctx.robot.base_pose()
    for k in (by, by + 0.15, by - 0.15, 0.1):
        to = (x - k * np.cos(w), y - k * np.sin(w), w)
        if drive(ctx, to, "back off", arms=then(to) if then else ()) is None:
            return True
    return False


def _fold(ctx):
    """Fold both empty arms, one after the other, by a clear way."""
    r = ctx.robot
    todo = list(r.hands)
    for _ in range(2):
        todo = [h for h in todo if not r.swing_to(h, r.home_joints(h))]


def _clear_of_others(ctx, item, target, p, grip, a):
    """Whether the upright container held at p, and the wrist behind it (the hand heads along a),
    keep off the other things standing there."""
    rad, low = max(ctx.tools.get(item)["size_m"][:2]) / 2 + 0.01, p[2] - grip
    for it in ctx.tools.items.values():
        if it["id"] in (item, target) or it.get("kind") not in ("tool", "bowl", "container") or it["id"] in ctx.memory.get("held", {}).values() or not ctx.world.bodies(it["id"]):
            continue
        q = ctx.world.pose(it["id"])[0]
        if low < q[2] + it["size_m"][2] + 0.02 and np.hypot(*(q[:2] - p[:2])) < rad + max(it["size_m"][:2]) / 2 + 0.01:
            return False
        behind = float(np.clip((p - q)[:2] @ a[:2], 0.0, 0.30))  # nearest point of the wrist and forearm
        if p[2] - 0.08 < q[2] + it["size_m"][2] + 0.02 and np.hypot(*((p - behind * a - q)[:2])) < 0.07 + max(it["size_m"][:2]) / 2:
            return False
    return True


def _no_spot(why):
    return SkillResult(False, [Check("base_pose_found", False, why, None, "robot", "how often each reason ruled a spot out")], "no_base_pose")


def _carry_swings(ctx, hand, base):
    """Ways (arguments for swing_to) to bring a held upright thing in to the carrying place in front of the
    shoulder, level, with the base at `base`; one at a time, best first."""
    r = ctx.robot
    x, y, w = base
    s = r.shoulder(hand)
    c, sn = np.cos(w), np.sin(w)
    for ahead, z in (CARRY, (0.50, 1.15), (0.44, 1.30), (0.50, 1.35)):
        l = np.array([s[0] + ahead, s[1]])
        pose = (np.array([x + c * l[0] - sn * l[1], y + sn * l[0] + c * l[1], z]), _hand(w))
        # an arm shape with every joint away from its end if there is one: from the others the next skill may find no way on
        ways = [dict(smooth=True)] + [dict(smooth=True, start={hand: a}) for a in r.arm_shapes(hand, 6)] + [{}]
        q = next((q for k in ways if (q := r.reachable_from((x, y, w), {hand: [pose]}, ignore=carried_bodies(ctx), **k)) is not None), None)
        if q is not None:
            yield dict(hand=hand, q=q[hand][0], carried=carried_bodies(ctx), level=True, slow=_care(ctx, ctx.memory["held"][hand]) if hand in ctx.memory.get("held", {}) else 1.0)


def _back_to_carry(ctx, hand, by=0.35):
    """Back off and bring the held thing in to the carrying place, at once where there is room."""
    swing = []

    def then(base):
        swing[:] = [s for s in [next(_carry_swings(ctx, hand, base), None)] if s]
        return swing

    off = _back_off(ctx, by, then)
    if off and swing and ctx.robot.swing_to(**swing[0]):
        return True
    return any(ctx.robot.swing_to(**s) for s in _carry_swings(ctx, hand, ctx.robot.base_pose()))


def _care(ctx, item):
    """How many times slower to move with this in the hand: 1 empty, 1.5 with 600 ml or more,
    to keep the water from sloshing and the load off the grip."""
    return 1.0 + 0.5 * min(1.0, ctx.world.fluid_ml(item) / 600) if hasattr(ctx.world, "fluid_ml") else 1.0


def _yaws(ctx, item, point, spread=(0, 20, -20, 40, -40)):
    a = ctx.world.pose(item)[1] @ ctx.tools.grasp(item, point)[1]
    return [float(np.arctan2(a[1], a[0]) + d) for d in np.radians(spread)]


def _release(ctx, hand):
    ctx.memory.get("held", {}).pop(hand, None)
    ctx.memory.get("tool_in_hand", {}).pop(hand, None)


def _opposite(ctx, control):
    """The hand that should hold things at a tap whose lever is this control: not the one on
    the lever's side."""
    t = ctx.tools.get(control)
    lever = ctx.tools.get(t["lever"]) if "lever" in t else t
    p, _ = ctx.world.pose(lever["id"])
    a = ctx.world.pose(lever["id"])[1] @ ctx.tools.grasp(lever["id"], next(iter(lever["grasp_points"])))[1]
    side = float(np.cross(a, UP)[:2] @ (p[:2] - np.array(t.get("outlet", p), float)[:2]))
    return "left" if side > 0 else "right"


@skill(start="the hand is empty; the item stands upright, perhaps under something, with its front free",
       success="the hand holds the item, upright, and has it in the carrying place",
       recovery="look again and retry; if it tipped over, stand it up first",
       hands="one", status="candidate", tags=("tool", "pick", "container"))
def slide_out(ctx, item, hand="right", point="side", out=0.12, lift=0.012, pre_distance=0.10, for_tap=None):
    """Pick up a round upright container (cup, decanter, jar) by its side with a level hand,
    bring it straight out towards the robot before lifting it, so that it can stand under a
    spout or shelf, and hold it upright in front of the robot. for_tap names a tap: then
    the hand away from that tap's lever takes it, whatever `hand` says."""
    r = ctx.robot
    if for_tap:
        hand = _opposite(ctx, for_tap)
    if ctx.memory.get("held", {}).get(hand) == item:
        return SkillResult(True, [Check(f"already_in_{hand}_hand", True, source="robot")], outputs={"hand": hand})
    if hand in ctx.memory.get("held", {}):
        return SkillResult(False, [Check("start_hand_empty", False, source="robot")], "start:hand_full")
    park_idle(ctx, hand)
    if not _find(ctx, item):
        return _unseen(item)
    p0, R_it = ctx.world.pose(item)
    p = p0 + R_it @ ctx.tools.grasp(item, point)[0]
    opts = []
    for yaw in _yaws(ctx, item, point):
        R, back = _hand(yaw), -_dir(yaw)
        way = [(p + back * pre_distance, R), (p, R), (p + UP * lift, R), (p + UP * lift + back * out, R)]
        opts.append((hand, p, yaw, {hand: way}))
    got = _stand(ctx, opts, ignore=item_bodies(ctx, item))
    if got[0] is None:
        return _no_spot(got[1])
    base, targets, q, _ = got
    way = targets[hand]
    r.set_gripper(hand, min(r.max_opening, ctx.tools.get(item)["size_m"][0] + 0.036))
    fail = _go(ctx, base, {hand: (q[hand][0], way[0])}, "to the item")
    if fail:
        return fail
    by = _shift(ctx, item)
    way, p = _moved(way, by), p + by
    r.move_hands({hand: way[1]}, 1.2, steps=4)
    r.close_gripper(hand)
    e = float(np.linalg.norm(r.tcp_pose(hand)[0] - p))
    checks = [Check("tcp_error_after_closing_mm", e < 0.012, round(e * 1000, 1), 12, "robot")]
    k = _care(ctx, item)
    r.move_hands({hand: way[2]}, 0.5 * k, steps=2)
    r.move_hands({hand: way[3]}, 1.2 * k, steps=4)
    hold = holding_checks(ctx, item, [hand])
    if all(c.passed for c in hold):
        ctx.memory.setdefault("held", {})[hand] = item
        ctx.memory.setdefault("tool_in_hand", {})[hand] = {"item": item, "rel": item_grasp_rel(ctx, item, [hand])[hand]}
        _back_to_carry(ctx, hand)
        hold = holding_checks(ctx, item, [hand])
    z, Q = ctx.world.pose(item)
    checks += hold + [Check("upright", Q[2, 2] > 0.94, round(float(Q[2, 2]), 3), 0.94, "sim_state", real_robot="wrist camera, or the hand's own tilt")]
    return SkillResult.from_checks(checks, "slide_out:", {"hand": hand})


@skill(start="a hand holds the container upright; its place is free",
       success="the container stands upright within 3 cm of its place and the hand is empty",
       recovery="if it fell over, pick it up and retry", hands="one", status="candidate", tags=("tool", "place", "container"))
def slide_back(ctx, item, out=0.20, lift=0.012, unless_in=None, again=False):
    """Put a held round container back in its place in the tool list, moving it in level from
    the front (the place may be under a spout or shelf), then draw the hand back.
    unless_in names a hand: if that one holds it, nothing is done (for swapping hands by way
    of the counter)."""
    r = ctx.robot
    hand = next((h for h, it in ctx.memory.get("held", {}).items() if it == item), None)
    if hand is None:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    if "on" in ctx.tools.get(item)["location"] and hand != unless_in:
        _find(ctx, ctx.tools.get(item)["location"]["on"])
    if hand == unless_in:
        return SkillResult(True, [Check(f"already_in_{hand}_hand", True, source="robot")])
    loc = ctx.tools.get(item)["location"]
    home = home_of(ctx, loc)[0]
    rel = item_grasp_rel(ctx, item, [hand])[hand][0]
    grip = np.array([0, 0, rel[2]])  # round about its axis, held at its middle to a few mm
    opts = []
    front = float(np.arctan2(*ctx.tools.grasp(item, next(iter(ctx.tools.get(item)["grasp_points"])))[1][1::-1]))
    front += np.radians(ctx.tools.get(item)["location"].get("yaw_deg", 0.0))
    for yaw in [front + d for d in np.radians((0, 20, -20, 40, -40))]:
        R, back, p = _hand(yaw), -_dir(yaw), home + grip
        way = [(p + back * out + UP * 0.025, R), (p + back * out + UP * lift, R), (p + UP * lift, R), (p + UP * 0.001, R), (p + back * 0.10, R)]
        opts.append((hand, p, yaw, {hand: way}))
    got = _stand(ctx, opts, ignore=item_bodies(ctx, item), tol=0.008)
    if got[0] is None:
        return _no_spot(got[1])
    base, targets, q, _ = got
    way = targets[hand]
    fail = _go(ctx, base, {hand: (q[hand][0], way[0])}, "to its place")
    if fail:
        return fail
    k = _care(ctx, item)
    if "on" in loc:  # once more from close by: what it belongs to
        by = _shift(ctx, loc["on"])
        if np.linalg.norm(home_of(ctx, loc)[0] - home - by) > 0.01:  # too far off to just shift the plan: plan again
            if again:
                return SkillResult(False, [Check("place_stays_put", False, loc["on"], source="perception")], "place_moved")
            return slide_back(ctx, item, out, lift, unless_in, again=True)
        way, home = _moved(way, by), home + by
    r.move_hands({hand: way[1]}, 0.5 * k, steps=3)
    r.move_hands({hand: way[2]}, 1.2 * k, steps=4)
    r.move_hands({hand: way[3]}, 0.6 * k, steps=2)
    r.set_gripper(hand, min(r.max_opening, r.gripper_opening(hand) + 0.036))
    r.move_hands({hand: way[4]}, 1.0, steps=3)
    _release(ctx, hand)
    if _back_off(ctx, 0.25, None if ctx.memory.get("held") else lambda _: [dict(hand=h, q=r.home_joints(h)) for h in r.hands]) and not ctx.memory.get("held"):
        _fold(ctx)  # or the next skill finds one arm in the other's way
    let_go(ctx, item, float(home[2]))
    if _eyes(ctx):
        ctx.world.face_ahead()
    z, Q = ctx.world.pose(item)
    ctx.tools.mark_seen(item, z, place="home")
    e = float(np.linalg.norm(z - home))
    return SkillResult.from_checks([Check("home_error_m", e < 0.03, round(e, 3), 0.03, "sim_state", real_robot="head camera"),
                                    Check("upright", Q[2, 2] > 0.98, round(float(Q[2, 2]), 3), 0.98, "sim_state", real_robot="head camera")], "slide_back:")


def _arc(ctx, control, yaw, deg, n=5):
    """Level hand poses that carry the control's grasp point round its hinge by deg, from now.
    The hand keeps its direction (a thin round lever turns in the fingers)."""
    it = ctx.tools.get(control)
    p, _ = grasp_tcp(ctx, control, next(iter(it["grasp_points"])))
    c, B = ctx.world.pose(control)
    ax = B @ np.array(it["hinge"]["axis"], float)
    return [(c + rot_about(ax, np.radians(t)) @ (p - c), _hand(yaw)) for t in np.linspace(0, deg, n)]


def _behind(pose, by, rise=0.0):
    return pose[0] - pose[1][:, 2] * by + UP * rise, pose[1]


def _work_lever(ctx, hand, way, back, control):
    r = ctx.robot
    r.set_gripper(hand, 0.05, 0.3)
    r.move_hands({hand: way[0]}, 0.8, steps=3)
    r.close_gripper(hand)
    for w in way[1:]:
        r.move_hands({hand: w}, 0.3, correct=0)
    r.wait(0.1)
    _feel(ctx, control, hand)
    r.set_gripper(hand, 0.05, 0.3)
    r.move_hands({hand: _behind(way[-1], back)}, 0.8, steps=3)


@skill(start="the hand is empty; the lever's end is reachable", success="the lever stands within 6 degrees of the angle asked for",
       recovery="grip nearer the lever's end and try again", hands="one", status="candidate", tags=("lever", "tap", "switch"))
def set_lever(ctx, control, deg, hand="right"):
    """Move a hinged lever (a tap, a machine's handle) to `deg` from its rest position: grip its
    end, carry it round its hinge, let go."""
    r = ctx.robot
    if hand in ctx.memory.get("held", {}):
        return SkillResult(False, [Check("start_hand_empty", False, source="robot")], "start:hand_full")
    park_idle(ctx, hand)
    now = ctx.world.joint_deg(control)
    opts = []
    for yaw in _yaws(ctx, control, next(iter(ctx.tools.get(control)["grasp_points"])), (0, 15, -15)):
        way = _arc(ctx, control, yaw, deg - now)
        opts.append((hand, way[0][0], yaw, {hand: [_behind(way[0], 0.12)] + way + [_behind(way[-1], 0.12)]}))
    got = _stand(ctx, opts, ignore=item_bodies(ctx, control), tol=0.008)
    if got[0] is None:
        return _no_spot(got[1])
    base, targets, q, _ = got
    fail = _go(ctx, base, {hand: (q[hand][0], targets[hand][0])}, "to the lever")
    if fail:
        return fail
    _work_lever(ctx, hand, targets[hand][1:-1], 0.12, control)
    got = ctx.world.joint_deg(control)
    return SkillResult.from_checks([Check("lever_deg", abs(got - deg) < 6, round(got, 1), deg, "sim_state",
                                          real_robot="where the hand let go of it; a camera; water running or not")], "lever:")


@skill(start="the hand is empty; the knob faces the robot", success="the knob turned by the angle asked for, within 10%",
       recovery="grip deeper and turn again by what is missing", hands="one", status="candidate", tags=("knob", "dispenser"))
def turn_knob(ctx, control, deg, hand="right", stroke=90.0):
    """Turn a two-sided knob whose axis points at the robot by `deg` in all, in strokes: grip,
    roll the hand, let go, roll back."""
    r = ctx.robot
    park_idle(ctx, hand)
    point = next(iter(ctx.tools.get(control)["grasp_points"]))
    on = ctx.tools.get(control).get("part_of")
    if on:
        _find(ctx, on)
    p, R = grasp_tcp(ctx, control, point)
    yaw = float(np.arctan2(R[1, 2], R[0, 2]))
    a, right = R[:, 2], np.cross(R[:, 2], UP)
    turned0 = ctx.world.joint_deg(control)
    sweep = [(p, _hand(yaw, t)) for t in np.radians((-90, -45, 0, 45, 90))]
    got = _stand(ctx, [(hand, p, yaw, {hand: [_behind(sweep[2], 0.08)] + sweep + [_behind(sweep[-1], 0.08)]})], ignore=item_bodies(ctx, control), room=0.006,
                 turns=(0, 10, -10, 20, -20, 30, -30))
    if got[0] is None:
        return _no_spot(got[1])
    base, targets, q, _ = got
    r.set_gripper(hand, 0.05, 0.3)
    fail = _go(ctx, base, {hand: (q[hand][0], targets[hand][0])}, "to the knob")
    if fail:
        return fail
    if on and _eyes(ctx):
        ctx.world.look([on])
    at = 0.0  # the hand's roll now
    for _ in range(int(np.ceil(deg / stroke)) + 3):
        left = deg - abs(ctx.world.joint_deg(control) - turned0)
        if left < 0.04 * deg:
            break
        p, R = grasp_tcp(ctx, control, point)
        now = float(np.degrees(np.arctan2(np.cross(right, R[:, 1]) @ a, right @ R[:, 1])))
        step = min(stroke, left)
        s0 = min((now + k * 180 for k in (-1, 0, 1)), key=lambda s: abs(s + step / 2))  # the knob is the same after half a turn
        r.roll_hand(hand, np.radians(s0 - at), max(0.3, abs(s0 - at) / 100))
        r.move_hands({hand: _behind((p, _hand(yaw, np.radians(s0))), 0.0)}, 0.7, steps=3)
        r.close_gripper(hand)
        R0 = r.tcp_pose(hand)[1]
        for s in np.linspace(s0, s0 + step, 7)[1:]:  # the wrist's last motor sits beside the fingers: the whole arm has to go with it, or the fingers swing off the knob
            r.move_hands({hand: (p, _hand(yaw, np.radians(s)))}, 0.25, steps=1, correct=0)
        r.wait(0.2)
        if _eyes(ctx):  # the knob goes with the hand
            o = r.tcp_pose(hand)[1][:, 1]
            by = np.arctan2(np.cross(R0[:, 1], o) @ a, R0[:, 1] @ o)
            by += 2 * np.pi * np.round((np.radians(step) - by) / (2 * np.pi))
            ctx.world.believe_joint(ctx.tools.get(control)["sim_joint"], np.radians(ctx.world.joint_deg(control)) + by)
        r.set_gripper(hand, 0.05, 0.3)
        at = s0 + step
        r.move_hands({hand: _behind((p, _hand(yaw, np.radians(at))), 0.08)}, 0.7, steps=3)
    r.roll_hand(hand, np.radians(-at), 1.0)
    _back_off(ctx, 0.25)
    got = abs(ctx.world.joint_deg(control) - turned0)
    return SkillResult.from_checks([Check("knob_deg", abs(got - deg) < 0.1 * deg, round(got, 1), deg, "sim_state",
                                          real_robot="the hand's own roll while the grip held; weight or a look at what came out")],
                                   "knob:", {"turned_deg": round(got, 1)})


@skill(start="one hand holds the container upright; the other hand is empty",
       success="the container holds at least 90% of `ml`, the tap is shut, nothing went on the floor",
       recovery="if the tap stayed open, call set_lever(lever, 0) at once", hands="two", status="candidate", tags=("water", "fill", "tap"))
def fill_at_tap(ctx, item, tap, ml, open_deg=30.0, gap=0.014):
    """Fill a held container at a tap. From one standing spot the free hand opens the lever,
    the other holds the container's mouth under the outlet until it has `ml` in it and draws
    it back, and the free hand shuts the lever. The container is never set down."""
    r = ctx.robot
    held = ctx.memory.get("held", {})
    hand = next((h for h, it in held.items() if it == item), None)
    if hand is None or OTHER[hand] in held:
        return SkillResult(False, [Check("start_one_hand_holds", False, source="robot")], "start:hands")
    other = OTHER[hand]
    t = ctx.tools.get(tap)
    lever, outlet = t["lever"], np.array(t["outlet"], float)
    grip = item_grasp_rel(ctx, item, [hand])[hand][0][2] * UP
    under_p = outlet - UP * gap - np.array(ctx.tools.get(item)["mouth"]["pos"], float) + grip
    sh = r.shoulder(hand)

    def targets_at(way, back, near=0.0, low_by=0.0, turn=0.0):
        def fn(b):
            c, s = np.cos(b[2]), np.sin(b[2])
            S = np.array([b[0] + c * sh[0] - s * sh[1], b[1] + s * sh[0] + c * sh[1]])
            v = under_p[:2] - S
            under = (under_p, _hand(float(np.arctan2(v[1], v[0]))))
            low, up = _behind(under, back), _behind(under, back, 0.06)
            f = np.array([sh[0] + CARRY[0] - near, sh[1]])
            wait = (np.array([b[0] + c * f[0] - s * f[1], b[1] + s * f[0] + c * f[1], CARRY[1] - low_by]), _hand(b[2] + turn))
            pre, end = _behind(way[0], 0.14), _behind(way[-1], 0.14)
            n = len(way)  # the free hand comes and goes over the top, to leave the space at the tap to the other
            return {other: [_behind(way[0], 0.14, 0.24), pre] + way + [end] + [_behind(way[-1], 0.14, 0.24)] * 4, hand: [wait] * (n + 4) + [up, low, under]}
        return fn

    def options(*wait_at):
        out = []
        for yaw in _yaws(ctx, lever, next(iter(ctx.tools.get(lever)["grasp_points"])), (0, 12, -12, 25, -25)):
            way = _arc(ctx, lever, yaw, open_deg)
            out += [(other, way[0][0], yaw, targets_at(way, back, *w)) for w in wait_at for back in (0.13, 0.17)]
        return out

    skip = item_bodies(ctx, item) + item_bodies(ctx, lever)
    got = _stand(ctx, options(()), ignore=skip, tol=0.008, turns=(0, 12, -12, 25, -25, 40, -40), dists=(0.62, 0.66, 0.70, 0.58, 0.54, 0.74))
    if got[0] is None:  # a tight place: try the spots in between, and waiting with the container a little nearer, lower or turned
        got = _stand(ctx, options((0.05, 0.0), (0.0, 0.06), (0.0, 0.0, 0.3), (0.0, 0.0, -0.3)), ignore=skip, tol=0.008, turns=(0, 6, -6, 18, -18, 32, -32, 48, -48), dists=(0.60, 0.64, 0.68, 0.72, 0.56, 0.52, 0.50, 0.77))
    if got[0] is None:
        return _no_spot(got[1])
    base, targets, q, _ = got
    way, (high, pre) = targets[other][2:-5], targets[other][:2]
    wait, (up, low, under) = targets[hand][0], targets[hand][-3:]
    fail = _go(ctx, base, {hand: (q[hand][0], wait), other: (q[other][0], high)}, "to the sink")
    if fail:
        return fail
    r.set_gripper(other, 0.05, 0.3)
    r.move_hands({other: pre}, 0.9, steps=3)
    with control.section("turning the tap off"):
        _work_lever(ctx, other, way, 0.14, lever)
        r.move_hands({other: high}, 0.9, steps=3)
        opened = ctx.world.joint_deg(lever)
        r.move_hands({hand: up}, 1.0, steps=4)
        r.move_hands({hand: low}, 0.4, steps=1)
        r.move_hands({hand: under}, 0.8, steps=4)
        waited, most = 0.0, 30.0
        if _eyes(ctx):
            look, most = ctx.world.watch(item, t["flow_ml_s"]), 2.2 * ml / t["flow_ml_s"]
        while ctx.world.fluid_ml(item) < ml and waited < most and opened > 5:
            r.wait(0.1)
            waited += 0.1
            if _eyes(ctx):
                look.look() if round(waited / 0.1) % 4 == 0 else look.now()
        k = _care(ctx, item)
        r.move_hands({hand: low}, 0.8 * k, steps=4)
        r.move_hands({hand: up}, 0.4 * k, steps=2)
        r.move_hands({hand: wait}, 1.0 * k, steps=4)
        shut = _arc(ctx, lever, float(np.arctan2(way[0][1][1, 2], way[0][1][0, 2])), -ctx.world.joint_deg(lever) - 3)
        r.move_hands({other: _behind(shut[0], 0.14)}, 0.9, steps=3)
        _work_lever(ctx, other, shut, 0.14, lever)
    r.move_hands({other: high}, 0.9, steps=3)
    _back_to_carry(ctx, hand)
    left, got = ctx.world.joint_deg(lever), ctx.world.fluid_ml(item)
    checks = holding_checks(ctx, item, [hand])
    checks += [Check("filled_ml", got >= 0.9 * ml, round(got), ml, "sim_state", real_robot="load on the wrist and lift motors, or the level seen by a camera"),
               Check("tap_shut_deg", left < 3, round(left, 1), 3, "sim_state", real_robot="camera: no stream under the outlet")]
    return SkillResult.from_checks(checks, "fill:", {"ml": round(got), "seconds_under_tap": round(waited, 1), "opened_deg": round(opened, 1)})


@skill(start="the hand holds the container upright by its side; the target stands still with room around it",
       success="the target has what was asked for (or the container is empty) and nothing landed beside it",
       recovery="if some went beside it, lower `clearance`; if the container kept some, raise max_deg",
       hands="one", status="candidate", tags=("pour", "water", "food", "container"))
def pour_into(ctx, item, target, fill_to=None, max_deg=95.0, clearance=0.05, slow_deg_s=5.0, shake=True, again=False):
    """Pour from a held round container into another one by rolling the hand, beside the target
    so that the rim comes out over its middle. With fill_to (0 to 1) it stops when the
    target is that full of liquid; without, it empties the container and gives it a few
    small shakes. Works for water and for loose things such as dry food."""
    r = ctx.robot
    hand = next((h for h, it in ctx.memory.get("held", {}).items() if it == item), None)
    if hand is None:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    park_idle(ctx, hand)
    if not _find(ctx, target):
        return _unseen(target)
    if fill_to is not None and _eyes(ctx):
        ctx.world.read_level(target)
    it = ctx.tools.get(item)
    grip = item_grasp_rel(ctx, item, [hand])[hand][0][2]
    top, rad = float(it["mouth"]["pos"][2] - grip), float(it["mouth"]["radius"])
    goal, _, _ = ctx.world.container_opening(target)
    # The hand turns about its last motor's axis, which on AhaRobot's own arm runs 7 cm beside
    # the fingers, so the held container swings round it: plan with that.
    off = r.roll_axis(hand)
    # what sticks out of the hand swings past the target's rim on the way, so every 15 degrees is checked, and a little lower than it will be
    degs = [*range(0, 91, 15), *np.linspace(90, max_deg, 1 + int(np.ceil((max_deg - 90) / 15)))[1:]] if max_deg > 90 else [*range(0, 91, 15)]
    wide, wide_t = max(it["size_m"][:2]) / 2 + 0.008, max(ctx.tools.get(target)["size_m"][:2]) / 2
    aim = np.radians(max_deg if fill_to is None else 85.0)  # the tilt at which most comes out

    def swung(yaw, t):
        """How far the TCP has moved from its place at no roll, once rolled by t."""
        return _hand(yaw) @ off - _hand(yaw, t) @ off

    def lip(yaw, sgn, t):
        """From the TCP to the rim's lowest point, tilted by t towards its side."""
        s = np.cross(_dir(yaw), UP) * sgn
        return top * (np.cos(t) * UP + np.sin(t) * s) + rad * (np.cos(t) * s - np.sin(t) * UP)

    tiers = []  # lowest hand height first
    for high in (0.0, 0.04, 0.08):
        opts = []
        tiers.append(opts)
        for yaw in np.arange(12) * np.pi / 6:
            for sgn in (1, -1):
                rolled = [np.radians(x) for x in degs]
                away = swung(yaw, sgn * aim) + lip(yaw, sgn, aim) + np.cross(_dir(yaw), UP) * sgn * OVERSHOOT
                z = max([goal[2] + clearance - (swung(yaw, sgn * t) + lip(yaw, sgn, t))[2] for t in rolled if t > 0.8]
                        + [0.13 - swung(yaw, sgn * t)[2] for t in rolled])
                xy = (goal - away)[:2]
                side = np.cross(_dir(yaw), UP) * sgn
                for t in rolled:  # keep the container's bottom off the target's rim
                    foot = swung(yaw, sgn * t) - grip * (np.cos(t) * UP + np.sin(t) * side)
                    if np.hypot(*(xy + foot[:2] - goal[:2])) < wide + wide_t + 0.01:
                        z = max(z, goal[2] + 0.012 - foot[2] + wide * np.sin(t))
                p = np.r_[xy, z + high]
                if not _clear_of_others(ctx, item, target, p, grip, _dir(yaw)):
                    continue
                way = [(p + UP * 0.12, _hand(yaw))] + [(p + swung(yaw, sgn * t) - UP * (SPARE if t else 0), _hand(yaw, sgn * t)) for t in rolled]
                opts.append((hand, p, float(yaw), {hand: way}, sgn))
    for opts in tiers:
        got = _stand(ctx, [o[:4] for o in opts], ignore=item_bodies(ctx, item), tol=0.008, room=0.006, turns=(0, 20, -20, 40, -40))
        if got[0] is not None:
            break
    if got[0] is None:
        return _no_spot(got[1])
    base, targets, q, i = got
    _, p, yaw, _, sgn = opts[i]
    fail = _go(ctx, base, {hand: (q[hand][0], targets[hand][0])}, "to the target")
    if fail:
        return fail
    p = p + _shift(ctx, target)
    told = hasattr(ctx.world, "beside")  # the simulator counts what lands where
    before, beside0 = (ctx.world.amount_in(target), ctx.world.beside()) if told else (None, None)

    r.move_hands({hand: (p, _hand(yaw))}, 1.0 * _care(ctx, item), steps=3)
    with control.section("levelling what it pours from", back=True):  # in the phone app: Pause
        if fill_to is None:
            stop = np.degrees(abs(r.roll_steadily(hand, sgn * np.radians(40), lambda: False, np.radians(max_deg))))
        else:
            lead = 0.04  # stop this much early: some still runs out while the hand turns back

            def enough():
                if _eyes(ctx):
                    ctx.world.pouring(item, target)
                    return ctx.world.fullness(target) >= fill_to
                return ctx.world.fullness(target) >= fill_to - lead

            stop = np.degrees(abs(r.roll_steadily(hand, sgn * np.radians(20), enough, np.radians(45))))
            stop += np.degrees(abs(r.roll_steadily(hand, sgn * np.radians(slow_deg_s), enough, np.radians(max_deg - stop))))
            if _eyes(ctx):  # the sum is for what has run out once it stands still at this tilt
                r.wait(3.0)
        if fill_to is None and shake:
            for _ in range(3):  # wait, look, shake if some is left
                r.wait(0.6)
                if told and ctx.world.amount_in(item)["pieces"] == 0:
                    break
                for x in (-15, 15) * 2:
                    r.roll_hand(hand, sgn * np.radians(x), 0.2)
        r.roll_hand(hand, -sgn * np.radians(stop), max(0.8, stop / 80))
    r.move_hands({hand: targets[hand][0]}, 0.8, steps=3)
    _back_to_carry(ctx, hand, 0.25)
    r.wait(0.3)
    checks = holding_checks(ctx, item, [hand])
    if not told:
        by_sum = round(ctx.world.fullness(target), 2) if fill_to is not None else None
        if fill_to is not None:
            see_from(ctx, target)
            seen = ctx.world.read_level(target)
            full = round(ctx.world.fullness(target), 2)
            if full < fill_to - 0.05 and not again and ctx.world.fluid_ml(item) > 60 and all(c.passed for c in checks):  # less ran out than it reckoned
                return pour_into(ctx, item, target, fill_to, max_deg, clearance, slow_deg_s, shake, again=True)
            checks.append(Check("target_fullness", abs(full - fill_to) < 0.12, full, fill_to, "perception", f"read: {seen is not None}; by the sum of what was poured {by_sum}"))
        return SkillResult.from_checks(checks, "pour:", {"tilt_deg": round(stop), "hand_height_m": round(float(p[2]), 3), "fullness_by_sum": by_sum})
    after, beside = ctx.world.amount_in(target), ctx.world.beside()
    if fill_to is not None:
        full = ctx.world.fullness(target)
        checks.append(Check("target_fullness", abs(full - fill_to) < 0.12, round(full, 2), fill_to, "sim_state", real_robot="wrist or head camera: the water line in the bowl"))
    else:
        left = ctx.world.amount_in(item)
        checks.append(Check("container_empty", left["pieces"] == 0 and left["ml"] < 5, left, 0, "sim_state", real_robot="wrist camera looks into it"))
    miss = {k: round(beside[k] - beside0[k], 1) for k in beside}
    checks.append(Check("landed_beside", miss["ml"] < 5 and miss["pieces"] <= 2, miss, "under 5 ml, at most 2 pieces", "sim_state",
                        real_robot="head camera: the floor round the bowl"))
    return SkillResult.from_checks(checks, "pour:", {"before": before, "after": after, "tilt_deg": round(stop), "hand_height_m": round(float(p[2]), 3)})
