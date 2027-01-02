"""Candidate skills for a pull-tab can and a pedal trash can: taking a tool from a stand and hanging it
back, putting a can under the lips of a holder, getting an opener's toe under the tab and peeling the lid
off, going round the inside of a container with a spoon, setting something down at a named place, and
stepping on a trash can's pedal with the base while the hands drop things in. They use tool list fields:
`tab`, `toe`, `tip`, `inner_radius`, `seat`, `entry`, `pedal`, `location.front`."""

from contextlib import contextmanager

import numpy as np

from homebot import looking, outlines
from homebot.core import Check, SkillResult, skill
from homebot.robot import SelfContactRefused, rot_about, slerp, tcp_frame, variants
from homebot.skills.manipulation import (_tool_hand_pose, after_closing_checks, carried_bodies, drive, grasp_tcp, holding_checks,
                                         item_bodies, item_grasp_rel, park_idle)

UP = np.array([0.0, 0.0, 1.0])
FINGER_MIDDLE = -variants.FINGER_X  # m: the fingertips are not centred on the grasp point; so far off, along the hand's x
RADII = (0.38, 0.46, 0.54, 0.62, 0.70)


def _fail(why, stats=None):
    return SkillResult(False, [Check("base_pose_found", False, stats, source="robot")], why)


def _hold(ctx, hand, item):
    ctx.memory.setdefault("held", {})[hand] = item
    ctx.memory.setdefault("tool_in_hand", {})[hand] = {"item": item, "rel": item_grasp_rel(ctx, item, [hand])[hand]}


def _release(ctx, hand):
    ctx.memory.get("sag", {}).pop(hand, None)
    ctx.memory.get("held", {}).pop(hand, None)
    ctx.memory.get("tool_in_hand", {}).pop(hand, None)


def _goto(ctx, hand, way, ignore, label, facing=None):
    """Stand where the hand can do the whole way. Drives only if it can't from here. Returns a failed result or None."""
    r = ctx.robot
    p, R = r.tcp_pose(hand)
    over = lambda z: {hand: [(np.array([*way[0][0][:2], max(float(z), float(way[0][0][2]))]), way[0][1]), *way]}  # noqa: E731  the way _rise_to goes: over it first, then down
    if r.reachable_here(over(p[2]), ignore=ignore, tol=0.008, straight_in=True) is not None:
        return None
    if hand in ctx.memory.get("held", {}) and way[0][0][2] > p[2]:  # up first, so that what it holds clears the counter
        r.move_hands({hand: (np.array([p[0], p[1], way[0][0][2]]), R)}, 1.2, steps=4)
    stats = {}
    kw = dict(near=way[-1][0][:2], ignore=ignore, carried=carried_bodies(ctx), radii=RADII, tol=0.008, facing=facing)
    plan = r.plan(over(r.tcp_pose(hand)[0][2]), stats=stats, straight_in=True, **kw) or r.plan({hand: way}, stats=stats, **kw)
    if plan is None:
        ctx.note(f"{label}: no place to stand", tried={k: v for k, v in stats.items() if k != "path_why"}, why=stats.get("path_why", [])[:5])
        return _fail("no_base_pose", {k: v for k, v in stats.items() if k != "path_why"})
    return drive(ctx, plan.base, label)


def _goto_calmly(ctx, hand, way, ignore, label, front=None, turns=(0.16, 0.30), room=0.008, stiff=False, refused=(), fits=None, tol=0.005):
    """Like _goto and then on to way[0], for a tool from which something hangs or will hang: stand where the hand does
    the whole way without any joint turning fast (close to the shoulder, or at a joint's end, the hand
    swerves by a centimetre, enough to hit the stand and lose what hangs). `front`: the side
    to stand on (None: any). `turns`: limits on the joints' turning to try (rad per 2 cm). `stiff`: prefer to
    stand where the hand is close under its shoulder, for a hard pull: a stretched arm winds up and springs."""
    r = ctx.robot
    busy = hand in ctx.memory.get("held", {})
    p, R = r.tcp_pose(hand)
    x0, y0, yaw0 = r.base_pose()
    at = way[-1][0]
    a0 = 0.0 if front is None else np.arctan2(front[1], front[0])
    spots = []
    for d in (0.35, 0.42, 0.50, 0.58):
        for a in np.radians([0, 12, -12, 24, -24, 36, -36, 48, -48] if front is not None else range(0, 360, 15)):
            for t in (0.0, 0.3, -0.3):
                b = (float(at[0] + d * np.cos(a0 + a)), float(at[1] + d * np.sin(a0 + a)), float(np.angle(np.exp(1j * (a0 + a + np.pi + t)))))
                spots.append((float(np.hypot(b[0] - x0, b[1] - y0) + 0.3 * abs(np.angle(np.exp(1j * (b[2] - yaw0))))), b))
    spots.sort()
    fails = 0
    here = (x0, y0, yaw0)
    loose = busy and not ctx.memory.get("hanging", {}).get(ctx.memory["held"][hand])
    looks = [(c, b, False) for c in turns for b in ((here,) if not stiff else ()) + tuple(b for _, b in spots)]
    if loose:  # nothing hangs from it: the hand may tilt on its way there, so any arm shape will do
        looks += [(c, b, True) for c in turns for b in (here, *(b for _, b in spots))]
    asked = 0

    def fit(q):
        nonlocal asked
        asked += 1
        return fits(q)

    for turn, b, anew in looks:
        if asked > 150:
            break
        if b != here and r.keep_out is not None and r.keep_out(*b):
            continue
        if any((not anew or b == here) and np.hypot(b[0] - q[0], b[1] - q[1]) < 0.06 and abs(np.angle(np.exp(1j * (b[2] - q[2])))) < 0.2 for q in refused):
            continue
        T = rot_about(UP, b[2] - yaw0)
        poses = [(T @ (p - [x0, y0, 0]) + [b[0], b[1], 0], T @ R)] if busy and not anew else []
        z = max(float(p[2]), float(way[0][0][2]))
        poses += [(np.array([*way[0][0][:2], z]), way[0][1]), *way] if busy and not anew else list(way)
        seed = r.arm_joints(hand) if busy and not anew else None
        line = r.arm_line(hand, poses, base=b, seed=seed, ignore=ignore, tol=tol, tries=6 if fits is None else 16, joint_step=turn, self_gap=room, accept=fits and fit)
        if line is None:
            continue
        if b != here:
            fail = drive(ctx, b, label)
            if fail:
                fails += 1
                if fails > 5:
                    return fail
                continue
        if busy and not anew:
            for i in range(1, len(poses) - len(way) + 1):
                if ctx.memory.get("hanging", {}).get(ctx.memory["held"][hand]):
                    _glide_to(ctx, hand, poses[i])
                    continue
                leg = np.array([line[i - 1][-1], *line[i]])[:, 1:]  # a quick arm trails off the line that was checked
                try:
                    r.move_hands({hand: poses[i]}, max(1.5, float(np.abs(np.diff(leg, axis=0)).sum(0).max()) / 0.6), steps=max(6, len(line[i])))
                except SelfContactRefused as e:  # the arms would meet from here: try from another spot
                    if len(refused) > 2:
                        raise
                    ctx.note(f"{label}: arms too close", why=str(e))
                    return _goto_calmly(ctx, hand, way, ignore, label, front, turns, room, stiff, (*refused, r.base_pose()), fits, tol)
            # the look on arrival can show that the robot stands a centimetre off its plan, and at the end of the arm's reach the hand then stops short
            short = float(np.linalg.norm(r.commanded_tcp()[hand] - way[0][0]))
            if short > max(0.008, 2 * tol) and len(refused) < 3:
                ctx.note(f"{label}: the hand stops short", mm=round(short * 1e3))
                return _goto_calmly(ctx, hand, way, ignore, label, front, turns, room, stiff, (*refused, r.base_pose()), fits, tol)
        elif not r.swing_to_pose(hand, way[0], carried=item_bodies(ctx, ctx.memory["held"][hand]) if busy else (), joints=line[0][0]):
            continue
        return None
    if asked:  # then any will have to do
        ctx.note(f"{label}: no arm shape fits what comes next", tried=asked)
        return _goto_calmly(ctx, hand, way, ignore, label, front, turns, room, stiff, refused)
    ctx.note(f"{label}: no calm way", why=r.last_unreachable)
    return _fail("no_calm_way")


def _sag(r, hand):
    """How far the hand hangs below where its commands put it (m, as a vector up), by its own joint readings. Nearly as much as the play
    of a can on its rail, and a can pressed onto the rail sticks there."""
    r.wait(0.3)
    return UP * float(np.clip(r.commanded_tcp()[hand][2] - r.tcp_pose(hand)[0][2], 0.0, 0.004))


def _rise_to(ctx, hand, pose, seconds=1.2):
    """To a pose by way of a point straight above it (or from the hand's own height, if that is higher)."""
    r = ctx.robot
    z = max(float(r.tcp_pose(hand)[0][2]), float(pose[0][2]))
    above = (np.array([*pose[0][:2], z]), pose[1])
    far = float(np.linalg.norm(r.tcp_pose(hand)[0] - above[0])) > 0.05  # else it is there, in the shape its way was checked for
    if r.folding_arms and far and hand not in ctx.memory.get("held", {}):  # unfolding along a line can dip to the counter
        for start in ([above, pose], [pose]):
            qs = r.reachable_here({hand: start}, tol=0.01)
            if qs is not None and r.swing_to_pose(hand, start[0], joints=qs[hand][0]):
                _move(ctx, hand, pose, 0.8, 3)
                return
    try:
        _move(ctx, hand, above, seconds, 4)
    except SelfContactRefused:  # joint by joint then, which tilts what is held (tools and a shut can don't mind)
        held = ctx.memory.get("held", {}).get(hand)
        parts = item_bodies(ctx, held) if held else ()
        if ctx.memory.get("hanging", {}).get(held):
            raise
        for start in ([above, pose], [pose]):
            qs = r.reachable_here({hand: start}, ignore=parts, tol=0.01)
            if qs is not None and r.swing_to_pose(hand, start[0], carried=parts, joints=qs[hand][0]):
                break
        else:
            raise
    _move(ctx, hand, pose, 0.8, 3)


def _glide_to(ctx, hand, pose, v=0.10, turn=0.6):
    """One smooth straight move at no more than v (m/s) and turn (rad/s), without the stop at every step that
    move_hands makes: something hanging loosely from a tool starts to swing with those, and falls off."""
    r = ctx.robot
    p0, R0 = r.planned.get(hand) or r.tcp_pose(hand)
    if np.linalg.norm(p0 - r.tcp_pose(hand)[0]) > 0.004:  # the base has crept, for one while it leans on a pedal: start from where the hand is
        p0, R0 = r.tcp_pose(hand)
    p1, R1 = np.asarray(pose[0], float), np.asarray(pose[1], float)
    ang = float(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
    T = max(0.4, 1.5 * float(np.linalg.norm(p1 - p0)) / v, 1.5 * ang / turn)
    dt = 0.02
    n = int(np.ceil(T / dt))
    sag = ctx.memory.setdefault("sag", {})
    fix = np.asarray(sag.get(hand, np.zeros(3)), float)
    for k in range(1, n + 41):  # the last bit takes out what the hand still hangs lower; the next move keeps that
        t = min(1.0, k / n)
        a = t * t * (3 - 2 * t)
        if k > n:
            fix = np.clip(fix + 0.1 * (p1 - r.tcp_pose(hand)[0]), -0.01, 0.01)
        r.stream_hand(hand, (p0 + a * (p1 - p0) + fix, slerp(R0, R1, a)), dt)
    sag[hand] = fix.tolist()
    r.planned[hand] = (p1, R1)


def _move(ctx, hand, pose, seconds, steps):
    """move_hands, or slowly if something hangs from the tool in this hand."""
    if ctx.memory.get("hanging", {}).get(ctx.memory.get("held", {}).get(hand)):
        _glide_to(ctx, hand, pose)
    else:
        ctx.robot.move_hands({hand: pose}, seconds, steps=steps)


def _still_hanging(ctx, tool):
    """Check that what hung from the tool still does (nothing to check if nothing did)."""
    thing = ctx.memory.get("hanging", {}).get(tool)
    if not thing:
        return []
    return [Check(f"{thing}_still_on_{tool}", ctx.world.touching(tool, thing), source="sim_state",
                  real_robot="wrist camera; if it is gone, stop: a sharp lid lies somewhere")]


def _tip_ways(r, h, spot, R, toe, fwd, deg, base):
    """Ways for hand `h`, pointing down as R with a tool whose toe points along `toe`, to tilt over `spot` by `deg` until what
    hangs from the toe slides off. `fwd`: the way the robot faces, `base`: where it stands."""
    ways = []
    m = -1.0 if h == "left" else 1.0
    turns = (0.0, 0.45 * m, 0.35 * m, 0.55 * m)
    if r.folding_arms:  # such an arm only tilts the hand in the upright plane through its shoulder
        bx, by, w0 = base
        to_shoulder = (rot_about(UP, w0) @ np.array([*r.shoulder(h)[:2], 0.0]) + [bx, by, 0] - spot) * [1, 1, 0]
        to_shoulder /= np.linalg.norm(to_shoulder)
        turns = (float(np.arctan2(np.cross(-fwd, to_shoulder)[2], -fwd @ to_shoulder)),)
    for turn in turns:
        t = rot_about(UP, turn) @ -fwd
        steep = rot_about(UP, np.arctan2(t[1], t[0]) - np.arctan2(toe[1], toe[0])) @ R
        tilt = lambda a, steep=steep, t=t: rot_about(np.cross(t, -UP), np.radians(a)) @ steep  # noqa: E731
        s1 = spot + UP * 0.06 + t * 0.05  # the lid slides off half way through the tilt: then it drops within 5 cm of `spot`
        ways.append([(s1 + UP * 0.12, steep), (s1, tilt(deg / 3)), (s1, tilt(deg)), (s1 + UP * 0.32, tilt(deg))])
    return ways


def _fingers_front() -> float:
    """m from the base's origin to its front"""
    return variants.CHASSIS[0][1]


def _pedal_stand(ctx, container, gap=0.0):
    """Base pose `gap` in front of a trash can's pedal (below 0: leaning on it), and the way it faces."""
    q, Q = ctx.world.pose(container)
    ped = ctx.tools.get(container)["pedal"]
    end, out = q + Q @ np.array(ped["end"], float), Q @ np.array(ped["out"], float)
    at = end[:2] + out[:2] * (_fingers_front() + 0.060 + gap)
    return (float(at[0]), float(at[1]), float(np.arctan2(-out[1], -out[0]))), -out


def _can_tip(ctx, hand, item, container, R, q):
    """Whether an arm in the shape q, hand turned as R on a tool, can later tip what hangs from it into that trash can.
    Nothing can change the arm's shape on the way without tilting the hand, so this has to be right when it takes the tool."""
    r = ctx.robot
    base, fwd = _pedal_stand(ctx, container, -0.07)
    c = ctx.world.container_opening(container)[0]
    toe = ctx.world.pose(item)[1] @ np.array(ctx.tools.get(item)["toe"]["points"], float)
    ign = item_bodies(ctx, item) + item_bodies(ctx, container)
    left = np.cross(UP, fwd) * (1.0 if hand == "left" else -1.0)
    for z in (0.10, 0.20):
        for w in _tip_ways(r, hand, c + UP * z, R, toe, fwd, 90, base):
            carried = (np.array([base[0], base[1], 1.30]) + fwd * 0.28 + left * 0.20, w[0][1])
            line = [carried, (np.array([*w[0][0][:2], 1.30]), w[0][1]), *w]
            if r.arm_line(hand, line, base=base, seed=q, ignore=ign, tol=0.012, joint_step=0.7, self_gap=0.006, parked=[h for h in r.hands if h != hand]) is not None:
                return True
    return False


def _fold(ctx):
    """Fold the arms for a drive. A hand with something hanging from its tool keeps pointing down as it does
    now (folding would tip it off) and only comes in close to the robot, slowly. Returns a failed result or None."""
    r = ctx.robot
    keep = [h for h, t in ctx.memory.get("held", {}).items() if ctx.memory.get("hanging", {}).get(t)]
    r.retract(keep=keep) if keep else r.retract()
    for h in keep:
        x, y, yaw = r.base_pose()
        ahead, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        p, R = r.tcp_pose(h)
        s = 1.0 if h == "left" else -1.0
        ign = item_bodies(ctx, ctx.memory["held"][h])
        spots = [(np.array([x, y, z]) + ahead * a + left * s * b, rot_about(UP, turn) @ R)
                 for z in (max(1.30, p[2]), max(1.30, p[2]) + 0.08) for a in (0.28, 0.33, 0.38, 0.43) for b in (0.20, 0.28, 0.12, 0.36)
                 for turn in (0.0, 0.5, -0.5, 1.0, -1.0)]
        for q, Q in spots:
            up = (np.array([p[0], p[1], q[2]]), R)
            if r.reachable_here({h: [up, (q, Q)]}, ignore=ign, tol=0.01) is not None:
                _glide_to(ctx, h, up)
                _glide_to(ctx, h, (q, Q))
                break
        else:
            return _fail("no_way_to_carry_hanging_thing", {"why": getattr(r, "last_unreachable", None)})
        bad = [c for c in _still_hanging(ctx, ctx.memory["held"][h]) if not c.passed]
        if bad:
            return SkillResult.from_checks(bad, "fold:")
    return None


# ------------------------------------------------------------------------------ a stand to hang tools in
def _front(ctx, item):
    f = np.array(ctx.tools.get(item)["location"].get("front", [0, -1, 0]), float)
    return f / np.linalg.norm(f)


@skill(start="the hand is empty; the tool hangs by its flange in a stand that is open to the front",
       success="the hand holds the tool, out of the stand and at least 5 cm higher",
       recovery="look where the tool hangs and grip again", hands="one", status="candidate", tags=("tool", "pick", "stand"))
def take_tool(ctx, item, hand="left", point="handle", lift=0.010, out=0.09, up=0.08, tip_into=None):
    """Take a hanging tool from its stand: grip the handle from above, lift it off the prongs, bring it
    out to the front, then up. Works with something hanging from the tool, which would not pass
    between the prongs. `tip_into`: the trash can it will be tipped into next (throw_away), so that the arm
    takes it in a shape that can do that."""
    r = ctx.robot
    park_idle(ctx, hand)
    looking.calibrate(ctx, hand)
    f = _front(ctx, item)
    p = way = None

    def go():
        nonlocal p, way
        p, R = grasp_tcp(ctx, item, point)
        way = [(p + UP * 0.08, R), (p, R), (p + UP * lift, R), (p + UP * lift + f * out, R), (p + UP * (lift + up) + f * out, R)]
        return _goto_calmly(ctx, hand, way, item_bodies(ctx, item), "to the tool", f,
                            fits=(lambda q: _can_tip(ctx, hand, item, tip_into, R, q)) if tip_into and r.folding_arms else None)

    fail = looking.arriving(ctx, [item], go)
    if fail:
        return fail
    r.set_gripper(hand, min(r.max_opening, 0.05))
    r.move_hands({hand: way[1]}, 0.8, steps=3)
    r.close_gripper(hand)
    checks = after_closing_checks(ctx, {hand: p}, limit=0.006)
    z0 = looking.judge(ctx).pose(item)[0][2]
    ctx.memory.setdefault("held", {})[hand] = item
    _move(ctx, hand, way[2], 0.5, 2)
    _move(ctx, hand, way[3], 0.8, 3)
    _move(ctx, hand, way[4], 0.7, 3)
    ctx.memory["held"].pop(hand)
    checks += holding_checks(ctx, item, [hand]) + _still_hanging(ctx, item)
    dz = float(looking.judge(ctx).pose(item)[0][2] - z0)
    checks.append(Check("lifted_m", dz > 0.05, round(dz, 3), 0.05, "sim_state", real_robot="hand height, gripper still stalled short of closed"))
    res = SkillResult.from_checks(checks, "take_tool:")
    if res.ok:
        _hold(ctx, hand, item)
    return res


def _true_home(ctx, name, home):
    """Where the thing belongs, for judging whether it got there."""
    at = ctx.memory["env"].props.get("home", {}).get(name) if looking.seeing(ctx) else None
    return home if at is None else np.array(at, float)


@skill(start="the hand holds the tool", success="the tool hangs in its slot (within 1 cm) and the hand is empty",
       recovery="if it fell, pick it up from the counter", hands="one", status="candidate", tags=("tool", "place", "stand"))
def hang_tool(ctx, item, hand="left", lift=0.010, out=0.09):
    """Hang a held tool back in its stand, coming in from the front."""
    r = ctx.robot
    tool = ctx.memory.get("tool_in_hand", {}).get(hand)
    if tool is None or tool["item"] != item:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    park_idle(ctx, hand)
    f = _front(ctx, item)
    home = way = None

    def go():
        nonlocal home, way
        home, H = looking.home(ctx, item)
        rel = item_grasp_rel(ctx, item, [hand])[hand]
        at = lambda q: _tool_hand_pose(rel, q, H)  # noqa: E731
        way = [at(home + f * out + UP * 0.07), at(home + f * out + UP * lift), at(home + UP * lift), at(home + UP * 0.001)]
        return _goto_calmly(ctx, hand, way, item_bodies(ctx, item), "to the tool stand", f)

    stand = ctx.tools.get(item)["location"].get("on")
    at_stand = ctx.tools.get(item)["location"]["pos"]
    fail = looking.arriving(ctx, [stand] if stand else [], go, at=at_stand)
    if fail and fail.failure == "base_not_arrived" and _fold(ctx) is None:  # the arm stuck out too far for the way there
        fail = looking.arriving(ctx, [stand] if stand else [], go, at=at_stand)
    up = (way[3][0] + UP * 0.09, way[3][1])
    if fail:
        return fail
    _move(ctx, hand, way[1], 0.6, 3)
    _move(ctx, hand, way[2], 1.0, 4)
    _move(ctx, hand, way[3], 0.5, 2)
    r.set_gripper(hand, min(r.max_opening, 0.05))
    r.move_hands({hand: up}, 0.8, steps=3)
    _release(ctx, hand)
    r.wait(0.3)
    p, _ = looking.judge(ctx).pose(item)
    ctx.tools.mark_seen(item, home, place="home")
    e = float(np.linalg.norm(p - _true_home(ctx, item, home)))
    if looking.seeing(ctx):
        ctx.world.place(item, *looking.home(ctx, item))  # the slot has lined it up
    return SkillResult.from_checks([Check("home_error_m", e < 0.01, round(e, 4), 0.01, "sim_state", real_robot="head camera")] + _still_hanging(ctx, item), "hang_tool:")


# ------------------------------------------------------------------------------ setting things down
@skill(start="the hand is empty; the item stands free on a surface", success="the hand holds the item by its wall, level, 5 cm up",
       recovery="try another side", hands="one", status="candidate", tags=("dish", "pick", "place"))
def carry_dish(ctx, item, to, hand="right", lift=0.08):
    """Pinch a dish by its wall from above, carry it to a named place (`to`, a place in the tool list; it may
    be on the floor) and set it down there. The side to pinch is chosen so that both ends can be reached."""
    r = ctx.robot
    park_idle(ctx, hand)
    points = list(ctx.tools.get(item)["grasp_points"])
    ign = item_bodies(ctx, item)
    n = way = None

    def go():
        nonlocal n, way
        p, R = ctx.world.pose(item)
        b = r.base_pose()
        to_dish = np.arctan2(p[1] - b[1], p[0] - b[0])
        contents = ctx.world.contents(item) if hasattr(ctx.world, "contents") else [ctx.world.pose(b)[0] for b in ign if b != ctx.tools.get(item).get("sim_body", item)]

        def crowded(n):  # what lies in the dish near that side would be in the inner finger's way
            g = R @ np.array(ctx.tools.grasp(item, n)[0]) + p
            return sum(float(np.linalg.norm((c - g)[:2])) < 0.045 for c in contents)

        # the freest side first, then the near side: the hand's back then points at the robot
        side = lambda n: abs(np.angle(np.exp(1j * (np.arctan2(*(R @ np.array(ctx.tools.grasp(item, n)[0]))[[1, 0]]) - to_dish - np.pi))))  # noqa: E731
        for n in sorted(points, key=lambda n: (crowded(n), side(n))):
            g, G = grasp_tcp(ctx, item, n)
            for G1 in (G, G @ np.diag([-1.0, -1.0, 1.0])):
                way = [(g + UP * lift, G1), (g, G1), (g + UP * lift, G1)]
                if looking.seeing(ctx) and r.reachable_here({hand: way}, ignore=ign, tol=0.008) is not None:
                    return None
                plan = r.plan({hand: way}, near=g[:2], ignore=ign, carried=carried_bodies(ctx), radii=RADII, tol=0.008)
                if plan is not None:
                    ctx.note("carry_dish: side", side=n, things_near_each_side={k: crowded(k) for k in points})
                    return drive(ctx, plan.base, "to the dish")
        return _fail("no_base_pose:pick")

    fail = looking.arriving(ctx, [item], go)
    if fail:
        return fail
    r.set_gripper(hand, 0.03)
    _rise_to(ctx, hand, way[0])
    r.move_hands({hand: way[1]}, 0.8, steps=3)
    r.close_gripper(hand)
    r.move_hands({hand: way[2]}, 1.0, steps=4)
    checks = holding_checks(ctx, item, [hand])
    tilt = float(looking.judge(ctx).pose(item)[1][2, 2])
    checks.append(Check("level_when_lifted", tilt > 0.97, round(tilt, 3), 0.97, "sim_state", real_robot="wrist camera"))
    if not all(c.passed is not False for c in checks):
        return SkillResult.from_checks(checks, "carry_dish:")
    _hold(ctx, hand, item)
    r.retract(keep=(hand,))  # the other arm at its side makes the robot too wide for a corner
    for more in (0.30, 0.20, 0.10):  # as high as this arm can, to pass over what else stands there
        high = (way[2][0] + UP * more, r.tcp_pose(hand)[1])
        if r.reachable_here({hand: [high]}, ignore=ign, tol=0.01) is not None:
            r.move_hands({hand: high}, 1.5, steps=5)
            break
    rel = item_grasp_rel(ctx, item, [hand])[hand]
    H0 = ctx.world.pose(item)[1]
    goal = down = None

    def there():
        nonlocal goal, down
        goal = looking.home(ctx, to)[0]
        fail = None
        # the elbow first with 2 cm to spare past the robot's own base: with 8 mm it once touched it on the way
        for room, turn in [(room, t) for room in (0.02, 0.008) for t in np.radians([0, 45, -45, 90, -90, 135, -135, 180])]:
            H = rot_about(UP, turn) @ H0
            at = lambda q, H=H: _tool_hand_pose(rel, q, H)  # noqa: E731
            high = max(lift, float(ctx.world.pose(item)[0][2] - goal[2]))  # over its place first, as high as it is now
            down = [at(goal + UP * high), at(goal + UP * lift), at(goal + UP * 0.002), at(goal + UP * lift)]
            fail = _goto_calmly(ctx, hand, down, ign, "to its place", turns=(0.25,), room=room)
            if not fail or fail.failure == "base_not_arrived":
                break
        return fail

    on = ctx.tools.get(to)["location"].get("on")
    fail = looking.arriving(ctx, [on] if on else [], there, at=ctx.tools.get(to)["location"]["pos"])
    if fail:
        return fail
    r.move_hands({hand: down[1]}, max(0.6, float(down[0][0][2] - down[1][0][2]) / 0.25), steps=6)
    r.move_hands({hand: down[2]}, 1.2, steps=4)
    r.set_gripper(hand, 0.03)
    r.move_hands({hand: down[3]}, 0.8, steps=3)
    _release(ctx, hand)
    r.wait(0.3)
    looking.put_down(ctx, item, goal[2])
    q, Q = looking.judge(ctx).pose(item)
    ctx.tools.mark_seen(item, ctx.world.pose(item)[0], place=to)
    e = float(np.linalg.norm(q - _true_home(ctx, to, goal)))
    checks += [Check("place_error_m", e < 0.03, round(e, 3), 0.03, "sim_state", real_robot="head camera"),
               Check("level", Q[2, 2] > 0.99, round(float(Q[2, 2]), 3), 0.99, "sim_state", real_robot="head camera")]
    return SkillResult.from_checks(checks, "carry_dish:", {"side": n})


BRAKE, DEEPER = 3, 0.006  # steps of 0.02 s, m: right after the tab has popped
PEEK = 0.12  # m the fingertips are above a can's grasp point while the camera on that hand looks at it


@contextmanager
def _with_tab(ctx, item, tab=True):
    """While this is open, looks for the can also find which way its tab points: for a wrist camera right above it. tab=False: it is open."""
    from copy import copy

    far = ctx.world.finders[item]
    ctx.world.finders[item] = copy(far).near() if tab else copy(far).above()
    try:
        yield
    finally:
        ctx.world.finders[item] = far


def _see_tab(ctx, item, hand, point):
    """Hold the hand's camera over a can to see which way its tab points. Returns a failed result or None."""
    r = ctx.robot
    looking.calibrate(ctx, hand)
    poses = []

    def go():
        poses.clear()
        g0, G = grasp_tcp(ctx, item, point)
        x, y, _ = r.base_pose()
        back = np.array([x - g0[0], y - g0[1], 0.0])
        for a in np.radians([0, 30, -30, 60, -60, 90, -90, 180]):  # any side will do for looking
            R = tcp_frame(-UP, rot_about(UP, a) @ np.cross(UP, back / np.linalg.norm(back)))
            poses.extend((g0 + UP * h, R) for h in (PEEK, PEEK + 0.03))
        fail = None
        for pose in poses:
            if r.reachable_here({hand: [pose]}, tol=0.02) is not None:
                return None
        for pose in poses[::2]:
            plan = r.plan({hand: [pose]}, near=g0[:2], carried=carried_bodies(ctx), radii=RADII, tol=0.02)
            if plan is not None:
                return drive(ctx, plan.base, "to look at the can")
        return fail or _fail("no_base_pose:look")

    fail = looking.arriving(ctx, [item], go)
    if fail:
        return fail
    r.set_gripper(hand, min(r.max_opening, ctx.tools.get(item)["size_m"][0] + 0.03))
    with _with_tab(ctx, item):
        seen = looking.wrist(ctx, hand, item, poses, lambda p: _rise_to(ctx, hand, p))
    return None if seen else _fail("tab_not_seen")


@skill(start="the hand is empty; the item stands free; the holder is empty", success="the item sits under the holder's lips, its tab pointing away from the entry",
       recovery="slide it out and turn it", hands="one", status="candidate", tags=("fixture", "can", "pick", "place"))
def put_in_holder(ctx, item, holder, hand="right", point="top", lift=0.08):
    """Pick a can up from above and put it in a holder: down onto the rail at the holder's entry, tab turned so
    that the lid will peel towards the entry, then along the rail until it is under the lips."""
    r = ctx.robot
    park_idle(ctx, hand)
    fx = ctx.tools.get(holder)
    peel = np.array(ctx.tools.get(item)["tab"]["peels_towards"], float)
    ign = item_bodies(ctx, item)
    open_to = min(r.max_opening, ctx.tools.get(item)["size_m"][0] + 0.03)
    seat = entry = out = H = g = G1 = None

    def target():
        nonlocal seat, entry, out, H
        q, Q = ctx.world.pose(holder)
        seat, entry = q + Q @ np.array(fx["seat"], float), q + Q @ np.array(fx["entry"], float)
        out = (entry - seat) / np.linalg.norm(entry - seat)
        H = rot_about(UP, np.arctan2(out[1], out[0]) - np.arctan2(peel[1], peel[0]))

    def go():
        nonlocal g, G1
        target()
        p, R = ctx.world.pose(item)
        g0, G = grasp_tcp(ctx, item, point)
        for flip in (np.eye(3), np.diag([-1.0, -1.0, 1.0])):
            G1 = G @ flip
            g = g0 + G1[:, 0] * FINGER_MIDDLE  # so that the far finger passes between the lips
            rel = (R.T @ (g - p), R.T @ G1)
            at = lambda c, rel=rel: _tool_hand_pose(rel, c, H)  # noqa: E731
            there = [at(entry + UP * lift), at(entry + UP * 0.002), at(seat + UP * 0.001), at(seat + UP * lift)]
            if r.plan({hand: there}, near=seat[:2], ignore=ign, radii=RADII, tol=0.008) is None:
                continue
            way = [(g + UP * lift, G1), (g, G1), (g + UP * lift, G1)]
            if looking.seeing(ctx) and r.reachable_here({hand: way}, ignore=ign, tol=0.008) is not None:
                return None
            plan = r.plan({hand: way}, near=g[:2], ignore=ign, carried=carried_bodies(ctx), radii=RADII, tol=0.008)
            if plan is not None:
                return drive(ctx, plan.base, "to the can")
        return _fail("no_base_pose")

    if looking.seeing(ctx):
        fail = _see_tab(ctx, item, hand, point)
        if fail:
            return fail
    fail = looking.arriving(ctx, [item], go)
    if fail:
        return fail
    r.set_gripper(hand, open_to)
    _rise_to(ctx, hand, (g + UP * (PEEK if looking.seeing(ctx) else lift), G1))
    if looking.seeing(ctx):  # the head's look is good to some 5 mm, this one to 1
        p = ctx.world.pose(item)[0]
        with _with_tab(ctx, item):
            looking.wrist(ctx, hand, item)
        g = g + ctx.world.pose(item)[0] - p
    r.move_hands({hand: (g, G1)}, 0.8, steps=3)
    r.close_gripper(hand)
    r.move_hands({hand: (g + UP * lift, G1)}, 0.8, steps=3)
    checks = holding_checks(ctx, item, [hand])
    if not all(c.passed is not False for c in checks):
        return SkillResult.from_checks(checks, "put_in_holder:")
    _hold(ctx, hand, item)
    rel = item_grasp_rel(ctx, item, [hand])[hand]
    way = None

    def there():
        nonlocal way
        target()
        at = lambda c: _tool_hand_pose(rel, c, H)  # noqa: E731
        way = [at(entry + UP * lift), at(entry + UP * 0.004), at(entry + UP * 0.0013), at(seat + UP * 0.0013), at(seat + UP * lift)]
        return _goto_calmly(ctx, hand, way, ign, "to the holder") and _goto(ctx, hand, way, ign, "to the holder")

    fail = looking.arriving(ctx, [holder], there)
    if fail:
        return fail
    _rise_to(ctx, hand, way[0], 1.5)
    sag = _sag(r, hand)
    way = [(w + sag, W) for w, W in way]
    r.move_hands({hand: way[1]}, 0.8, steps=3)
    r.move_hands({hand: way[2]}, 0.3)
    r.move_hands({hand: way[3]}, 1.8, steps=10, correct=0)
    r.move_hands({hand: way[3]}, 0.4, correct=1)
    r.set_gripper(hand, min(r.max_opening, r.gripper_opening(hand) + 0.03))
    r.move_hands({hand: way[4]}, 0.8, steps=3)
    _release(ctx, hand)
    r.wait(0.2)
    looking.put_down(ctx, item, seat[2], seat)
    c, C = looking.judge(ctx).pose(item)
    ctx.tools.mark_seen(item, ctx.world.pose(item)[0], place=holder)
    if looking.seeing(ctx):
        q, Q = looking.judge(ctx).pose(holder)
        seat, out = q + Q @ np.array(fx["seat"], float), Q @ np.array(fx["entry"], float) - Q @ np.array(fx["seat"], float)
        out /= np.linalg.norm(out)
    e = float(np.linalg.norm(c - seat))
    turned = float(np.degrees(np.arccos(np.clip((C @ peel) @ out, -1, 1))))
    most = 6 if looking.seeing(ctx) else 4  # mm. The lips still hold it, and the next step finds the can again with the wrist camera
    checks += [Check("seat_error_mm", e < most / 1000, round(e * 1000, 1), most, "sim_state", real_robot="wrist camera"),
               Check("tab_direction_deg", turned < 12, round(turned, 1), 12, "sim_state", real_robot="wrist camera sees the tab")]
    return SkillResult.from_checks(checks, "put_in_holder:")


@skill(start="the hand is empty; the item is in the holder", success="the item stands on the rail at the entry, clear of the lips",
       recovery="push it back in and try again", hands="one", status="candidate", tags=("fixture", "can"))
def slide_from_holder(ctx, item, holder, hand="right", point="top"):
    """Slide a can out from under a holder's lips to the free end of its rail, gripped from above across the rim's ends."""
    r = ctx.robot
    park_idle(ctx, hand)
    fx = ctx.tools.get(holder)
    # open before choosing where to stand: an open finger may come up against the hand's own forearm
    r.set_gripper(hand, min(r.max_opening, ctx.tools.get(item)["size_m"][0] + 0.03))
    way = None

    def go():
        nonlocal way
        Q = ctx.world.pose(holder)[1]
        move = Q @ (np.array(fx["entry"], float) - np.array(fx["seat"], float))
        gp = np.array(ctx.tools.grasp(item, point)[0], float)
        g0, G = ctx.world.pose(item)[0] + UP * gp[2], tcp_frame(-UP, move / np.linalg.norm(move))  # square to the holder: a can is round
        for flip in (np.eye(3), np.diag([-1.0, -1.0, 1.0])):
            G1 = G @ flip
            g = g0 + G1[:, 0] * FINGER_MIDDLE
            way = [(g + UP * 0.08, G1), (g, G1), (g + move, G1), (g + move + UP * 0.08, G1)]
            fail = _goto_calmly(ctx, hand, way, item_bodies(ctx, item), "to the holder")
            if fail is None:
                break
        return fail

    fail = looking.arriving(ctx, [holder, item], go)
    if fail:
        return fail
    _rise_to(ctx, hand, way[0])
    if looking.seeing(ctx):
        p = ctx.world.pose(item)[0]
        with _with_tab(ctx, item, tab=False):
            looking.wrist(ctx, hand, item)
        way = [(w + ctx.world.pose(item)[0] - p, G) for w, G in way]
    sag = _sag(r, hand)
    r.move_hands({hand: way[1]}, 0.8, steps=3)
    r.close_gripper(hand)
    # slowly and a millimetre up: a hand that trails its commands tilts, and then presses the can onto the rail
    r.move_hands({hand: (way[2][0] + UP * 0.001 + sag, way[2][1])}, 3.5, steps=14)
    r.set_gripper(hand, min(r.max_opening, r.gripper_opening(hand) + 0.03))
    r.move_hands({hand: way[3]}, 0.8, steps=3)
    r.wait(0.2)
    q, Q = ctx.world.pose(holder)
    looking.put_down(ctx, item, float((q + Q @ np.array(fx["entry"], float))[2]))
    c, C = looking.judge(ctx).pose(item)
    q, Q = looking.judge(ctx).pose(holder)
    e = float(np.linalg.norm(c - (q + Q @ np.array(fx["entry"], float))))
    ctx.tools.mark_seen(item, ctx.world.pose(item)[0], place=holder)
    return SkillResult.from_checks([Check("on_rail_error_mm", e < 0.01 and C[2, 2] > 0.99, round(e * 1000, 1), 10, "sim_state", real_robot="wrist camera")], "slide_from_holder:")


# ------------------------------------------------------------------------------ the lid
@skill(start="the hand holds the opener, toe pointing the way the lid peels; the can is held down by a holder",
       success="the lid is off the can and hangs on the opener's toe; the can has not moved",
       recovery="if the toe slipped out before the tab popped, lower it again and retry; if the lid is partly off, stop and ask a person",
       hands="one", status="candidate", tags=("can", "open", "tool"))
def pull_tab_lid(ctx, item, tool, hand="left", speed=0.03):
    """Open a pull-tab can with a hook: lower the thin toe into the tab's ring until it stands on the lid, slide it
    under the ring's end, lift the ring round its nose until the score line pops, then peel the lid off, up and
    along, straight-armed so that the lift motor does the pulling. The lid stays on the hook."""
    r = ctx.robot
    held = ctx.memory.get("tool_in_hand", {}).get(hand)
    if held is None or held["item"] != tool:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    park_idle(ctx, hand)
    it, toe = ctx.tools.get(item), ctx.tools.get(tool)["toe"]
    L, tip = float(it["tab"]["length"]), float(-toe["pos"][2])
    inner = float(it["inner_radius"])
    was = looking.judge(ctx).pose(item)[0]
    x = H = ring = rel = side = way = None

    def measure():
        nonlocal x, H, ring, rel, side
        p, C = ctx.world.pose(item)
        x = C @ np.array(it["tab"]["peels_towards"], float)
        H = rot_about(UP, np.arctan2(x[1], x[0]) - np.arctan2(toe["points"][1], toe["points"][0]))
        ring = p + C @ np.array(it["tab"]["ring"], float)  # on the lid, under the ring's far end
        rel = item_grasp_rel(ctx, tool, [hand])[hand]
        side = np.cross(UP, x)

    def at(a, h, fix=(0, 0, 0)):  # tool axis `a` along the peel from the ring, underside of the toe `h` above the lid
        q, Q = _tool_hand_pose(rel, ring + x * a + UP * (h + tip), H)
        return q + np.asarray(fix), Q

    def toe_now():
        d = ctx.world.pose(tool)[0] - ring
        return float(d @ x), float(d[2] - tip), float(d @ side)

    ign = item_bodies(ctx, item) + item_bodies(ctx, tool)

    def go():
        nonlocal way
        measure()
        way = [at(-0.0145, 0.10), at(-0.0145, 0.0), at(-0.0045, 0.0), at(-0.0045 - L, L), at(-0.0045 - L + 1.6 * inner + 0.04, L + 2 * inner + 0.05)]
        if looking.seeing(ctx):
            way.insert(0, at(-0.0145 + 0.035, 0.10))  # from there the camera sees the whole lid past the hook
        return _goto_calmly(ctx, hand, way, ign, "to the can", stiff=r.folding_arms) and _goto(ctx, hand, way, ign, "to the can")

    fail = looking.arriving(ctx, [item], go)
    if fail:
        return fail
    _rise_to(ctx, hand, way[0], 1.5)
    if looking.seeing(ctx):
        r.wait(0.3)
        looking.in_hand(ctx, hand, tool, outlines.path(*toe["seen"], closed=False))
        with _with_tab(ctx, item):
            if not looking.wrist(ctx, hand, item):
                return _fail("tab_not_seen")
        measure()
        r.move_hands({hand: at(-0.0145, 0.10)}, 0.8, steps=3)
    dt = 0.02
    fix = np.zeros(3)
    state = {"a": -0.0145, "h": 0.10}

    def glide(a, h, v, until=None, correct=False):
        """In a straight line to (a, h) at v m/s; `correct` keeps nulling the measured error in the free air."""
        nonlocal fix
        a0, h0 = state["a"], state["h"]
        n = max(1, int(np.ceil(np.hypot(a - a0, h - h0) / v / dt)))
        for k in range(1, n + 1):
            state["a"], state["h"] = a0 + (a - a0) * k / n, h0 + (h - h0) * k / n
            r.stream_hand(hand, at(state["a"], state["h"], fix), dt)
            if correct:
                e = toe_now()
                fix = fix + np.clip(0.1 * (x * (state["a"] - e[0]) + UP * (state["h"] - e[1]) - side * e[2]), -0.002, 0.002)
            if until is not None and until():
                return True
        return False

    # Feel for the ring's hole, nearest places first. A hook a degree or two askew in the hand has its toe up to 4 mm off, along the way its
    # fingers let it turn: that is along the peel.
    spots = [(0.0, 0.0), (-0.001, 0.0), (0.0007, 0.0), (0.0, 0.001), (0.0, -0.001)] + [(k * e, 0.0) for e in (0.002, 0.003, 0.004, 0.005) for k in (1, -1)]
    spots += [(e * np.cos(b), e * np.sin(b)) for e in (0.002, 0.003) for b in np.radians((90, 270, 45, 135, 225, 315))]

    def met():  # it hangs back behind its command: it stands on something. No harder, or the push turns the hook in the hand
        return toe_now()[1] > 0.0015 and toe_now()[1] - state["h"] - fix[2] > 0.0015 - hang

    for a_in, s_in in [(-0.0145 + da, ds) for da, ds in spots]:
        glide(a_in, 0.02, 0.08, correct=True)
        for _ in range(25):  # stand still and take out what is left of the error
            r.stream_hand(hand, at(state["a"], state["h"], fix), dt)
            e = toe_now()
            fix = fix + 0.3 * (x * (state["a"] - e[0]) + UP * (state["h"] - e[1]) - side * (e[2] - s_in))
        aim = toe_now()
        hang = state["h"] + fix[2] - aim[1]  # how far the hand hangs below its command in the air
        glide(a_in, -0.0008, 0.015, until=met)  # onto the lid, lightly
        down = toe_now()  # this is where the lid is; now float just above it, or the toe sticks to it
        if down[1] < 0.0015:
            break
        ctx.note("the toe stands on the tab, not in its ring", down_mm=[round(1000 * v, 1) for v in down])
        glide(state["a"], 0.02, 0.05)
        c, C = ctx.world.pose(item)  # it may have moved a little in its holder
        ring = c + C @ np.array(it["tab"]["ring"], float)
    else:
        return _fail("no_hole_under_the_toe")
    floor = down[1]
    state["h"] = floor + 0.0004
    for k in range(60):  # hand encoders are enough for this: it is all relative to the touch
        r.stream_hand(hand, at(state["a"], state["h"], fix), dt)
        e = toe_now()
        fix = fix + 0.12 * (x * (state["a"] - e[0]) + UP * (state["h"] - e[1]) - side * e[2])
    glide(-0.0045, floor + 0.0004, 0.012, correct=True)
    hooked = toe_now()
    ctx.note("toe under the tab", aim_mm=[round(1000 * v, 1) for v in aim], down_mm=[round(1000 * v, 1) for v in down], hooked_mm=[round(1000 * v, 1) for v in hooked])
    z_under = hooked[1]
    # round the tab's nose: follow the ring from how high the toe has really come
    cmd, eased = state["h"], False
    for _ in range(int(8.0 / dt)):
        h = toe_now()[1] - z_under
        ang = np.arcsin(np.clip(h / L, 0, 1))
        cmd += speed * 0.5 * dt
        a = -0.0045 - L * (1 - np.cos(ang)) - 0.0007 + (DEEPER if eased else 0)  # the jerk can tilt the hook in the hand, its toe back out of the ring: go further in
        state["a"], state["h"] = state["a"] + float(np.clip(a - state["a"], -0.0015, 0.0015)), cmd
        r.stream_hand(hand, at(state["a"], state["h"], fix), dt)
        if not eased and ctx.world.lid(item)["popped"]:  # the pull is gone all at once: take back what the arm had wound up
            eased, up = True, toe_now()[1]
            for k in range(10):  # and brake, or the jerk tears the lid and throws it off the hook; but not for long, or the toe drops out of the ring
                cmd = up - 0.010 if k < BRAKE else up
                r.stream_hand(hand, at(state["a"], cmd, fix), dt)
        if h > 0.93 * L:
            break
    lid = ctx.world.lid(item)
    popped = lid["popped"]
    if popped:
        a0, h0 = state["a"], state["h"]
        for s in np.arange(0, 2 * inner + 0.09, speed * dt):
            state["a"], state["h"] = a0 + 0.8 * s, h0 + s
            r.stream_hand(hand, at(state["a"], state["h"], fix), dt)
            if ctx.world.lid(item)["off"] and s > 2 * inner + 0.02:
                break
    if ctx.world.lid(item)["off"]:
        if hasattr(ctx.world, "lid_moved_to"):
            ctx.world.lid_moved_to(item, tool)
        glide(state["a"], state["h"] + 0.04, 0.05)
        ctx.memory.setdefault("hanging", {})[tool] = it["sim_body"] + "_tab"
    r.wait(0.4)
    lid = ctx.world.lid(item)
    e = float(np.linalg.norm(looking.judge(ctx).pose(item)[0] - was))
    checks = [Check("tab_popped", popped, source="sim_state", real_robot="lift motor current drops; the ring stands up"),
              Check("lid_off", lid["off"], lid["attached"], 0, "sim_state", "strips still attached", real_robot="lift motor current drops to nothing; wrist camera"),
              Check("lid_on_hook", ctx.world.touching(tool, it["sim_body"] + "_tab"), source="sim_state", real_robot="wrist camera"),
              Check("can_stayed_mm", e < 0.008, round(e * 1000, 1), 8,  # half the lips' length: still held down; the next steps look where it is
                     "sim_state", real_robot="wrist camera")] + holding_checks(ctx, tool, [hand])
    if hand in ctx.memory.get("tool_in_hand", {}):
        ctx.memory["tool_in_hand"][hand]["rel"] = item_grasp_rel(ctx, tool, [hand])[hand]
    return SkillResult.from_checks(checks, "pull_tab_lid:", {"peak_pull_n": lid["peak_n"]})


@skill(start="the hand holds the spoon; the container is open and held still", success="everything in the container is loose",
       recovery="go round again, 1 mm wider", hands="one", status="candidate", tags=("scrape", "stir", "tool", "food"))
def stir_round(ctx, item, tool, hand="left", turns=1.15, gap=0.002, above_bottom=0.004, speed=0.03):
    """Take a held spoon once round the inside of a container, close to its wall and bottom, to free what sticks there."""
    r = ctx.robot
    held = ctx.memory.get("tool_in_hand", {}).get(hand)
    if held is None or held["item"] != tool:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    park_idle(ctx, hand)
    it, tip = ctx.tools.get(item), ctx.tools.get(tool)["tip"]
    c = H = rel = way = None
    top = float(it["mouth"]["pos"][2])
    rad = float(it["inner_radius"]) - float(tip["radius"]) - gap
    a0 = -np.pi / 2
    fix = np.zeros(3)

    def at(ang, h, k=1.0):
        q, Q = _tool_hand_pose(rel, c + np.array([rad * k * np.cos(ang), rad * k * np.sin(ang), h - tip["pos"][2]]), H)
        return q + fix, Q

    def measure():
        nonlocal c, H, rel, way
        c = ctx.world.pose(item)[0]
        H = rot_about(UP, np.arctan2(*ctx.world.pose(tool)[1][[1, 0], 0]))
        rel = item_grasp_rel(ctx, tool, [hand])[hand]
        # the whole round, with the spoon against the wall: where a joint nears its end, the hand cuts the corner and the spoon jams
        way = [at(a0, top + 0.06, 0), at(a0, above_bottom, 0)] + [at(a0 + t, above_bottom, 1.0 + 2.5 * gap / rad) for t in np.linspace(0, turns * 2 * np.pi, 15)]

    def go():
        measure()
        return _goto_calmly(ctx, hand, way, item_bodies(ctx, item) + item_bodies(ctx, tool), "to the can", tol=0.0015)

    fail = looking.arriving(ctx, [item], go)
    if fail:
        return fail
    _rise_to(ctx, hand, way[0], 1.5)
    if looking.seeing(ctx):
        r.wait(0.3)
        looking.in_hand(ctx, hand, tool, outlines.path(*tip["seen"], closed=False))
        with _with_tab(ctx, item, tab=False):
            looking.wrist(ctx, hand, item)
        measure()
        r.move_hands({hand: way[0]}, 0.5)
    r.wait(0.2)
    e = ctx.world.pose(tool)[0] - (c + np.array([0, 0, top + 0.06 - tip["pos"][2]]))
    fix = -e
    dt = 0.02
    z = lambda t: top + 0.06 + (above_bottom - top - 0.06) * t  # noqa: E731
    for t in np.linspace(0, 1, 60):
        r.stream_hand(hand, at(a0, z(t), 0), dt)
    for t in np.linspace(0, 1, 40):
        r.stream_hand(hand, at(a0, above_bottom, t), dt)
    a1, rounds = a0, 0
    for k in (1.0, 1.0 + 1.5 * gap / rad, 1.0 + 2.5 * gap / rad):  # closer to the wall, up to lightly against it, if some food still sticks
        n = int(turns * 2 * np.pi * rad / speed / dt)
        for i in range(n):
            r.stream_hand(hand, at(a1 + turns * 2 * np.pi * (i + 1) / n, above_bottom, k), dt)
        a1, rounds = a1 + turns * 2 * np.pi, rounds + 1
        if ctx.world.food_loose(item) > 0.99:
            break
    for t in np.linspace(1, 0, 30):
        r.stream_hand(hand, at(a1, above_bottom, t), dt)
    for t in np.linspace(1, 0, 40):
        r.stream_hand(hand, at(a1, z(t), 0), dt)
    r.move_hands({hand: at(a1, top + 0.10, 0)}, 0.6)
    loose = float(ctx.world.food_loose(item))
    return SkillResult.from_checks([Check("food_loose", loose > 0.99, round(loose, 2), 1.0, "sim_state", real_robot="wrist camera looks in; how hard the spoon was to move")]
                                   + holding_checks(ctx, tool, [hand]), "stir:", {"rounds": rounds})


# ------------------------------------------------------------------------------ the trash can
@skill(start="the hands hold what is to be thrown away; the robot's front carries the pedal wedge",
       success="the things are in the trash can, its lid is shut again, the robot has backed off",
       recovery="if the lid did not open, back off, line up with the pedal and push again; anything beside the can: stop and ask, it may be sharp",
       hands="two", status="candidate", tags=("trash", "pedal", "base"))
def throw_away(ctx, container, drop=("right",), tip=("left",), things=(), over=0.10, gap=0.06, force=120.0):
    """Drive the base's front wedge onto a trash can's pedal, keep leaning on it, and with the lid up bring the
    hands over the opening one after the other: a hand in `drop` lets go of what it holds; a hand in `tip` (pointing down,
    a tool in it with something hanging from its toe) turns level so that the thing slides off, and
    keeps the tool. Then up, and back off the pedal. `things`: bodies that should end up inside."""
    r = ctx.robot
    fwd = None

    def go(short=0.0):
        nonlocal fwd
        before, fwd = _pedal_stand(ctx, container, gap + short)
        return drive(ctx, before, "in front of the pedal")

    fail = _fold(ctx)
    if not fail and looking.seeing(ctx):  # look at it from further off first: in the wrong place there is no room to stand so close
        fail = looking.arriving(ctx, [container], lambda: go(0.30), times=1)
    fail = fail or looking.arriving(ctx, [container], go)
    if fail:
        return fail
    push = r.push_ahead(gap + 0.09, force=force, done=lambda: ctx.world.lid_open_deg(container) > 74)
    r.wait(0.4)
    opened = ctx.world.lid_open_deg(container)
    checks = [Check("lid_open_deg", opened > 60, round(opened, 1), 60, "sim_state", f"base push: {push}", real_robot="head camera")]
    if not checks[0].passed:
        r.push_ahead(0)
        r.push_ahead(-0.15)
        return SkillResult.from_checks(checks, "throw_away:", {"push": push})
    c, _, _ = ctx.world.container_opening(container)
    right = np.cross(fwd, UP)
    for h in (*drop, *tip):  # one hand at a time over the middle of the opening, the other stays folded
        ign = item_bodies(ctx, ctx.memory["held"][h]) + item_bodies(ctx, container)
        _, R = r.tcp_pose(h)
        way, shape, second = None, None, None
        # the arm shape it has now first; the empty can may tilt on its way, so that hand may take any other
        looks = [(None, a) for a in (0.0, 0.05, -0.03, 0.08)] + ([({h: s}, a) for s in r.arm_shapes(h) for a in (0.0, -0.05)] if h in drop else [])
        if r.folding_arms and h in drop:
            looks = looks[:1] + looks[4:] + looks[1:4]
        if h in tip:
            looks = [(None, a) for a in (0.0, 0.03, -0.03, 0.05)]
        looks = [(st, a, deg) for deg in ((90, 60) if h in tip else (0,)) for st, a in looks]  # the hook holds a lid until about 70 degrees
        for start, along, deg in looks:
            out = -0.08 if h == "left" else 0.08  # towards the hand's own side
            for side in (0.0, 0.04, -0.04, out) if start is None else (0.0,):
                for z in (over, over + 0.10, over + 0.20, over + 0.30):
                    spot = c + right * side + fwd * along + UP * z
                    if h in tip:
                        toe = np.array(ctx.tools.get(ctx.memory["held"][h])["toe"]["points"], float)
                        toe = R @ ctx.memory["tool_in_hand"][h]["rel"][1].T @ toe  # level while the hand points down
                        ways = _tip_ways(r, h, spot, R, toe, fwd, deg, r.base_pose())
                    else:
                        flats = [tcp_frame(fwd, right)]
                        flats.append(flats[0] @ np.diag([-1.0, -1.0, 1.0]))
                        flats.sort(key=lambda M: -np.trace(R.T @ M))
                        if abs(R[2, 2]) > 0.7:
                            flats = [R]
                            flats += [rot_about(UP, t) @ R for t in (0.6, -0.6, 1.2, -1.2)]
                        else:  # an empty can may as well be tipped in with the hand pointing down
                            flats += [rot_about(right, -t) @ f for t in (0.6, 1.1, 1.57) for f in flats[:2]]
                        if r.folding_arms and len(flats) == 8:  # pointing down, its elbow stays 4 cm clear of the base; level, it does not
                            flats = flats[-2:]
                        ways = [[(spot + UP * 0.12, f), (spot, f), (spot + UP * 0.32, f)] for f in flats]
                    for w in ways:
                        if way is not None:
                            break
                        qs = r.reachable_here({h: w}, ignore=ign, tol=0.01, start=start)
                        if qs is None or (h in drop and not r.swing_to_pose(h, w[0], carried=item_bodies(ctx, ctx.memory["held"][h]), joints=qs[h][0], look_only=True)):
                            continue  # the empty can may tilt on its way there, so that hand goes joint by joint
                        if not r.folding_arms:
                            pass
                        elif h in tip:  # it goes in straight lines from here: check the arm against the base all along them
                            p0, R0 = r.tcp_pose(h)
                            line = [(p0, R0), (np.array([*w[0][0][:2], max(float(p0[2]), float(w[0][0][2]))]), w[0][1]), *w]
                            if r.arm_line(h, line, seed=r.arm_joints(h), ignore=ign, tol=0.012, joint_step=0.7, self_gap=0.006) is None:
                                second = second or (w, qs[h][0])
                                continue
                        elif r.arm_line(h, w[:2], seed=qs[h][0], ignore=ign, tol=0.012, joint_step=0.7, self_gap=0.006) is None:
                            second = second or (w, qs[h][0])
                            continue
                        way, shape = w, qs[h][0]
                if way:
                    break
            if way:
                break
        if way is None and second:
            way, shape = second
            ctx.note("no way for the hand with room all along it", hand=h, why=getattr(r, "last_unreachable", None))
        if way is None:
            checks.append(Check("hand_reaches_over", False, [h, getattr(r, "last_unreachable", None)], source="robot"))
            break
        p0, R0 = r.tcp_pose(h)
        first = (np.array([*way[0][0][:2], max(float(p0[2]), float(way[0][0][2]))]), way[0][1])
        if h in tip:
            for pose in (first, way[0]):
                _glide_to(ctx, h, pose)
            checks += _still_hanging(ctx, ctx.memory["held"][h])
            _glide_to(ctx, h, way[1])  # from here on it may slide off: it is over the opening
            _move(ctx, h, way[2], 2.0, 8)
            for dz in (0.02, 0, 0.02, 0):  # a small shake
                r.move_hands({h: (way[2][0] + UP * dz, way[2][1])}, 0.15, correct=0)
            r.wait(0.5)
            on = lambda h=h: ctx.world.touching(ctx.memory["held"][h], ctx.memory.get("hanging", {}).get(ctx.memory["held"][h], ""))  # noqa: E731
            for dz in (0.05, 0, 0.05, 0, 0.05, 0):
                if not on():
                    break
                r.move_hands({h: (way[2][0] + UP * dz, way[2][1])}, 0.15, correct=0)
                r.wait(0.1)
            ctx.note("the toe over the opening", off_middle_mm=[round(1000 * float((ctx.world.pose(ctx.memory["held"][h])[0] + ctx.world.pose(ctx.memory["held"][h])[1] @ np.array(ctx.tools.get(ctx.memory["held"][h])["toe"]["pos"]) - c) @ v)) for v in (fwd, right)])
            if not on():
                ctx.memory.get("hanging", {}).pop(ctx.memory["held"][h], None)
        else:
            r.swing_to_pose(h, way[0], carried=item_bodies(ctx, ctx.memory["held"][h]), joints=shape)
            _move(ctx, h, way[0], 1.0, 3)
            _move(ctx, h, way[1], 1.0, 3)
            r.set_gripper(h, r.max_opening)
            _release(ctx, h)
            r.wait(0.3)
        r.raise_arm(h, 0.32)  # above the way of the lid, which falls shut as the base leaves
        if h != (*drop, *tip)[-1] and not (h in drop and r.park(h)):
            _move(ctx, h, (np.array([*p0[:2], max(float(p0[2]), float(way[-1][0][2]))]), R0), 1.5, 6)  # out of the other hand's way
    r.push_ahead(0)
    r.push_ahead(-0.20)
    r.wait(0.8)
    shut = ctx.world.lid_open_deg(container)
    got = {t: looking.judge(ctx).inside(t, container) for t in things}
    checks += [Check("things_inside", all(got.values()), got, None, "sim_state", real_robot="head camera over the open can, and at both hands afterwards"),
               Check("lid_shut_deg", shut < 5, round(shut, 1), 5, "sim_state", real_robot="head camera")]
    for h in tip:
        checks += holding_checks(ctx, ctx.memory["held"][h], [h])
        ctx.memory["tool_in_hand"][h]["rel"] = item_grasp_rel(ctx, ctx.memory["held"][h], [h])[h]
    return SkillResult.from_checks(checks, "throw_away:", {"push": push})
