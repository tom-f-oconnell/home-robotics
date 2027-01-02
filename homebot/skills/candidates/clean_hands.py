"""Candidates: wash a hand at the washing station, and put on or take off finger covers."""

import numpy as np

from homebot import looking
from homebot.core import Check, SkillResult, skill
from homebot.robot import tcp_frame, variants
from homebot.skills.manipulation import carried_bodies, drive, item_bodies, park_idle

DOWN = np.array([0, 0, -1.0])


def _frame(ctx, item):
    p, R = ctx.world.pose(item)
    return p, R


def _stand(ctx, item, hand, options, straight_in=True):
    """Drive to where the hand gets to every pose of one of `options` (lists of poses). Returns (failure, the option taken)."""
    r = ctx.robot
    p, R = _frame(ctx, item)
    front = float(np.arctan2(R[1, 1], R[0, 1]))  # its y axis points to the wall
    for poses in options:
        ok = r.reachable_here({hand: poses}, ignore=(), straight_in=False)
        if ok is not None:
            return None, poses
    for poses in options:
        plan = r.plan({hand: poses}, near=p[:2], carried=carried_bodies(ctx), heading=front, heading_tol=0.7)
        if plan is not None:
            return drive(ctx, plan.base, f"to the {item}"), poses
    return SkillResult(False, [Check("base_pose_found", False, r.last_unreachable, source="robot")], "no_base_pose"), None


@skill(start="the hand is empty; the station stands filled on the counter",
       success="the fingers went through every tub, and nothing but the fingers got wet",
       recovery="look for the station again; if a tub is in the way of a finger, stand somewhere else",
       hands="one", status="candidate", tags=("hygiene",))
def wash_hand(ctx, station: str = "wash_station", hand: str = "right", sanitize: bool = False, strokes: int = 0, soak_s: float = 30.0):
    """Wash one hand's fingers: scrub them in soapy water between brushes, rinse, optionally hold them in
    sanitizer for soak_s, and dry them on a towel. The hand points straight down, so the motor and rails stay above the water."""
    from household import wash_station as ws

    r, it = ctx.robot, ctx.tools.get(station)
    if hand in ctx.memory.get("held", {}):
        return SkillResult(False, [Check("hand_empty", False, source="robot")], "hand_not_empty")
    strokes = strokes or (14 if it["location"].get("place") == "sink" else 10)  # 10 left a finger 91% scrubbed when aimed by camera in the sink
    cells = [c for c in it["cells"] if c != "sanitizer" or sanitize]
    if sanitize and "sanitizer" not in cells:
        return SkillResult(False, [Check("has_sanitizer", False, source="robot")], "no_sanitizer")
    low, high = ws.FLOOR + ws.CLEAR + ws.TIP, ws.RIM + ws.TIP + 0.025

    def poses(sign):
        p, R = _frame(ctx, station)
        Rh = tcp_frame(DOWN, sign * R[:, 1])
        return {c: (p + R @ [ws.tub_xy(it["cells"], c), 0, high], p + R @ [ws.tub_xy(it["cells"], c), 0, low], Rh) for c in cells}

    got = {}

    def way():
        if "at_sink" not in ctx.memory:
            park_idle(ctx, hand)
        r.set_gripper(hand, 0.05)
        options = []
        for sign in (1, -1):
            P = poses(sign)
            options.append([(q, Rh) for hi, lo, Rh in P.values() for q in (hi, lo, hi)])
        if it["location"].get("place") == "sink":  # between its walls an arm can't just swing into place
            if ctx.memory.get("at_sink", hand) != hand:
                _leave(ctx)
                park_idle(ctx, hand)
            over = [[(o[0][0] + [0, 0, 0.12], o[0][1]), *o] for o in options]  # in over the sink's edge
            fail, took = _reach(ctx, station, hand, over, "to the sink")
            took = None if fail else options[next(i for i, o in enumerate(over) if o is took)]
        else:
            fail, took = _stand(ctx, station, hand, options)
        got["sign"] = None if took is None else (1 if took is options[0] else -1)
        return fail

    fail = looking.arriving(ctx, [station], way)
    if fail:
        return fail
    P = poses(got["sign"])
    err, t0 = 0.0, r.d.time
    first = True
    for c in cells:
        hi, lo, Rh = P[c]
        if first and not r.swing_to_pose(hand, (hi, Rh)):
            r.move_hands({hand: (hi, Rh)}, 2.0)
        first = False
        r.move_hands({hand: (hi, Rh)}, 0.8, steps=2, correct=1)
        r.move_hands({hand: (lo, Rh)}, 0.9, steps=3, correct=1)
        err = max(err, float(np.linalg.norm(r.tcp_pose(hand)[0] - lo)))
        if c in ("soap", "towel"):
            n = strokes if c == "soap" else max(4, strokes // 2)
            for k in range(n):  # up and down, over to one side and then the other, the fingers now wider, now narrower
                wide = k // 2 % 2 == 0
                over = (0.0, 1.0, -1.0)[k // 4 % 3] * (0.010 if wide else 0.004)  # the way they open too: with the tub 4 mm off it left 10% unscrubbed. Little when narrow: the brushes' bar stands between the fingers
                side = Rh[:, 0] * (0.011 if k % 2 else -0.011) + Rh[:, 1] * over
                r.set_gripper(hand, 0.060 if wide else 0.044, 0.2)
                r.move_hands({hand: (lo + side + [0, 0, 0.022], Rh)}, 0.45, steps=1, correct=0)
                r.move_hands({hand: (lo + side, Rh)}, 0.4, steps=1, correct=0)
        elif c == "rinse":
            for o in (0.07, 0.03, 0.07, 0.05):
                r.set_gripper(hand, o, 0.5)
            r.wait(0.5)
        else:
            r.wait(soak_s)
        r.set_gripper(hand, 0.05, 0.2)
        r.move_hands({hand: (hi, Rh)}, 0.8, steps=2, correct=0)
        if c in ("soap", "rinse", "sanitizer"):  # let it run off over its own tub
            r.wait(1.0)
    r.raise_arm(hand, 0.10)
    took = float(r.d.time - t0)
    checks = [Check("aim_mm", err < 0.008, round(1e3 * err, 1), 8, "robot", "farthest from where a tub's lowest point should have been")]
    return SkillResult.from_checks(checks, "wash:", {"seconds": round(took, 1)})


def covers_on(ctx, hand) -> bool:
    return hand in ctx.memory.get("covers", {})


def _seated(ctx, rack, hand):
    """How far (m) each cover is from where it should be on its finger. Stands in for a look with the camera on the hand."""
    t, env, side = ctx.truth, ctx.memory["env"], hand[0]  # the real hand, not where the robot believes it is
    k = env.model.site(f"{side}_tcp").id
    p, R = env.data.site_xpos[k], env.data.site_xmat[k].reshape(3, 3)
    out = {}
    for name in ctx.tools.get(rack)["covers"]:
        q, _ = t.pose(name)
        loc = R.T @ (q - p)
        loc[1] = abs(loc[1]) - abs(float(env.data.joint(f"joint_{side}7r").qpos[0]))
        out[name] = round(1e3 * float(np.linalg.norm(loc)), 1)
    return out


def _change(ctx, rack, hand, on: bool):
    """A hand turned half round doesn't fit: the tongues are on one side only."""
    r = ctx.robot
    was, r.exact_roll = r.exact_roll, True
    try:
        return _change_covers(ctx, rack, hand, on)
    finally:
        r.exact_roll = was


def _change_covers(ctx, rack, hand, on):
    from household import finger_covers as fc

    r = ctx.robot
    names = tuple(ctx.tools.get(rack)["covers"])
    ignore = (*names, *(f"{n}_tongue" for n in names), rack)
    OUT, UP = -fc.OUT, 0.11

    def poses():
        p, R = _frame(ctx, rack)
        Rh = tcp_frame(DOWN, R[:, 0])
        at = lambda h, x: (fc.hand_at(p, R, h, x), Rh)  # noqa: E731
        # covers go on till the fingertips touch their floors, 1.5 mm further down; then the flange is in the middle of the channel
        seat, over, out, far = at(-0.003 if on else -0.0015, 0), at(UP, 0), at(-0.0015, OUT), at(UP, OUT)
        return [over, seat, out, far] if on else [far, out, seat, over]

    def way():
        park_idle(ctx, hand)
        r.set_gripper(hand, fc.OPEN)
        P = poses()
        if r.reachable_here({hand: P}, ignore=ignore, tol=0.0015) is not None:
            return None
        p, R = _frame(ctx, rack)
        plan = r.plan({hand: P}, near=p[:2], ignore=ignore, carried=() if on else names, tol=0.0015, heading=float(np.arctan2(R[1, 0], R[0, 0])), heading_tol=0.7)
        if plan is None:
            return SkillResult(False, [Check("base_pose_found", False, r.last_unreachable, source="robot")], "no_base_pose")
        return drive(ctx, plan.base, "to the finger covers")

    fail = looking.arriving(ctx, [rack], way)
    if fail:
        return fail
    t0 = r.d.time
    a, b, c, e = poses()
    if not r.swing_to_pose(hand, a, carried=() if on else names):
        r.move_hands({hand: a}, 2.0)
    r.move_hands({hand: a}, 0.5, correct=2)
    if on:  # the tips are narrow and the pockets wide: go in with the fingers a little wide, so there is room on both sides
        r.set_gripper(hand, fc.OPEN + 0.014, 0.3)
        r.move_hands({hand: (b[0] + [0, 0, 0.045], b[1])}, 0.8, steps=2, correct=2)
        r.set_gripper(hand, fc.OPEN, 0.3)
    r.move_hands({hand: b}, 1.8 if on else 1.2, steps=6, correct=2)  # on: push down into the covers. off: down beside the rack
    if on:
        for k in range(3):  # aim below the seat so that the arm leans on the tongues, until the covers are on
            if max(_seated(ctx, rack, hand).values()) < 3.3:
                break
            r.move_hands({hand: (b[0] - [0, 0, 0.005 * (k + 1)], b[1])}, 0.5, correct=1)
        r.move_hands({hand: (b[0] + [0, 0, 0.0015], b[1])}, 0.3, correct=1)
    r.move_hands({hand: c}, 2.0, steps=5, correct=2)  # on: out of the channels. off: into them
    if on:
        seated = _seated(ctx, rack, hand)
    err = r.move_hands({hand: e}, 1.2, steps=3, correct=1)[hand]  # up
    return float(r.d.time - t0), (seated if on else err)


@skill(start="the hand is empty and bare; clean covers are in the rack", success="both covers sit on the fingers",
       recovery="slide back in and out again; look for the rack first", hands="one", status="candidate", tags=("hygiene",))
def put_on_covers(ctx, rack: str = "cover_rack", hand: str = "right"):
    """Slip covers over one hand's two fingers before a dirty job: push down into them and slide out of the rack."""
    res = _change(ctx, rack, hand, True)
    if isinstance(res, SkillResult):
        return res
    secs, seated = res
    checks = [Check("covers_seated_mm", max(seated.values()) < 5, seated, 5, "sim_state", real_robot="camera on the hand")]
    if checks[0].passed:
        ctx.memory.setdefault("covers", {})[hand] = rack
    return SkillResult.from_checks(checks, "covers:", {"seconds": round(secs, 1)})


@skill(start="the hand is empty and wears covers; their rack is empty", success="both covers hang in the rack and the fingers are bare",
       recovery="go in once more, 1 mm higher", hands="one", status="candidate", tags=("hygiene",))
def take_off_covers(ctx, rack: str = "cover_rack", hand: str = "right"):
    """Leave one hand's finger covers in their rack after a dirty job: slide in and lift the fingers out."""
    from household import finger_covers as fc

    res = _change(ctx, rack, hand, False)
    if isinstance(res, SkillResult):
        return res
    p, R = ctx.truth.pose(rack)
    off = {}
    for n in ctx.tools.get(rack)["covers"]:
        loc = R.T @ (ctx.truth.pose(n)[0] - p)
        loc[0] = abs(loc[0]) - fc.OPEN / 2
        off[n] = round(1e3 * float(np.linalg.norm(loc - [0, 0, fc.HEIGHT + fc.FLANGE_Z])), 1)
    checks = [Check("covers_in_rack_mm", max(off.values()) < 15, off, 15, "sim_state", real_robot="head camera")]
    checks.append(Check("hand_free_mm", res[1] < 0.01, round(1e3 * res[1], 1), 10, "robot", "the hand came up when told to"))
    if checks[0].passed and checks[1].passed:
        ctx.memory.get("covers", {}).pop(hand, None)
    return SkillResult.from_checks(checks, "covers:", {"seconds": round(res[0], 1)})


def _leave(ctx):
    """Out of the sink before the arms do anything else: hands up, then straight back. With the tap running, an arm that swings over
    the sink would go through the water."""
    r = ctx.robot
    hand = ctx.memory.pop("at_sink", None)
    if hand is None:
        return None
    r.raise_arm(hand, 0.12, speed=0.25)
    x, y, a = r.base_pose()
    return drive(ctx, (x - BACK * np.cos(a), y - BACK * np.sin(a), a), "back from the sink")


BACK = 0.30  # m


def _reach(ctx, item, hand, options, label, ignore=(), tol=0.006, **k):
    """Get `hand` to the first pose of one of `options`, standing where it reaches them all: the arm takes its shape a little way
    off, then the robot drives straight in. Returns (failure, the option taken)."""
    from homebot.skills.candidates import pouring as pr

    r = ctx.robot
    for poses in options:
        here = r.reachable_here({hand: poses}, ignore=ignore, tol=tol)
        if here is not None and r.swing_to_pose(hand, poses[0]):
            ctx.memory["at_sink"] = hand
            return None, poses
    fail = _leave(ctx)
    if fail:
        return fail, None
    for poses in options:
        plan = r.plan({hand: poses}, near=poses[0][0][:2], ignore=ignore, carried=carried_bodies(ctx), heading=_front(ctx), heading_tol=0.7, tol=tol, **k)
        if plan is None:
            continue
        q = r.reachable_from(plan.base, {hand: poses}, ignore=ignore, tol=tol, smooth=True) or r.reachable_from(plan.base, {hand: poses}, ignore=ignore, tol=tol)
        if q is None:
            continue
        fail = pr._go(ctx, plan.base, {hand: (q[hand][0], poses[0])}, label)
        if fail is None:
            ctx.memory["at_sink"] = hand
            return None, poses
    return fail or SkillResult(False, [Check(f"base_pose_for_{item}", False, r.last_unreachable, source="robot")], "no_base_pose"), None


def _front(ctx):
    R = ctx.world.pose("towel_hook")[1]
    return float(np.arctan2(R[1, 1], R[0, 1]))


def _soap(ctx, hand, bottle):
    """Press the pump once with the shut fingertips."""
    from household import sink_wash as sw

    r = ctx.robot

    def way():
        p, R = ctx.world.pose(bottle)
        top = p + [0, 0, sw.PUMP_H + 0.015]  # the TCP is 15 mm behind the tips
        opts = []
        for o in (R[:, 0], -R[:, 0], R[:, 1], -R[:, 1]):
            Rh = tcp_frame(DOWN, o)
            at = top + Rh[:, 0] * -variants.FINGER_X  # the finger's middle is a little beside the TCP
            opts.append([(at + [0, 0, 0.04], Rh), (at - [0, 0, sw.PUMP_TRAVEL], Rh), (at + [0, 0, 0.04], Rh)])
        if ctx.memory.get("at_sink", hand) != hand:
            _leave(ctx)
        park_idle(ctx, hand)
        r.set_gripper(hand, 0.0, 0.3)
        fail, way.poses = _reach(ctx, bottle, hand, opts, "to the soap", ignore=(bottle, "soap_pump"))
        return fail

    fail = looking.arriving(ctx, ["towel_hook" if "sink_insert" in ctx.tools.items else "brush_tub"], way)
    if fail:
        return fail
    up, press, _ = way.poses
    r.move_hands({hand: up}, 0.4, correct=1)
    r.move_hands({hand: press}, 0.7, steps=2, correct=1)
    r.move_hands({hand: up}, 0.5, correct=0)
    return None


def _lever(ctx, hand, lever, deg):
    """Tip the tap's lever to `deg`, standing straight in front of the sink."""
    from homebot.skills.candidates import pouring as pr

    r = ctx.robot

    def way():
        if ctx.memory.get("at_sink", hand) != hand:
            _leave(ctx)
        park_idle(ctx, hand)
        r.set_gripper(hand, 0.05, 0.3)
        front, opts = _front(ctx), []
        out = np.sign((R_ := ctx.world.pose("tap"))[1][:, 0] @ (ctx.world.pose(lever)[0] - R_[0]))  # come from the lever's own side, clear of the spout and the water
        for yaw in (40 * out, 30 * out, 50 * out, 20 * out):
            arc = pr._arc(ctx, lever, front + np.radians(yaw), deg - ctx.world.joint_deg(lever))
            opts.append([pr._behind(arc[0], 0.10), pr._behind(arc[0], 0.065), pr._behind(arc[0], 0.035), *arc, pr._behind(arc[-1], 0.10)])
        fail, way.poses = _reach(ctx, lever, hand, opts, "to the tap", ignore=(lever,), tol=0.008, radii=(0.54, 0.62, 0.68, 0.74, 0.80, 0.86))
        return fail

    fail = looking.arriving(ctx, [lever], way)
    if fail:
        return fail
    r.move_hands({hand: way.poses[0]}, 0.4, correct=1)
    r.move_hands({hand: way.poses[2]}, 0.7, steps=4, correct=2)
    r.move_hands({hand: way.poses[3]}, 0.5, steps=3, correct=1)
    r.close_gripper(hand)
    for w in way.poses[4:-1]:
        r.move_hands({hand: w}, 0.35, correct=0)
    r.move_hands({hand: way.poses[-2]}, 0.3, correct=2)
    pr._feel(ctx, lever, hand)
    r.set_gripper(hand, 0.075, 0.5)  # wide, or a finger drags the lever along on the way out
    r.move_hands({hand: way.poses[-2]}, 0.3, correct=2)
    r.move_hands({hand: pr._behind(way.poses[-2], 0.05)}, 0.7, steps=5, correct=1)
    r.move_hands({hand: way.poses[-1]}, 0.4, steps=2, correct=0)
    got = ctx.world.joint_deg(lever)
    ok = got < 3 if deg <= 0 else got > 0.6 * deg
    return None if ok else SkillResult(False, [Check("lever_deg", ok, round(got, 1), deg, "sim_state")], "lever")


def _tub(ctx, hand, tub, strokes, rinse_s):
    """Scrub between the brushes, then stay in and keep moving while the tap flushes the soap out."""
    from household import wash_station as ws

    r = ctx.robot
    low, high = ws.FLOOR + ws.CLEAR + ws.TIP, ws.RIM + ws.TIP + 0.025

    def way():
        if ctx.memory.get("at_sink", hand) != hand:
            _leave(ctx)
        park_idle(ctx, hand)
        r.set_gripper(hand, 0.05)
        p, R = ctx.world.pose(tub)
        opts = []
        for sign in (1, -1):
            Rh = tcp_frame(DOWN, sign * R[:, 1])
            lo, hi = (p + [0, 0, low], Rh), (p + [0, 0, high], Rh)
            opts.append([(hi[0] + [0, 0, 0.12], Rh), hi, lo, hi])
        away = np.sign(p[0] - ctx.world.pose("tap")[0][0] - np.array(ctx.tools.get("tap")["outlet"])[0])
        opts.sort(key=lambda o: -away * o[0][1][0, 0])  # the motor side of the hand away from the stream, if the arm can
        fail, way.poses = _reach(ctx, tub, hand, opts, "to the sink")
        return fail

    fail = looking.arriving(ctx, [tub], way)
    if fail:
        return fail
    _, hi, lo, _ = way.poses
    Rh, lo = lo[1], lo[0]
    r.move_hands({hand: hi}, 0.5, correct=1)
    r.move_hands({hand: (lo, Rh)}, 0.9, steps=3, correct=1)
    err = float(np.linalg.norm(r.tcp_pose(hand)[0] - lo))

    def stroke(k):
        side = Rh[:, 0] * (0.011 if k % 2 else -0.011)
        r.set_gripper(hand, 0.034 if k // 2 % 2 else 0.060, 0.2)
        r.move_hands({hand: (lo + side + [0, 0, 0.022], Rh)}, 0.45, steps=1, correct=0)
        r.move_hands({hand: (lo + side, Rh)}, 0.4, steps=1, correct=0)

    for k in range(strokes):
        stroke(k)
    t0, k = r.d.time, 0
    while r.d.time - t0 < rinse_s - 2.0:
        stroke(k)
        k += 1
    r.move_hands({hand: (lo, Rh)}, 0.3, correct=0)
    r.wait(2.2)
    r.set_gripper(hand, 0.05, 0.2)
    r.move_hands({hand: hi}, 0.8, steps=2, correct=0)
    r.wait(1.0)  # drip over the tub
    return err


def _towel(ctx, hand, hook, deeper=(-0.006, 0.022)):
    """Pinch the hanging towel and pull the fingers down along it. deeper: m past the towel, one pull each: first the tips, then the root. Good for 8 mm of aiming error."""
    from household import sink_wash as sw

    r = ctx.robot

    def way():
        if ctx.memory.get("at_sink", hand) != hand:
            _leave(ctx)
        park_idle(ctx, hand)
        r.set_gripper(hand, 0.10)
        p, R = ctx.world.pose(hook)
        opts = []
        for top in (-0.15, -0.19, -0.11):
            for sign in (1, -1):
                Rh = tcp_frame(R[:, 1], sign * R[:, 0])
                at = p - R[:, 1] * sw.HOOK_OUT + [0, 0, top]
                out = at - R[:, 1] * 0.13
                opts.append([(out, Rh), (at, Rh), (at - [0, 0, 0.13], Rh), (out - [0, 0, 0.13], Rh)])
        fail, way.poses = _reach(ctx, hook, hand, opts, "to the towel", ignore=[f"towel_{i}" for i in range(5)])
        return fail

    fail = looking.arriving(ctx, ["towel_hook" if "sink_insert" in ctx.tools.items else "brush_tub"], way)
    if fail:
        return fail
    out, at, low, off = way.poses
    for deep in deeper:
        at, low = ((x[0] + (at[1][:, 2] * deep), x[1]) for x in way.poses[1:3])
        r.set_gripper(hand, 0.10, 0.3)
        r.move_hands({hand: out}, 0.5, correct=1)
        r.move_hands({hand: at}, 0.7, steps=2, correct=1)
        r.close_gripper(hand)
        r.move_hands({hand: low}, 1.2, steps=4, correct=0)
        r.set_gripper(hand, 0.10, 0.3)
        r.move_hands({hand: off}, 0.5, correct=0)
    return None


@skill(start="the hands are empty; the brush tub stands in the sink with nothing in its way", success="the fingers were scrubbed with soap and rinsed clean, and the tap is shut",
       recovery="shut the tap first (set_lever to 0), then look for the tub again", hands="one or both", status="candidate", tags=("hygiene",))
def wash_at_sink(ctx, hands: str = "both", strokes: int = 14, open_deg: float = 38.0, rinse_s: float = 24.0, dry: bool = True, tap_kind: str = "lever"):
    """Wash the fingers of one or both hands in the kitchen sink: a squirt of dish soap, scrub in the brush tub, rinse in it under
    the running tap, and wipe the gripping faces on a hanging towel. Each hand gets its own squirt.
    tap_kind: lever, or sensor (a touch-free tap that runs while a hand is over the tub)."""
    r = ctx.robot
    if ctx.memory.get("held"):
        return SkillResult(False, [Check("hands_empty", False, source="robot")], "hand_not_empty")
    order = ["right", "left"] if hands == "both" else [hands]
    lever = ctx.tools.get("tap")["lever"]
    lx = ctx.world.pose(lever)[0][0] - ctx.world.pose("tap")[0][0]
    opener = "right" if lx > 0 else "left"
    if hands != "both":  # a clean hand for the lever, if it can reach
        opener = "left" if hands == "right" else "right"
    t0, times = r.d.time, {}

    def step(name, fn):
        t = r.d.time
        res = fn()
        times[name] = round(float(r.d.time - t), 1)
        return res

    def tap(deg):
        for h in (opener, opener, "left" if opener == "right" else "right"):  # once more if the lever slipped away, then the other hand
            res = _lever(ctx, h, lever, deg)
            if res is None:
                break
        return res

    errs, opened = [], tap_kind == "lever"
    fail = step("open_tap", lambda: tap(open_deg)) if opened else None
    for h in order if fail is None else ():
        fail = step(f"soap_{h}", lambda: _soap(ctx, h, "soap_bottle"))  # right before, or the tap has flushed it out again
        if fail:
            break
        got = step(f"tub_{h}", lambda: _tub(ctx, h, "brush_tub", strokes, rinse_s + (10.0 if tap_kind == "sensor" and not errs else 0.0)))  # 10 s more where the tub still has to fill
        if isinstance(got, SkillResult):
            fail = got
            break
        errs.append(got)
    if opened:
        shut = step("shut_tap", lambda: tap(-6.0))
        fail = fail or shut
    for h in order if dry and not fail else ():
        fail = fail or step(f"towel_{h}", lambda: _towel(ctx, h, "towel_hook"))
    if fail:
        fail.outputs["steps_s"] = times
        return fail
    return SkillResult.from_checks([Check("aim_mm", max(errs) < 0.008, round(1e3 * max(errs), 1), 8, "robot")], "wash:", {"seconds": round(float(r.d.time - t0), 1), "steps_s": times})


@skill(start="the hand is empty; a pump bottle of soap stands within reach", success="the pump went down once", recovery="look for the bottle again and press once more",
       hands="one", status="candidate", tags=("hygiene", "soap"))
def press_soap(ctx, hand: str = "right", bottle: str = "soap_bottle"):
    """Press a soap bottle's pump once with the shut fingertips. The soap comes out of its spout, not onto the hand."""
    t = ctx.robot.d.time
    fail = _soap(ctx, hand, bottle)
    return fail if fail else SkillResult(True, [], "", {"seconds": round(float(ctx.robot.d.time - t), 1)})


@skill(start="the hand is empty", success="the gripping faces were wiped on the towel", recovery="wait half a minute instead: the fingers dry in the air", hands="one",
       status="candidate", tags=("hygiene", "towel"))
def wipe_on_towel(ctx, hand: str = "right", towel: str = "towel_hook"):
    """Dry one hand's gripping faces on a hanging towel: pinch it and pull down, twice."""
    t = ctx.robot.d.time
    return _towel(ctx, hand, towel) or SkillResult(True, [], "", {"seconds": round(float(ctx.robot.d.time - t), 1)})
