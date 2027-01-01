"""Candidates: wash a hand at the washing station, and put on or take off finger covers."""

import numpy as np

from homebot import looking
from homebot.core import Check, SkillResult, skill
from homebot.robot import tcp_frame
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
def wash_hand(ctx, station: str = "wash_station", hand: str = "right", sanitize: bool = False, strokes: int = 10, soak_s: float = 30.0):
    """Wash one hand's fingers: scrub them in soapy water between brushes, rinse, optionally hold them in
    sanitizer for soak_s, and dry them on a towel. The hand points straight down, so the motor and rails stay above the water."""
    from household import wash_station as ws

    r, it = ctx.robot, ctx.tools.get(station)
    if hand in ctx.memory.get("held", {}):
        return SkillResult(False, [Check("hand_empty", False, source="robot")], "hand_not_empty")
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
        park_idle(ctx, hand)
        r.set_gripper(hand, 0.05)
        options = []
        for sign in (1, -1):
            P = poses(sign)
            options.append([(q, Rh) for hi, lo, Rh in P.values() for q in (hi, lo, hi)])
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
                side = Rh[:, 0] * (0.011 if k % 2 else -0.011)
                r.set_gripper(hand, 0.034 if k // 2 % 2 else 0.060, 0.2)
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
