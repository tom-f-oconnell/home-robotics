"""Playing with a cat with a wand toy. Uses the motion streaming of homebot.robot.Robot, the cat
guard (homebot/animals.py) and the house tool list; the wand can be any stick with a string."""

from __future__ import annotations

import numpy as np

from .. import control
from ..core import Check, Context, SkillResult, skill
from ..eyes import sees
from ..robot import rot_about
from .manipulation import carried_bodies, drive, keeps_roll

DT = 0.05  # s between commands
ORBIT = 0.35  # m from the shoulder to the hand; the hand swings round the shoulder so that every robot design can follow
HAND_Z = 0.84  # m: above what a standing cat reaches
HIGHER = 0.05  # m more when it goes by its cameras: the rod may have turned in the hand by more than it knows, and its tip then hangs lower
MAX_AZ = np.radians(50)
LOW, DRAG, HOP = np.radians(-24), np.radians(-17), np.radians(-7)  # rod down for slack, for dragging, up to lift the toy
UP_S = 5.3  # s of moving up with nothing pulling: 0.8 at the height where the toy leaves the floor, 4.5 from there
HOLDS = 0.45  # m from the middle of the cat to the toy: closer, it may have hold of it (0.13 to 0.29 in 17 pulls)
SEEN_FAR = 0.6  # m, if both the cat and the toy are seen just now
SWING_S = 1.6  # s a toy on a 60 cm string takes to swing there and back
CAT_REACH = 0.8  # m from the middle of a cat to a toy that it can't be holding: 0.3 to its paws, and the rest for errors in both places
TUG = 0.45  # share of a wrist motor's limit beyond its resting load that counts as the cat pulling


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _aim(base_yaw, az, el):
    a = base_yaw + az
    return np.array([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)])


class _Wand:
    """The held wand, steered by where it points: azimuth from straight ahead (left positive), elevation."""

    def __init__(self, ctx, item, hand):
        self.ctx, self.r, self.item, self.hand = ctx, ctx.robot, item, hand
        it = ctx.tools.get(item)
        self.tip_len = float(it["features"]["tip"]["pos"][2])
        self.toy = it["features"]["toy"]
        self.string = float(it["features"]["string_m"])
        self.shoulder = np.asarray(self.r.shoulder(hand), float)  # in the base's frame
        self.axis_h = None
        self.look()
        self.first_axis = self.axis_h.copy()

    def look(self):
        """Which way the rod points in the hand now (it turns between the fingers when the cat pulls).
        On the real robot: the wrist camera sees the rod."""
        _, R = self.ctx.world.pose(self.item)
        _, H = self.r.tcp_pose(self.hand)
        a = H.T @ R[:, 2]
        self.axis_h = a if self.axis_h is None else 0.7 * self.axis_h + 0.3 * a
        self.axis_h = self.axis_h / np.linalg.norm(self.axis_h)

    def turned_deg(self):
        return float(np.degrees(np.arccos(np.clip(self.axis_h @ self.first_axis, -1, 1))))

    def tip(self):
        p, R = self.ctx.world.pose(self.item)
        return p + R[:, 2] * self.tip_len

    def hand_pose(self, az, el, z, orbit=ORBIT):
        """Hand pose that makes the rod point at (az, el), the hand turned about the rod so that its
        fingers stay in the upright plane through it. Continuous from the rod straight up
        (el = 90 degrees) to pointing at the floor, which is how both robot designs get there
        without their wrists having to flip."""
        x, y, yaw = self.r.base_pose()
        a = yaw + az
        s = np.array([x, y, 0]) + rot_about([0, 0, 1], yaw) @ np.array([self.shoulder[0], self.shoulder[1], 0])
        p = s + orbit * np.array([np.cos(a), np.sin(a), 0]) + [0, 0, z]
        w, n = _aim(yaw, az, el), np.array([-np.sin(a), np.cos(a), 0.0])  # n: level, to the left
        wh = self.axis_h
        nh = np.cross(wh, [0, 0, 1.0])
        nh /= np.linalg.norm(nh)
        return p, np.c_[w, n, np.cross(w, n)] @ np.c_[wh, nh, np.cross(wh, nh)].T


def _check_rod(ctx, W, watch):
    """Turn the head to the lowered rod for a moment and work out anew how it lies in the hand. Returns by how many degrees the
    robot was wrong, or None if it can't see it."""
    from vision.aim import turn_head

    from ..wand_eyes import head_angles

    r, rod = ctx.robot, watch.on_frame
    before = ctx.world.pose(W.item)[1][:, 2]
    p, H = r.tcp_pose(W.hand)
    ahead = H @ W.first_axis
    ahead = np.array([ahead[0], ahead[1], 0]) / max(np.hypot(*ahead[:2]), 0.1)  # whichever way it has turned, it sticks out that way
    turn_head(r.ctrl, *watch._clear_of_arms(*head_angles(r.m, r.d, r.base_pose()[2], p + 0.35 * ahead)))
    rod.frames = []
    r.wait(1.0)
    if not rod.survey():
        return None
    W.axis_h = None
    W.look()
    return round(float(np.degrees(np.arccos(np.clip(before @ ctx.world.pose(W.item)[1][:, 2], -1, 1)))), 1)


def _look_at_rod(ctx, W, watch, seconds=2.4):
    """Keep the head on the raised rod for a while; the pictures taken meanwhile show how it lies in the hand."""
    from vision.aim import turn_head

    from ..wand_eyes import head_angles

    r, rod = ctx.robot, watch.on_frame
    p, _ = r.tcp_pose(W.hand)

    def aim(up):  # along the rod as it is believed to stand, which after a tug can be far from upright
        axis = ctx.world.pose(W.item)[1][:, 2]
        turn_head(r.ctrl, *watch._clear_of_arms(*head_angles(r.m, r.d, r.base_pose()[2], p + up * W.tip_len * axis)))

    for again in (False, True):
        for up in (0.6, 0.9, 0.3):  # one that leans towards the head has its tip higher up in the picture
            rod.careful = []
            aim(up)
            r.wait(0.4)
            rod.careful = []  # not those from while it turned
            r.wait(seconds)
            if rod.settle():
                return "its tip"
        if not again:  # it isn't where it is believed to be: find out roughly, then look at its tip once more
            for up in (0.4, 0.7):
                aim(up)
                r.wait(0.4)
                rod.frames = []
                r.wait(1.0)
                if rod.survey():
                    break
    # the tip is too close to the head, or hidden: then by how the rest of it lies in many pictures, as during play
    turn_head(r.ctrl, *watch._clear_of_arms(*head_angles(r.m, r.d, r.base_pose()[2], p + [0, 0, 0.3 * W.tip_len])))
    seen = rod.log["rod"]
    r.wait(seconds)
    return "the rest" if rod.log["rod"] > seen + 3 else False


def _look_held_out(ctx, W, watch, stream, az, el, z):
    """Hold the raised rod out at 45 degrees and swing it a little, with the head on it: upright it stands so close to the head that
    its tip can't be measured. The toy then hangs about 1 m up, out of the cat's reach."""
    from vision.aim import turn_head

    from ..wand_eyes import head_angles

    r, rod, G = ctx.robot, watch.on_frame, ctx.robot.guard

    def go(az1, el1, seconds):
        nonlocal az, el
        a0, e0, k, waited = az, el, 0.0, 0.0
        while k < seconds and waited < 30.0:
            W.look()
            if G is None or G.arm_speed((W.hand,)) > 0.05:
                k += DT
            else:
                waited += DT
            f = 0.5 - 0.5 * np.cos(np.pi * min(1.0, k / seconds))
            az, el = a0 + f * (az1 - a0), e0 + f * (el1 - e0)
            stream(az, el, z)

    def head():
        p, _ = r.tcp_pose(W.hand)
        turn_head(r.ctrl, *watch._clear_of_arms(*head_angles(r.m, r.d, r.base_pose()[2], p + 0.55 * W.tip_len * ctx.world.pose(W.item)[1][:, 2])))

    up = az, el
    go(0.0, np.radians(45), 2.5)
    seen = False
    for _ in range(2):
        head()
        r.wait(0.5)
        rod.frames = []
        for to in (0.3, -0.3, 0.0):
            go(to, np.radians(45), 1.2)
        seen = rod.survey() or seen
        W.axis_h = None
        W.look()
        if seen and not rod.unsure:
            break
    rod.settled = seen
    go(*up, 2.5)
    return "held out" if seen else False


def _spot(ctx, W, need=0.9):
    """Where to stand: a base pose with clear floor in the fan the toy moves in, and room round it.
    Tries a grid over the room; the nearest good one wins."""
    r, room = ctx.robot, ctx.memory.get("room")
    x0, y0, yaw0 = r.base_pose()
    if room is None:
        return (x0, y0, yaw0), None
    az = np.linspace(-MAX_AZ, MAX_AZ, 9)
    fan = np.array([(ra * np.cos(a), ra * np.sin(a)) for ra in (0.9, 1.15, 1.4, 1.65) for a in az]) + W.shoulder[:2]
    out = []
    for x in np.arange(-room.length / 2 + 0.4, room.length / 2 - 0.3, 0.15):
        for y in np.arange(-room.width / 2 + 0.4, room.width / 2 - 0.3, 0.15):
            for yaw in np.arange(-np.pi, np.pi, np.pi / 8):
                c, s = np.cos(yaw), np.sin(yaw)
                pts = np.c_[x + c * fan[:, 0] - s * fan[:, 1], y + s * fan[:, 0] + c * fan[:, 1]]
                share = float(room.free_cells(pts, 0.08, legs=False).mean())
                if share < 0.6 or r.keep_out(x, y, yaw):
                    continue
                cost = np.hypot(x - x0, y - y0) + 0.3 * abs(_wrap(yaw - yaw0)) + 8.0 * max(0.0, need - share)
                out.append((cost, share, (float(x), float(y), float(yaw))))
    out.sort(key=lambda o: o[0])
    return out, None


@skill(start="it is roughly known where the item is kept",
       success="the item was seen, and the map has it where it was seen",
       recovery="look from another place; ask where it is", status="candidate", tags=("look",))
def find_by_camera(ctx: Context, item: str, above: float = 0.0, turn_base_over_deg: float = 60.0):
    """Look for an item where it is usually kept: turn the base if it is too far to the side for the head, point
    the head at a place `above` metres over it, and take a picture. Looks a little to either side if it isn't there. Does
    nothing when the robot is told where things are."""
    if not hasattr(ctx.world, "look"):
        return SkillResult(True, [Check("told_where_it_is", None, source="sim_state")])
    from ..wand_eyes import aim_head

    r, w = ctx.robot, ctx.world
    w.marks().calibrate()
    w.marks().b.since = max(w.marks().b.since, 1.0)  # it may have been put down here: make sure of its own place first
    w.arrived()
    p0 = w.pose(item)[0]
    x0, y0, yaw0 = r.base_pose()
    tries, moved = 0, 0
    far = [(x0, y0)]  # from here, and if it can't be seen from here, from other places 1.1 to 1.9 m away from it
    far += sorted(((p0[0] + q * np.cos(a), p0[1] + q * np.sin(a)) for q in (1.2, 1.5, 1.8) for a in np.arange(-np.pi, np.pi, np.pi / 8)),
                  key=lambda c: np.hypot(c[0] - x0, c[1] - y0))
    for x, y in far:
        to = np.arctan2(p0[1] - y, p0[0] - x)
        if (x, y) != (x0, y0) or abs(_wrap(to - r.base_pose()[2])) > np.radians(turn_base_over_deg):
            ways = [to + near for near in (0.0, 0.5, -0.5, 1.0, -1.0) if r.keep_out is None or not r.keep_out(x, y, _wrap(to + near))]
            if not ways or drive(ctx, (x, y, _wrap(ways[0])), "to have a look"):
                continue
            moved += 1
        v = p0[:2] - np.array(r.base_pose()[:2])
        out = np.array([-v[1], v[0]]) / max(np.linalg.norm(v), 1e-6)
        for side in (0.0, 0.4, -0.4):
            aim_head(w, p0 + [*(side * out), above])
            tries += 1
            if w.look(item, turn=False)[item]:
                q, R = w.pose(item)
                if "pos" in ctx.tools.get(item).get("location", {}):  # so this is where it is kept
                    ctx.tools.set_location(item, q, float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
                return SkillResult(True, [Check("item_seen", True, tries, source="perception")], None, {"at": w.pose(item)[0].round(3).tolist()})
        if moved >= 3:
            break
    return SkillResult(False, [Check("item_seen", False, tries, source="perception")], "not_seen")


@skill(start="the hand holds the wand by its handle; robot.guard is a CatGuard",
       success="the robot kept its limits (base still, rod and toy speeds), ended on a catch or on the cat leaving, "
               "and holds the wand with the toy free",
       recovery="cat_took_the_toy: a person gets the wand back (never pull); cat_not_seen: look for the cat first; "
                "no_room: clear some floor or name another room",
       hands="one", status="candidate", tags=("animal", "tool", "wand"))
@keeps_roll
def play_with_wand(ctx: Context, item: str, hand: str = "right", seconds: float = 90.0, max_tip_speed: float = 1.1,
                   catches_every: int = 3, bored_after: float = 40.0, seed: int = 0):
    """Play with a cat with a wand toy held in one hand: stand still in open floor, make the toy dart
    away from it, twitch, hop and pause, let it catch the toy regularly, go slack when it holds on, and
    finish on a catch.

    The base does not move during play. The hand stays above 90 cm, the rod's tip above 50 cm and
    under max_tip_speed. The toy never moves towards the cat. A pull felt in the wrist is answered with slack;
    a pull that goes on for 6 s at the end of the slack makes the hand let go. While the cat is at the
    robot the rod is up and the hanging toy only sways, to draw it off."""
    r = ctx.robot
    if getattr(r, "guard", None) is None:
        return SkillResult(False, [Check("start_cat_guard", False, source="robot")], "start:no_cat_guard")
    if ctx.memory.get("held", {}).get(hand) != item:
        return SkillResult(False, [Check("start_holds_wand", False, source="robot")], "start:not_holding")
    rng = np.random.default_rng(seed)
    G, watch = r.guard, r.guard.watch
    W = _Wand(ctx, item, hand)
    hand_z = HAND_Z + (HIGHER if sees(ctx) else 0.0)

    # ---- to a spot with open floor, the rod upright and the arm in
    p, R = r.tcp_pose(hand)
    r.move_hands({hand: (p + [0, 0, max(0.0, 1.05 - p[2])], R)}, 1.0, steps=2)
    spots, _ = _spot(ctx, W)
    if isinstance(spots, list):
        if not spots:
            return SkillResult(False, [Check("open_floor", False, source="robot")], "no_room")
        fail = None
        for _, share, b in spots[:6]:
            for _ in range(4):  # a cat that stands in the way moves on sooner or later: the rod is up, so there is nothing to play with
                fail = drive(ctx, b, "to the open floor")
                if fail is None or "cat in the way" not in str(fail.outputs):
                    break
                r.wait(8.0)
            if fail is None:
                break
            if "clear route" not in str(fail.outputs) and "cat in the way" not in str(fail.outputs):
                return fail
        if fail is not None:
            return fail
        ctx.note("play spot", base=b, clear_share=round(share, 2))

    last = [0.0, np.pi / 2, 0.0]  # where the rod was last told to point, and how high the hand

    def stream(az, el, z, rate=1.2):
        last[:] = az, el, z
        return r.stream_hand(hand, W.hand_pose(az, el, z), DT, max_rate=rate)

    if sees(ctx) and getattr(getattr(r.guard, "watch", None), "on_frame", None) is not None:
        r.guard.watch.on_frame.settled = False
    # ---- rod down in front, slowly: straight up first, the hand in close, then down
    up_z = r.tcp_pose(hand)[0][2]
    q_goal = r.reachable_here({hand: [W.hand_pose(0.0, np.pi / 2, up_z)]}, ignore=carried_bodies(ctx), tol=0.012)
    if q_goal is None:
        return SkillResult(False, [Check("play_pose_reachable", False, getattr(r, "last_unreachable", None), source="robot")], "play_pose_unreachable")
    if not r.arm_to(hand, q_goal[hand][0]):
        return SkillResult(False, [Check("arm_path_found", False, r.last_unreachable, source="robot")], "no_arm_path")

    def rod_up():
        """If the play is ended early: the rod straight up and the arm in, as at its end. With the rod held out there is no room to drive to its holder."""
        az, el, z = last[0], last[1], float(r.tcp_pose(hand)[0][2])
        for f in np.linspace(0, 1, int(4.0 / DT)):
            f = 0.5 - 0.5 * np.cos(np.pi * f)
            stream(az * min(1.0, 2 - 2 * f), el + f * (np.pi / 2 - el), z + f * (up_z - z))

    safe = ctx.memory.setdefault("make_safe", {})
    safe["wand"] = rod_up

    def wrist():
        return {k: v for k, v in r.joint_effort().items() if k.startswith(hand) and "wrist" in k}

    worst, down = 0.0, []
    for k in range(int(3.5 / DT)):
        f = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (k + 1) / (3.0 / DT)))
        W.look()
        e = np.pi / 2 + f * (DRAG - np.pi / 2)
        worst = max(worst, stream(0.0, e, up_z + f * (hand_z - up_z)))
        if e > HOP + 0.1:
            down.append((e, wrist()))
    ctx.note("rod lowered", worst_ik_error=round(worst, 3), rod_in_hand=W.axis_h)

    # what the wrist carries with nobody pulling depends on how far down the rod points: weigh it at three angles, and for higher
    # ones on the way down
    levels, resting = [LOW, DRAG, HOP], []
    e = DRAG
    for lv in levels:
        got = []
        for k in range(int(1.2 / DT)):
            e += float(np.clip(lv - e, -0.6 * DT, 0.6 * DT))
            stream(0.0, e, hand_z)
            if k * DT > 0.8:
                got.append(wrist())
        resting.append({k: float(np.mean([g[k] for g in got])) for k in got[0]})
    for at, got in down[::-1]:
        if at > levels[-1] + 0.02:
            levels.append(at)
            resting.append(got)

    def pull():
        """How much harder a wrist motor works than the rod alone asks for, as a share of its limit."""
        return max(abs(v - float(np.interp(el, levels, [q[k] for q in resting]))) for k, v in wrist().items())

    # ---- the game
    t0 = t = 0.0
    az, el, z = 0.0, e, hand_z
    plan, until, darts, caught, slack_t, pull_t = "pause", 1.0, 0, 0, 0.0, 0.0
    az_goal, last_seen_near, end = 0.0, 0.0, None
    winding, held_t, held, confirmed, felt, visits = False, 0.0, False, False, False, 0.0
    tease_from = np.zeros(2)
    peak = {"tip_speed": 0.0, "tip_min_z": 9.0, "wrist_load": 0.0}
    tip_v, tip_prev, toy_hist = 0.0, W.tip(), []

    def from_base():
        """The hand as seen from the base."""
        (p, R), (bx, by, yaw) = r.tcp_pose(hand), r.base_pose()
        turn = rot_about([0, 0, 1], -yaw)
        return turn @ (np.asarray(p) - [bx, by, 0]), turn @ R

    hand_prev, heights = from_base(), []
    base0 = np.array(r.base_pose())
    base_true = ctx.world.b.d.xpos[ctx.world.b.m.body("base_link").id].copy() if sees(ctx) else None
    log, load, slack_load = [], 0.0, 0.0

    def go(name, secs):
        nonlocal plan, until
        plan, until = name, t + secs
        log.append((round(t, 1), name))

    def too_far_to_pull(toy):
        """The cat was seen within the last second, too far from the toy to have hold of it: what the wrist feels is then its own error."""
        return watch.xy is not None and watch.age < 1.0 and float(np.linalg.norm(np.asarray(watch.xy)[:2] - toy[:2])) > CAT_REACH \
            and float(np.linalg.norm(np.asarray(watch.xy)[:2] - W.tip()[:2])) > CAT_REACH

    hard_stop = seconds + 60.0
    checked, tugged, turns = 0.0, False, []
    with control.section("holding the string up, out of a cat's reach", lift=0.5, hands=(hand,)):
        while True:
            t += DT
            W.look()
            x, y, yaw = r.base_pose()
            s = np.array([x, y]) + (rot_about([0, 0, 1], yaw) @ [*W.shoulder[:2], 0])[:2]
            toy = ctx.world.pose(W.toy)[0]
            toy_hist = (toy_hist + [toy.copy()])[-int(0.6 / DT):]
            toy_still = float(np.linalg.norm(toy_hist[-1] - toy_hist[0])) < 0.05
            cat = watch.xy if watch.age < 3.0 else None
            toy_az = _wrap(np.arctan2(*(toy[:2] - s)[::-1]) - yaw)
            load = 0.6 * load + 0.4 * pull()
            if plan == "dead" and until - t < 0.5:
                slack_load = load  # with the string slack there is nothing to feel: whatever is left is the scale's error
            peak["wrist_load"] = max(peak["wrist_load"], load)
            if sees(ctx) and hasattr(watch, "leaves_head"):
                tugged = tugged or load > 0.8 * TUG
                lost = float(r.d.time) - ctx.world.seen.get(W.toy, -1e9) > 3.0 or watch.on_frame.misfits >= 5
                if t - checked > 6.0 and not held and (lost or t - checked > 20.0 or (tugged and load < 0.5 * TUG)):
                    # a tug may have turned the rod in the hand, which the head doesn't see while it follows the cat
                    turned = watch.leaves_head(lambda: _check_rod(ctx, W, watch))
                    turns.append((round(t, 1), turned))
                    t += 1.8
                    until += 1.8
                    checked, tugged, tip_prev, hand_prev = t, False, W.tip(), from_base()
                    if turned is None or watch.on_frame.unsure:
                        checked -= 12.0  # look again in 8 s, when the hand is somewhere else
                    continue
            near = cat is not None and float(np.linalg.norm(cat - toy[:2])) < 0.36
            if hasattr(ctx.world, "seen") and float(r.d.time) - ctx.world.seen.get(W.toy, -1e9) > 0.5:
                near = toy_still = False  # by camera and out of sight, its place is a guess, and a guess hangs still
            if cat is not None and float(np.linalg.norm(cat - toy[:2])) < 1.5:
                last_seen_near = t
            # has the cat got the toy? it is at the cat and has stopped following the rod
            if near and (toy_still or load > TUG) and plan not in ("dart",):
                held_t += DT
            elif near and load > TUG:
                held_t += DT
            else:
                held_t = 0.0
            if not held and held_t > 0.4:
                held, confirmed, darts, felt = True, False, 0, False
                go("dead", rng.uniform(2.0, 4.0))
            if held and not felt and load > 0.6 * TUG:  # something pulls on the string: a catch, not just a cat beside the toy
                felt, caught = True, caught + 1
            if held and plan == "tease":
                toy_moved = float(np.linalg.norm(toy[:2] - tease_from))
                if toy_moved > 0.10 and load - slack_load < 0.5 * TUG:  # it came along: the cat has let go
                    held, held_t = False, 0.0
                    go("pause", 0.2)
                elif t > until - 0.1 and load - slack_load < 0.4 * TUG:  # nothing pulls back: it is not held, the string was only slack
                    held, held_t = False, 0.0
                    go("pause", 0.2)
                elif t > until - 0.1 and not confirmed:
                    confirmed = True
                    if not felt:
                        felt, caught = True, caught + 1
            if held and not near:
                held = False
            # ending
            if end is None and t > hard_stop:
                end = "time_up"
            if t > seconds and not winding and end is None:
                winding = True  # slower and slower until it is caught once more
            if winding and held and (confirmed or felt) and plan == "dead" and end is None:
                end = "ended_on_a_catch"
            if end is None and t - last_seen_near > bored_after:
                end = "cat_lost_interest" if cat is not None else "cat_not_seen"
            # the cat pulls: give slack; if it goes on, let go
            if load > TUG and not too_far_to_pull(toy):
                pull_t += DT
            else:
                pull_t = max(0.0, pull_t - 2 * DT)
            if pull_t > 6.0:
                r.set_gripper(hand, 0.06, 0.4)
                ctx.memory.get("held", {}).pop(hand, None)
                ctx.memory.get("tool_in_hand", {}).pop(hand, None)
                end = "cat_took_the_toy"
                break
            if end is not None and not held:
                break
            if end is not None and t > hard_stop + 60:
                break
            visiting = cat is not None and r.base_gap(cat) < 0.45 and not held
            if visiting:
                visits += DT
            # what the toy does next
            if t > until and (end is None or held):
                if held:
                    if plan == "dead":
                        go("tease", 2.0)
                        tease_from = toy[:2].copy()
                        az_goal = toy_az + (0.8 if toy_az < 0 else -0.8)
                    else:
                        go("dead", rng.uniform(0.8, 1.6))
                elif plan == "dart" or plan == "hop":
                    # after enough chases the toy "gets tired" where the cat can have it
                    go("tired", rng.uniform(2.5, 4.0)) if darts % catches_every == 0 or winding else go("pause", rng.uniform(0.4, 1.2))
                else:
                    cat_az = None if cat is None else _wrap(np.arctan2(*(cat - s)[::-1]) - yaw)
                    side = 1.0 if cat_az is None else np.sign(toy_az - cat_az) or 1.0  # the way that leads off from the cat
                    room_left = MAX_AZ - side * az
                    far = rng.uniform(0.45, 0.95) * (0.6 if winding else 1.0)
                    if room_left < 0.3:
                        # at the end of the fan with the cat behind it: lift the toy over, high, rather than drag it at the cat
                        go("hop", 1.6)
                        az_goal = float(np.clip(az - side * rng.uniform(0.7, 1.1), -MAX_AZ, MAX_AZ))
                        darts += 1
                    elif rng.random() < 0.3 and cat is not None and not near:
                        go("twitch", rng.uniform(1.0, 2.5))
                        az_goal = az
                    else:
                        go("dart", 0.9)
                        az_goal = float(np.clip(az + side * min(far, room_left), -MAX_AZ, MAX_AZ))
                        darts += 1
            # commands for this tick
            reach = ORBIT + np.cos(el) * (W.tip_len - 0.12)
            top = max_tip_speed / reach * (0.6 if winding else 1.0)
            w_az, w_el, w_z, tease_el = az, DRAG, hand_z, None
            if load > TUG or plan == "dead" or held:
                w_az = float(np.clip(toy_az, -MAX_AZ, MAX_AZ))  # rod over the toy, tip low: as much slack as there is
                w_el, top = LOW, 0.5
                if plan == "tease" and load < TUG:  # a small pull sideways: does it come along? Gently, or the wrist feels its own starts and stops
                    w_az, w_el, top, tease_el = float(np.clip(az_goal, -MAX_AZ, MAX_AZ)), DRAG, 0.4, 0.2
            elif plan == "dart":
                w_az = az_goal
            elif plan == "twitch":
                w_az = az_goal + 0.12 * np.sin(2 * np.pi * 1.0 * t)
            elif plan == "hop":
                w_el, w_z = HOP, hand_z + 0.08  # the toy leaves the floor, then crosses
                if el > HOP - 0.05:
                    w_az = az_goal
                top *= 0.8
            elif plan == "tired":
                w_az, top = az_goal + 0.08 * np.sin(2 * np.pi * 0.6 * t), 0.4
            el_top = 0.9 if tease_el is None else tease_el
            if visiting:  # at the robot, so it can be under the rod in no time: no darting over its head.
                # Rod up slowly, unless the cat is right there, and the hanging toy sways to draw it off
                along = tip_prev[:2] - s
                f = float(np.clip((cat - s) @ along / max(along @ along, 1e-6), 0, 1))
                beside = float(np.linalg.norm(cat - s - f * along))
                if plan != "visited":
                    go("visited", 0.0)
                    az_goal = az
                until, top = t + 0.3, 0.6
                w_az = az_goal + (0.15 if beside > 0.35 else 0.06) * np.sin(2 * np.pi * 0.6 * t)
                w_el, w_z, el_top = (el if beside < 0.15 else HOP), z, 0.25
            az += float(np.clip(w_az - az, -top * DT, top * DT))
            el += float(np.clip(w_el - el, -el_top * DT, el_top * DT))
            z += float(np.clip(w_z - z, -0.25 * DT, 0.25 * DT))
            stream(az, el, z, rate=max(1.4, 1.3 * top))
            tip, hand_now = W.tip(), from_base()
            if sees(ctx):  # a better look at the rod, or at the furniture, moves the tip it believes in, which is no motion: only the hand's
                p1, R1 = hand_now  # own counts, seen from the base, which stands still
                b = r.base_pose()
                t1 = rot_about([0, 0, 1], -b[2]) @ (tip - [b[0], b[1], 0])
                tip_prev = hand_prev[0] + hand_prev[1] @ R1.T @ (t1 - p1)
                tip_v = 0.5 * tip_v + 0.5 * float(np.linalg.norm(t1 - tip_prev)) / DT
            else:
                tip_v = 0.5 * tip_v + 0.5 * float(np.linalg.norm(tip - tip_prev)) / DT
            tip_prev, hand_prev = tip, hand_now
            heights = (heights + [float(tip[2])])[-(int(0.5 / DT) if sees(ctx) else 1):]
            peak["tip_speed"] = max(peak["tip_speed"], tip_v)
            peak["tip_min_z"] = min(peak["tip_min_z"], float(np.median(heights)))
    base_moved = float(np.linalg.norm(np.array(r.base_pose())[:2] - base0[:2]))
    shoved = None
    if sees(ctx):  # for scoring only: whether the base really moved, or the robot only changed its mind about where it stands
        b = ctx.world.b
        shoved = round(float(np.linalg.norm(b.d.xpos[b.m.body("base_link").id][:2] - base_true[:2])), 3)
    out = {"base_really_moved_m": shoved, "ended": end, "played_s": round(t, 1), "catches_counted": caught, "wand_turned_in_hand_deg": round(W.turned_deg(), 1),
           "cat_at_the_robot_s": round(visits, 1), "log": log, "guard": dict(G.log), "rod_checks_deg": turns}
    if end == "cat_took_the_toy":
        safe.pop("wand", None)
        return SkillResult(False, [Check("wand_still_held", False, source="robot", detail="a person has to get the wand and its string back from the cat now")],
                           "cat_took_the_toy", out)

    # ---- first only so far that the toy leaves the floor. A cat that still has it is felt there, and gets slack again: a rod
    # raised against its pull bends, and once snapped up at 10 m/s when the cat let go
    k = free = back = 0.0
    az0 = None
    tries, hung, pulls, not_cat, swing, hung_free = 0, 0, [], 0, None, 0

    def by_guess():
        return hasattr(ctx.world, "seen") and float(r.d.time) - ctx.world.seen.get(W.toy, -1e9) > 0.5

    def cat_to(toy):
        """m from the cat to the toy, or None if it hasn't been seen within the last second."""
        return float(np.linalg.norm(np.asarray(watch.xy)[:2] - toy[:2])) if watch.xy is not None and watch.age < 1.0 else None

    looked, over = -9.0, 0.0
    while free < UP_S and k < (100.0 if free > 0 else 90.0):  # once it is on its way up, let it finish
        k += DT
        if sees(ctx) and hasattr(watch, "leaves_head") and 0 < back < 1.0 and k - looked > 6.0 and (watch.on_frame.misfits >= 5 or tries > 1):
            # a rod that has turned in the hand weighs on the wrist like a pull: with the string slack, see how it lies
            turns.append(("lift", round(k, 1), watch.leaves_head(lambda: _check_rod(ctx, W, watch))))
            looked, k = k + 1.8, k + 1.8
        W.look()
        load = 0.6 * load + 0.4 * pull()
        x, y, yaw = r.base_pose()
        s = np.array([x, y]) + (rot_about([0, 0, 1], yaw) @ [*W.shoulder[:2], 0])[:2]
        toy = ctx.world.pose(W.toy)[0]
        tip = W.tip()  # a toy that hangs straight down clear of the floor is free, whatever the wrist says: its scale is off once the rod has turned
        hangs = toy[2] > 0.08 and float(np.linalg.norm(tip[:2] - toy[:2])) < 0.15 and not by_guess()
        if swing is not None:  # the rod holds still: does the toy swing about the point right under its tip? Held by a cat or by furniture, it stays to one side
            swing.append((*(toy - tip)[:2], toy[2], not by_guess()))
            if len(swing) * DT < SWING_S and load < 1.5 * TUG:
                stream(az, el, z)
                continue
            w = np.array([q[:3] for q in swing if q[3]])
            swing = None
            if load < 1.5 * TUG and len(w) * DT > 0.6 * SWING_S and np.hypot(*w[:, :2].mean(0)) < 0.10 and w[:, 2].mean() > 0.08:
                slack_load, hung_free = load, hung_free + 1  # nothing pulls: it is the wrist's scale that is off
                stream(az, el, z)
                continue
            asked = True
        else:
            asked = False
        if back <= 0 and load - slack_load > 0.5 * TUG and not hangs:
            pulls.append((round(k, 1), round(load - slack_load, 2), toy.round(2).tolist()))
            same = pulls[-3:-1]
            away = cat_to(toy)
            if load < 1.5 * TUG and (too_far_to_pull(toy) or (away is not None and away > SEEN_FAR and not by_guess())):
                slack_load, not_cat = load, not_cat + 1
            elif load < 1.5 * TUG and not asked and toy[2] > 0.08 and not by_guess() and (away is None or away > HOLDS):
                pulls.pop()
                swing = []
            elif len(same) == 2 and not by_guess() and all(np.linalg.norm(toy - q[2]) < 0.03 and abs(load - slack_load - q[1]) < 0.06 for q in same):
                # a cat doesn't pull three times just as hard with the toy in just the same place: it is the scale that is off
                slack_load = load
                out["scale_was_off"] = float(pulls[-1][1])
            else:
                back, tries = 2.5, tries + 1
                hung += away is None or away >= HOLDS
        if back > 0:
            back -= DT
            over = float(np.clip(_wrap(np.arctan2(*(toy[:2] - s)[::-1]) - yaw), -MAX_AZ, MAX_AZ))
            az += float(np.clip(over - az, -0.5 * DT, 0.5 * DT))
            if 0 < back < 0.5:
                slack_load = load
        if back > 0:
            free, az0 = 0.0, None
        elif el > HOP - 0.02 and G.arm_speed((hand,)) > 0.05:  # only while the cat leaves the arm room to move
            free += DT
        # with no cat at the toy it hangs on furniture instead (it came up under the edge of a table 15 times): after two such tries,
        # go up from further and further to the other side. Not with the cat at it: dragged along the floor, the toy is chased again
        up_az = None if hung < 2 or back > 0 else float(np.clip(over - np.copysign(0.45 * (hung // 2), over), -MAX_AZ, MAX_AZ))
        if up_az is not None and 0 < free <= 0.8 and abs(az - up_az) > 0.03:
            az += float(np.clip(up_az - az, -0.5 * DT, 0.5 * DT))
            free = min(free, 0.7)
        if free > 0.8:  # all the way up, slowly, so that the toy is out of reach, and sideways only when it is high. The cat may still catch it on the way
            az0 = az if az0 is None else az0
            f = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (free - 0.8) / 4.0))
            az, el, z = az0 * min(1.0, 2 - 2 * f), HOP + f * (np.pi / 2 - HOP), hand_z + 0.1 * f
        else:
            fast = 0.6 if back > 0 and el > HOP else 0.25
            el += float(np.clip((LOW if back > 0 else HOP) - el, -fast * DT, fast * DT))
            z += float(np.clip(hand_z - z, -0.25 * DT, 0.25 * DT))
        stream(az, el, z)
    out["toy_pulled_back"], out["of_those_no_cat_at_the_toy"] = tries, hung
    out["pulls_with_the_cat_far_off"], out["pulls_while_it_hung_free"] = not_cat, hung_free
    log.append(("pulls", pulls[:12]))
    if free < UP_S and tries and not too_far_to_pull(ctx.world.pose(W.toy)[0]):  # it won't give it back: as when it pulls for long
        r.set_gripper(hand, 0.06, 0.4)
        ctx.memory.get("held", {}).pop(hand, None)
        ctx.memory.get("tool_in_hand", {}).pop(hand, None)
        safe.pop("wand", None)
        return SkillResult(False, [Check("wand_still_held", False, source="robot", detail="a person has to get the wand and its string back from the cat now")],
                           "cat_took_the_toy", out)

    if sees(ctx) and hasattr(watch, "leaves_head"):  # the pull may have turned it in the hand, which its way back has to allow for
        before = W.ctx.world.pose(item)[1][:, 2]
        out["rod_looked_at"] = watch.leaves_head(lambda: _look_held_out(ctx, W, watch, stream, az, el, z))
        # if the wand then meets something on its way into the cup (put_back_tool), look again there, before the next try
        ctx.memory.setdefault("look_at_held", {})[item] = lambda: watch.leaves_head(lambda: _look_at_rod(ctx, W, watch))
        out["rod_was_off_deg"] = round(float(np.degrees(np.arccos(np.clip(before @ ctx.world.pose(item)[1][:, 2], -1, 1)))), 1)
        W.axis_h = None
        W.look()
    tool = ctx.memory["tool_in_hand"][hand]
    from .manipulation import item_grasp_rel
    tool["rel"] = item_grasp_rel(ctx, item, [hand])[hand]  # it may have turned in the fingers
    ctx.memory["wand_ready"] = True
    checks = [Check("base_stood_still_m", base_moved < 0.05, round(base_moved, 3), 0.05, "robot"),
              Check("tip_speed_max", peak["tip_speed"] < 1.7 * max_tip_speed, round(peak["tip_speed"], 2), round(1.7 * max_tip_speed, 2), "robot",
                    "fastest the rod's tip moved (m/s), its own swinging included"),
              Check("tip_min_height", peak["tip_min_z"] > 0.45, round(peak["tip_min_z"], 2), 0.45, "robot", "a lower tip could poke a face"),
              Check("wrist_pull_share", None, round(peak["wrist_load"], 2), TUG, "robot", "largest load on a wrist motor above its resting load"),
              Check("wand_still_held", all(r.touching(hand, ctx.world.body(item))), source="robot"),
              Check("rod_up", free >= UP_S, source="robot", detail="the toy is off the floor, out of the cat's reach"),
              Check("cat_let_go", end != "cat_not_seen" and not held, end, source="perception")]
    safe.pop("wand", None)
    return SkillResult.from_checks(checks, "play:", out)
