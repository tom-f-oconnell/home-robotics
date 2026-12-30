"""Candidate: sift lumps out of a tray of loose grains with a slotted scoop."""

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.robot import rot_about
from homebot.skills.manipulation import _tool_hand_pose, carried_bodies, drive, holding_checks, item_bodies, park_idle


def _tilt(heading, deg):
    """Scoop orientation: pointing along `heading` (rad), nose `deg` below level."""
    return rot_about([0, 0, 1], heading) @ rot_about([0, 1, 0], np.radians(deg))


def _tip_in_hand(rel, tip):
    return rel[1].T @ (tip - rel[0])


class _Scoop:
    def __init__(self, ctx, item, hand):
        self.item, self.at = item, hand
        self.rel = ctx.memory["tool_in_hand"][hand]["rel"]
        b = ctx.tools.feature(item, "basket")
        self.tip = np.array([b["tip_x"], 0.0, b["floor_z"]])
        w = b["width"] / 2 + 0.002
        self.corners = np.array([[x, y, z] for x in (b["back_x"], b["tip_x"]) for y in (-w, w) for z in (b["floor_z"], b["floor_z"] + b["wall"])]
                                + [[x, y, -0.018] for x in (0.06, 0.03, -0.03, -0.07) for y in (-0.03, 0.03)]
                                + [[x, y, -0.037] for x in (0.11, 0.09, 0.07) for y in (-0.012, 0.012)])  # basket; handle and fingers; neck
        self.mid = np.array([(b["tip_x"] + b["back_x"]) / 2, 0.0, b["floor_z"]])

    def look(self, ctx):
        """Measure again how the hand holds the scoop; returns how far its tip has moved (m)."""
        (hp, hR), (p, R) = ctx.robot.tcp_pose(self.at), ctx.world.pose(self.item)
        new = (R.T @ (hp - p), R.T @ hR)
        d = float(np.linalg.norm(_tip_in_hand(new, self.tip) - _tip_in_hand(self.rel, self.tip)))
        self.rel = new
        return d

    def hand(self, at, heading, deg, point="tip"):
        """Hand pose that puts the scoop's tip (or the middle of its basket) at `at`."""
        R = _tilt(heading, deg)
        return _tool_hand_pose(self.rel, np.asarray(at, float) - R @ getattr(self, point), R)


def _stroke(s, c, size, heading, end, surface, floor, steep=38, sink=0.0):
    """Hand poses for one scoop: nose down in behind the lump, forward along the tray's floor
    under it, then turn the nose up through the bed while the hand sinks by `sink` (as far as the arm gets down): level before it
    leaves the bed, or the lump slides off the front."""
    u = np.array([np.cos(heading), np.sin(heading), 0.0])
    at = lambda along, z: np.array([c[0], c[1], 0.0]) + u * along + [0, 0, z]  # noqa: E731
    r, low = float(size[0]), floor + 0.011
    # In along the scoop's own axis, which takes the least force, as deep as still passes under the
    # lump's near edge; then the rest of the way along the floor.
    t = np.tan(np.radians(steep))
    under = float(np.clip((c[2] - size[2] - 0.003 - low) / t - 0.7 * r, -r - 0.022, end - 0.01))
    back = (surface + 0.03 - low) / t
    dig = [s.hand(at(under - back, surface + 0.03), heading, steep), s.hand(at(under, low), heading, steep),
           s.hand(at((under + end) / 2, low), heading, steep - 5), s.hand(at(end, low), heading, steep - 8)]
    pivot = dig[-1][0] - _tilt(heading, steep - 8) @ (s.rel[0] - s.tip)  # tip position at the end of the push
    grip = pivot - _tilt(heading, steep - 8) @ s.tip  # scoop's own origin: stays about where it is while the nose comes up
    rise = []
    for deg, up in ((0.6 * steep - 5, 0.012 - sink), (0.3 * steep - 6, 0.005 - sink), (-8, 0.012 - sink)):
        R = _tilt(heading, deg)
        # draw the hand back as the nose comes up, or the tip swings forward into the tray's wall
        ahead = float((grip + R @ s.tip - pivot) @ u)
        rise.append(_tool_hand_pose(s.rel, grip + [0, 0, up] - u * max(0.0, ahead), R))
    # nose up while it is shaken, so that the lump works its way back into the basket
    top = _tool_hand_pose(s.rel, grip + [0, 0, 0.06 - sink] - u * max(0.0, ahead), _tilt(heading, -18))
    return dig, rise, top


@skill(start="the hand holds the sifting scoop; the tray is open; the container for the lumps stands next to it",
       success="no lump is left in the tray and all are in the container; hardly any loose grains left on the scoop when it tips",
       recovery="look again and scoop what is left; if a lump keeps slipping off, come at it from another side; shake longer "
                "if clean grains go into the trash", hands="one", status="candidate", tags=("scoop", "sift", "clean"))
def sift_out(ctx, tray: str, scoop: str, container: str, hand: str = "right", max_scoops: int = 8, shakes: int = 8):
    """Take every lump out of a tray of loose grains: scoop under one, lift it, shake the loose
    grains back through the slots, and tip the lump into the container. Looks again after each one."""
    r = ctx.robot
    park_idle(ctx, hand)
    if ctx.memory.get("tool_in_hand", {}).get(hand, {}).get("item") != scoop:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    s = _Scoop(ctx, scoop, hand)
    log, tries = [], {}
    lumps = lambda: [i for i in ctx.tools.items if i in ctx.world.loose_objects() and ctx.world.inside(i, tray)]  # noqa: E731
    total = len(lumps())
    for n in range(max_scoops):
        left = lumps()
        if not left:
            break
        here = np.array(r.base_pose()[:2])
        left.sort(key=lambda i: (tries.get(i, 0), float(np.hypot(*(ctx.world.pose(i)[0][:2] - here)))))
        entry = {"lump": left[0], "at_s": r.d.time if hasattr(r, "d") else None}
        log.append(entry)
        s.look(ctx)
        r.big_item = (hand, ctx.world.body(scoop), s.rel)  # plans keep the scoop off the robot, and folding keeps it off the room
        try:
            entry["result"] = _one(ctx, s, left[0], tray, scoop, container, hand, shakes, tries.get(left[0], 0), entry)
        finally:
            r.big_item = None
        tries[left[0]] = tries.get(left[0], 0) + 1
        ctx.note("scoop", **entry)
        if entry["result"] in ("dropped the scoop", "base stopped"):
            break
    left = lumps()
    inside = [i for i in ctx.world.loose_objects() if ctx.world.inside(i, container)]
    checks = [Check("lumps_left_in_tray", not left, left, "none", "sim_state", real_robot="head camera looks into the tray after each scoop"),
              Check("lumps_in_container", len(inside) >= total, len(inside), total, "sim_state", real_robot="wrist camera sees the lump leave the scoop"),
              ] + holding_checks(ctx, scoop, [hand])
    return SkillResult.from_checks(checks, "sift:", {"scoops": log})


def _tucked(ctx, s, hand):
    """Hand poses that hold the scoop level and close in front of the robot, pointing about forward."""
    x, y, yaw = ctx.robot.base_pose()
    R0 = rot_about([0, 0, 1], yaw)
    side = -1 if hand == "right" else 1
    for turn in (0.0, 0.4, -0.4, 0.8, -0.8):
        for ahead in (0.30, 0.36, 0.24):
            for out in (0.16, 0.08, 0.24):
                yield _tool_hand_pose(s.rel, np.array([x, y, 0.60]) + R0 @ [ahead, side * out, 0.0], _tilt(yaw + turn, -8))


def _tuck_scoop(ctx, s, hand, ignore):
    """Hold the empty scoop close while the robot drives: sideways it sticks out past the base and
    catches on walls."""
    r, tries = ctx.robot, 0
    for pose in _tucked(ctx, s, hand):
        q = r.reachable_here({hand: [pose]}, ignore=ignore, tol=0.01)
        if q is not None and r.arm_to(hand, q[hand][0]):
            return True
        tries += q is not None
        if tries >= 3:
            break
    return False


def _tuck_level(ctx, s, hand, ignore):
    """The same with a lump on the scoop, so in a straight line and level all the way."""
    r = ctx.robot
    for pose in _tucked(ctx, s, hand):
        q = r.reachable_here({hand: [pose]}, ignore=ignore, tol=0.012, straight_in=True)
        if q is not None:
            r.move_hands({hand: pose}, 1.5 + 3.0 * float(np.linalg.norm(pose[0] - r.tcp_pose(hand)[0])), steps=10, joints={hand: q[hand][0]})
            return True
    return False


def _way_to_tip(ctx, s, cc, h, hand, ignore, swing=False):
    """(hand poses over the container: level, nose down, tipped; the arm's joints for each; base plan or None if no driving is needed).
    The hand gets there in a straight line, or with swing in one turn of the joints that keeps the scoop level."""
    r = ctx.robot
    b0 = r.base_pose()
    for hd in sorted(np.radians(np.arange(0, 360, 45)) + h, key=lambda a: -np.cos(a - np.arctan2(cc[1] - b0[1], cc[0] - b0[0]))):
        # the tip a little short of the middle: the lump leaves it moving forward
        tip = cc - 0.05 * np.array([np.cos(hd), np.sin(hd), 0.0])
        over = [s.hand(tip + [0, 0, 0.12], hd, -8), s.hand(tip + [0, 0, 0.03], hd, 20), s.hand(tip - [0, 0, 0.03], hd, 57)]
        # straight_in: an arm that folds over on the way would throw the lump off
        q = None if swing else r.reachable_here({hand: over}, ignore=ignore, tol=0.012, straight_in=True)
        if q is not None:
            return over, q[hand], None
        plan = r.plan({hand: over}, near=over[0][0][:2], ignore=ignore, tol=0.012, carried=carried_bodies(ctx),
                      radii=(0.38, 0.46, 0.54), straight_in=not swing)
        if plan is not None and (not swing or r.level_swing(hand, plan.joint_targets[hand][0], s.rel[1], plan.base)):
            return over, plan.joint_targets[hand], plan
    return None


def _one(ctx, s, lump, tray, scoop, container, hand, shakes, attempt, entry):
    r = ctx.robot
    s.look(ctx)
    ignore = item_bodies(ctx, scoop) + tuple(ctx.world.loose_objects())
    entry["tucked"] = _tuck_scoop(ctx, s, hand, ignore)
    s.look(ctx)
    c, _ = ctx.world.pose(lump)
    size = np.array(ctx.tools.get(lump)["size_m"], float) / 2
    half = float(max(size[:2]))
    mid, hs, Rt = ctx.world.container_opening(tray)
    base_z = float(ctx.world.pose(tray)[0][2])
    lit = ctx.tools.get(tray)["litter"]
    surface, floor = base_z + lit["surface_z"], base_z + lit["floor_z"]

    def fits(h, steep, end):
        """Whether the scoop, and the fingers on it, stay off the tray's walls while its tip goes from
        behind the lump to `end` metres past its middle."""
        u = np.array([np.cos(h), np.sin(h), 0.0])
        for along, deg in ((-half - 0.022, steep), (0.0, steep - 6), (end / 2, steep - 7), (end, steep - 8)):
            T = _tilt(h, deg)
            q = np.array([c[0], c[1], floor + 0.011]) + u * along + (s.corners - s.tip) @ T.T
            low = q[:, 2] < mid[2] + 0.008
            if np.any(np.abs(((q - mid) @ Rt)[low][:, :2]) > hs - 0.006):
                return False
        return True

    toward = float(np.arctan2(*(c[:2] - np.array(r.base_pose()[:2]))[::-1]))
    # The basket has to go in behind the lump without its back landing on the tray's rim. It needs less
    # room the steeper it goes in, but then it pushes the lump ahead of itself more.
    ways = []
    for steep in (38, 48, 58):
        for h in np.radians(np.arange(0, 360, 15)) + float(np.arctan2(Rt[1, 0], Rt[0, 0])):
            end = next((e for e in np.arange(0.088, 0.3 * half, -0.008) if fits(h, steep, e)), None)
            if end is not None:
                ways.append((h, steep, end))
    # get the whole lump into the basket if there is room; against a wall, the wall holds it in
    ways.sort(key=lambda w: (w[2] < half + 0.01, w[1], -np.cos(w[0] - toward)))
    entry["ways"] = len(ways)
    sink = 0.0 if getattr(r, "folding_arms", False) else 0.024
    k = attempt * 3 % max(1, len(ways))
    ways = ways[k:] + ways[:k]
    if getattr(r, "folding_arms", False):  # these hardly ever reach the steeper ones, and it takes long to find that out
        ways = [w for w in ways if w[1] == 38] + [w for w in ways if w[1] != 38][:4]
    plan = None
    for h, steep, end in ways[:36]:
        dig, rise, top = _stroke(s, c, size, h, end, surface, floor, steep, sink)
        plan = r.plan({hand: dig + rise + [top]}, near=dig[2][0][:2], ignore=ignore, tol=0.01, carried=carried_bodies(ctx),
                      radii=(0.38, 0.46, 0.54))
        if plan is not None:
            break
    if plan is None:
        return "no way to reach it"
    entry["heading_deg"], entry["steep_deg"] = round(float(np.degrees(h))), steep
    if drive(ctx, plan.base, "to the tray"):
        return "base stopped"
    js = plan.joint_targets[hand]  # the arm's own way of reaching each pose, checked against what stands around
    if r.arm_to(hand, js[0]):
        r.move_hands({hand: dig[0]}, 0.5, joints={hand: js[0]})
    else:
        entry["unplanned_approach"] = r.last_unreachable
        level = (np.array([dig[0][0][0], dig[0][0][1], max(dig[0][0][2] + 0.10, float(r.tcp_pose(hand)[0][2]))]), dig[0][1])
        r.move_hands({hand: level}, 1.5, steps=3)
        r.move_hands({hand: dig[0]}, 1.0, steps=3)
    if s.look(ctx) > 0.003:  # it turned in the fingers on the way here: aim with how it is held now
        dig, rise, top = _stroke(s, c, size, h, end, surface, floor, steep, sink)
        r.move_hands({hand: dig[0]}, 0.6, steps=2)
        entry["regrasp"] = True
    lag = 0.0
    for q, j in zip(dig[1:], js[1:]):  # slowly, and let the hand catch up: the litter can hold a weak wrist back
        lag = max(lag, r.move_hands({hand: q}, 1.5, steps=3, correct=1, joints={hand: j})[hand])
        r.wait(0.3)
    entry["lag_mm"] = round(1000 * lag, 1)
    for q, j in zip(rise, js[len(dig):]):
        r.move_hands({hand: q}, 1.2, steps=2, correct=0, joints={hand: j})
    r.move_hands({hand: top}, 0.8, steps=2, correct=1, joints={hand: js[-1]})
    u = np.array([np.cos(h), np.sin(h), 0.0])
    for _ in range(shakes):  # small, quick strokes fore and aft, still over the tray
        r.move_hands({hand: (top[0] + 0.012 * u, top[1])}, 0.15, correct=0)
        r.move_hands({hand: (top[0] - 0.012 * u, top[1])}, 0.15, correct=0)
    r.wait(0.4)
    if not holding_checks(ctx, scoop, [hand])[0].passed:
        return "dropped the scoop"
    if not ctx.world.touching(lump, scoop):
        return "lump not on the scoop"
    # over the container: level first, then nose down, so that it slides off the tip
    cc, _, _ = ctx.world.container_opening(container)
    high = (top[0] + [0, 0, 0.30], top[1])
    r.move_hands({hand: high}, 1.2, steps=4)
    best = _way_to_tip(ctx, s, cc, h, hand, ignore)
    if best is None and _tuck_level(ctx, s, hand, ignore):  # from closer in, the arm has more ways to go
        entry["tucked_lump"] = True
        best = _way_to_tip(ctx, s, cc, h, hand, ignore)
    swing = best is None
    if swing:
        best = _way_to_tip(ctx, s, cc, h, hand, ignore, swing=True)
        entry["swing"] = best is not None
    if best is None:  # put the lump back in the litter rather than drop it somewhere
        for q, j in zip([top, *rise[::-1]], [js[-1], *js[len(dig):-1][::-1]]):
            r.move_hands({hand: q}, 1.5, steps=4, joints={hand: j})
        r.wait(0.5)
        r.move_hands({hand: dig[0]}, 1.5, steps=4)
        return "no way to the container"
    over, js, plan = best
    if plan is not None:
        r.pace = 0.6  # the lump only lies on the scoop
        stopped = drive(ctx, plan.base, "to the container, with the lump on the scoop")
        r.pace = 1.0
        if stopped:
            return "base stopped"
    if swing:
        r.move_joint_targets({hand: js[0]}, 5.0)
    r.move_hands({hand: over[0]}, 1.5 + 3.0 * float(np.linalg.norm(over[0][0] - r.tcp_pose(hand)[0])), steps=10, correct=1, joints={hand: js[0]})
    entry["still_on"] = bool(ctx.world.touching(lump, scoop))
    r.move_hands({hand: over[1]}, 1.5, steps=4, correct=1, joints={hand: js[1]})
    r.move_hands({hand: over[2]}, 2.0, steps=6, correct=0, joints={hand: js[2]})  # slowly: it should slide, not fly
    d = over[2][0]
    for _ in range(4):  # tap it off
        r.move_hands({hand: (d + [0, 0, 0.012], over[2][1])}, 0.12, correct=0)
        r.move_hands({hand: (d, over[2][1])}, 0.12, correct=0)
    r.wait(0.4)
    ok = ctx.world.inside(lump, container)
    entry["landed_m"] = [round(float(v), 3) for v in ctx.world.pose(lump)[0] - cc]  # from the middle of the opening
    r.move_hands({hand: over[1]}, 1.5, steps=4, correct=0)
    r.move_hands({hand: over[0]}, 0.8, steps=2, correct=0)
    return "in the container" if ok else "missed the container" if not ctx.world.touching(lump, scoop) else "stuck to the scoop"
