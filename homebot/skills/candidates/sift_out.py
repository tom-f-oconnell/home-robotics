"""Candidate: sift lumps out of a tray of loose grains with a slotted scoop."""

from contextlib import nullcontext
import re

import cv2
import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.eyes import look, sees
from homebot.robot import rot_about, slerp
from homebot.skills.manipulation import (
    _tool_hand_pose,
    back_out,
    carried_bodies,
    drive,
    holding_checks,
    item_bodies,
    park_idle,
)


OFF_WALL = 0.010  # m the scoop stays off the tray's walls: about what a look at the tray is off by
OVER_RIM = 0.025  # m of room over the tray's rim: a scoop that rests on it is twisted in the fingers, and then slides over the lumps
TIP_UP = 0.009  # m above the tray's floor the tip's middle is sent to
HAND_ROOM = 0.012  # m to spare under the hand, over the tray and its litter
JAMMED = 0.012  # m the hand trails by when the tines have caught on something
HELD_BACK = 0.025  # m the hand trails its orders by when the scoop is caught on something: that lane isn't combed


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
        look(ctx, self.item)
        (hp, hR), (p, R) = ctx.robot.tcp_pose(self.at), ctx.world.pose(self.item)
        new = (R.T @ (hp - p), R.T @ hR)
        d = float(np.linalg.norm(_tip_in_hand(new, self.tip) - _tip_in_hand(self.rel, self.tip)))
        self.rel = new
        return d

    def hand(self, at, heading, deg, point="tip"):
        """Hand pose that puts the scoop's tip (or the middle of its basket) at `at`."""
        R = _tilt(heading, deg)
        return _tool_hand_pose(self.rel, np.asarray(at, float) - R @ getattr(self, point), R)


def _rise(s, last, heading, steep, sink):
    """Bring the nose up, then lift the scoop over the bed, nose high, to shake it. sink="deep": the hand goes down with
    the tip staying at the bottom, until the fingers are just above the litter, so that the scoop is nearly level before
    it leaves the bed: nose down, a lump slides off the front. Else the hand sinks by only so many m, for arms and
    places where it can't go down that far."""
    u = np.array([np.cos(heading), np.sin(heading), 0.0])
    pivot = last[0] - _tilt(heading, steep) @ (s.rel[0] - s.tip)  # where the tip is at the end of the push
    grip = pivot - _tilt(heading, steep) @ s.tip  # scoop's own origin: stays about where it is while the nose comes up
    front = lambda R: float(((s.corners @ R.T) @ u).max())  # noqa: E731
    edge = float(grip @ u) + front(_tilt(heading, steep))

    def level(deg, up=None, tip=None):
        """The scoop's foremost edge stays where the push ended: further on it would hit the tray's wall, and further
        back a lump would roll off into the gap. Its height: `up` from where the scoop was, or that of its tip."""
        R = _tilt(heading, deg)
        up = tip + pivot[2] - float((grip + R @ s.tip)[2]) if up is None else up
        return _tool_hand_pose(s.rel, grip + [0, 0, up] + u * (edge - float(grip @ u) - front(R)), R), up

    if sink == "deep":
        a, b = level(0.6 * steep, tip=0.003), level(13, tip=0.004)
        out = [a[0], b[0], level(-8, b[1])[0]]
        return out, level(-18, b[1] + 0.07)[0]
    out = [level(deg, up)[0] for deg, up in ((0.6 * steep, 0.012 - sink), (0.3 * steep - 3, 0.005 - sink), (-8, 0.012 - sink))]
    return out, level(-18, 0.06 - sink)[0]


class _Tray:
    """Where the tray is, and which parts of its bed the scoop has been through (1 cm cells, in the tray's own axes)."""

    EDGE = 0.02  # nothing worth scooping has its middle closer to a wall than this

    def __init__(self, ctx, item):
        self.item, self.lit = item, ctx.tools.get(item)["litter"]
        self.find(ctx)
        n = np.ceil(2 * (self.hs - self.EDGE) / 0.01).astype(int)
        ax = [np.linspace(-h + self.EDGE, h - self.EDGE, k) for h, k in zip(self.hs, n)]
        self.cells = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 2)
        self.todo = np.ones(len(self.cells), bool)

    def find(self, ctx):
        self.mid, self.hs, self.R = ctx.world.container_opening(self.item)
        z = float(ctx.world.pose(self.item)[0][2])
        self.surface, self.low = z + self.lit["surface_z"], z + self.lit["floor_z"] + TIP_UP
        self.yaw = float(np.arctan2(self.R[1, 0], self.R[0, 0]))

    def fits(self, s, tip, h, deg):
        """Whether the scoop, and the fingers on it, stay off the walls with its tip there (in the tray's axes)."""
        q = np.array([*tip, self.low - self.mid[2]]) + (s.corners - s.tip) @ _tilt(h, deg).T
        return not np.any(np.abs(q[q[:, 2] < OVER_RIM][:, :2]) > self.hs - OFF_WALL)


class _Lane:
    """One straight pass through the bed: heading h in the tray's axes, `side` metres left of its middle."""

    def __init__(self, t, s, h, side, steep, part=None):
        self.h, self.side, self.steep = h, side, steep
        self.u, self.v = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        x = np.arange(-0.32, 0.32, 0.01)
        ok = [v for v in x if t.fits(s, self.u * v + self.v * side, h, steep)]
        self.ok = bool(ok)
        if not ok:
            return
        self.start = ok[0]
        self.end = max([v for v in x if v >= ok[0] and t.fits(s, self.u * v + self.v * side, h, steep - 5)])
        if part is not None:  # a short pass over half the lane, for where the arm can't do all of it
            mid = (self.start + self.end) / 2
            self.start, self.end = (self.start, mid + 0.02) if part == 0 else (mid - 0.02, self.end)
        self.ok = self.end - self.start > 0.05
        self.half = w = s.corners[:, 1].max() - 0.014
        # a lump right at the far wall can't get away: the wall holds it while the tip goes under
        along, across = t.cells @ self.u, t.cells @ self.v - side
        self.cells = (along > self.start + 0.015) & (along < self.end + 0.016) & (np.abs(across) < w)

    def beside(self, t, by):
        """The cells of the lane and of a strip `by` m wide on each side of it."""
        along, across = t.cells @ self.u, t.cells @ self.v - self.side
        return (along > self.start) & (along < self.end + 0.016) & (np.abs(across) < self.half + by)

    def poses(self, t, s, sink, up=0.0):
        """Hand poses: nose down into the bed along the scoop's own axis, which takes the least force; forward
        along the tray's floor; then up (see _rise)."""
        h, low = self.h + t.yaw, t.low + up
        at = lambda along, z: np.append((t.mid + t.R @ np.append(self.u * along + self.v * self.side, 0.0))[:2], z)
        back = (t.surface + 0.03 - low) / np.tan(np.radians(self.steep))
        n = max(2, int(np.ceil((self.end - self.start) / 0.10)))
        dig = [s.hand(at(self.start - back, t.surface + 0.03), h, self.steep), s.hand(at(self.start, low), h, self.steep)]
        dig += [s.hand(at(v, low), h, self.steep - 5) for v in np.linspace(self.start, self.end, n + 1)[1:]]
        rise, top = _rise(s, dig[-1], h, self.steep - 5, sink)
        return dig, rise, top


def _lanes(t, s):
    out = []
    for deg in range(0, 360, 15):
        h = np.radians(deg)
        room = abs(np.sin(h)) * t.hs[0] + abs(np.cos(h)) * t.hs[1] - s.corners[:, 1].max() - OFF_WALL - 0.002
        for steep in (38, 48):
            for side in np.linspace(-room, room, int(np.ceil(2 * room / 0.085)) + 1):
                for part in (None, 0, 1) if deg % 30 == 0 and steep == 38 else (None,):
                    lane = _Lane(t, s, h, side, steep, part)
                    if lane.ok:
                        lane.liking = (1.0 if deg % 90 == 0 else 0.8) * (1.0 if steep == 38 else 0.7) * (1.0 if part is None else 0.8)
                        out.append(lane)
    return out


@skill(start="the hand holds the sifting scoop; the tray is open; the container for the lumps stands next to it",
       success="the scoop has been through the whole bed, the last pass through every part brought nothing up, and no lump is to be seen in the tray",
       recovery="comb the parts it has not been through from another side; shake longer if clean grains go into the trash",
       hands="one", status="candidate", tags=("scoop", "sift", "clean"))
def sift_out(ctx, tray: str, scoop: str, container: str, hand: str = "right", max_passes: int = 30, shakes: int = 8, leave: float = 0.08):
    """Comb a tray of loose grains for lumps, most of which are buried and can't be seen: push the scoop along the
    floor of the tray in lanes, lift it, shake the loose grains back through the slots, look whether something is
    left on it, and only then tip it into the container. A lane that brought something up is combed again. Done when at most
    `leave` (a fraction) of the bed has not been combed: the scoop doesn't get into the corners."""
    # brushing the tray's rim with both fingers is not picking the tray up
    with ctx.world.stays(tray) if hasattr(ctx.world, "stays") else nullcontext():
        return _sift(ctx, tray, scoop, container, hand, max_passes, shakes, leave)


def _sift(ctx, tray, scoop, container, hand, max_passes, shakes, leave):
    r = ctx.robot
    park_idle(ctx, hand)
    if ctx.memory.get("tool_in_hand", {}).get(hand, {}).get("item") != scoop:
        return SkillResult(False, [Check("start_tool_in_hand", False, source="robot")], "start:no_tool")
    s = _Scoop(ctx, scoop, hand)
    if not look(ctx, tray)[tray]:
        return SkillResult(False, [Check("tray_seen", False, source="robot")], "start:tray_not_seen")
    t = _Tray(ctx, tray)
    out_of_reach = []
    lanes, log, failed, worked, looks, seen = _lanes(t, s), [], {}, set(), 0, []
    missed, reached, jams = {}, set(), 0
    dead = 0  # lanes in a row that could not be reached
    backed = False  # whether it has backed out to open floor since the last pass
    later, tried_at = [], None  # lanes the robot could not get to from where it stood
    while len(log) < max_passes:
        if not holding_checks(ctx, scoop, [hand])[0].passed:
            break
        if dead >= 30:  # no way in for the rest: report how much is combed rather than search for ever
            lanes, later, dead = [], [], 0
        gain = lambda q: (q.cells & t.todo).sum() * q.liking * 0.8 ** failed.get(q.h, 0) * (1.3 if q.h in worked else 1.0)
        lane = max(lanes, key=gain, default=None)
        if t.todo.mean() <= leave or lane is None or (lane.cells & t.todo).sum() < 15:
            if t.todo.mean() > leave and later and len(log) != tried_at:
                lanes, later, tried_at = lanes + later, [], len(log)
                continue
            seen = lumps_in(ctx, tray)  # anything that lies on top now?
            if not seen or looks >= 2:
                break
            looks += 1
            lanes = _lanes(t, s)
            for p in seen:
                t.todo |= np.hypot(*(t.cells - ((p - t.mid) @ t.R)[:2]).T) < 0.03
            continue
        before = {k: v["peak_n"] for k, v in getattr(r, "other_contact", {}).items()} if hasattr(ctx, "truth") else None
        entry = {"heading_deg": round(float(np.degrees(lane.h))), "side_m": round(float(lane.side), 3), "steep_deg": lane.steep}
        r.big_item = (hand, ctx.world.body(scoop), s.rel)  # plans keep the scoop off the robot, and folding keeps it off the room
        try:
            entry["result"] = _pass(ctx, s, t, lane, scoop, container, hand, shakes, entry)
        finally:
            r.big_item = None
        if before is not None:  # for the record only
            entry["truly_touched"] = [str(k) for k, v in r.other_contact.items() if v["peak_n"] > before.get(k, 0.0) + 2.0]
        if entry["result"].startswith("no way t") and "container" not in entry["result"]:
            if not backed and entry.get("why", {}).get("no_route"):  # wedged between tray and container: try again from open floor
                backed = back_out(ctx)
                if backed:
                    continue
            out_of_reach.append(entry)
            lanes.remove(lane)
            dead += 1
            if "from here" in entry["result"]:
                later.append(lane)
            else:
                failed[lane.h] = failed.get(lane.h, 0) + 1
                missed[lane.steep] = missed.get(lane.steep, 0) + 1
                if missed[lane.steep] == 5 and lane.steep not in reached:  # some arms can't hold the scoop that steep down here
                    lanes = [q for q in lanes if q.steep != lane.steep]
            continue
        dead, backed = 0, False
        reached.add(lane.steep)
        worked.add(lane.h)
        caught = entry.get("jammed") and entry["result"] in ("nothing on the scoop", "held back")
        if caught and jams < 5:  # it caught on something and didn't bring it up: a lump, shoved aside, maybe into a part already combed
            jams += 1
            t.todo |= lane.beside(t, 0.04)
            lanes = [q for q in lanes if q is not lane]
        elif entry["result"] in ("nothing on the scoop", "hidden, tipped"):
            t.todo &= ~lane.cells
        entry["combed"] = round(1 - float(t.todo.mean()), 2)
        log.append(entry)
        ctx.note("scoop", **entry)
        if entry["result"] == "dropped the scoop" or [e["result"] for e in log[-3:]] == ["base stopped"] * 3:
            break
        if entry["result"] == "base stopped":  # it touched something: plan again from there, another lane first
            lanes.remove(lane)
            later.append(lane)
        if entry["result"] in ("no way to the container", "held back") and lane in lanes:  # from another side then
            lanes.remove(lane)
        if [e["result"] for e in log[-3:]] == ["no way to the container"] * 3:
            break
    else:
        seen = lumps_in(ctx, tray)
    _tuck_scoop(ctx, s, hand, item_bodies(ctx, scoop) + tuple(ctx.world.loose_objects()))  # held out, it would bar the way to its stand
    combed = 1 - float(t.todo.mean())
    checks = [Check("bed_combed", combed >= 1 - leave, round(combed, 3), 1 - leave, "robot", "part of the bed whose last pass brought nothing up"),
              Check("no_lump_seen_in_tray", not seen, [np.round(p, 3).tolist() for p in seen], "none", "sim_state", real_robot="head camera looks into the tray"),
              ] + holding_checks(ctx, scoop, [hand])
    return SkillResult.from_checks(checks, "sift:", {"scoops": log, "no_way": sum(failed.values()), "out_of_reach": out_of_reach[-40:]})


def lumps_in(ctx, tray):
    """Places of the lumps that can be seen on top of the bed."""
    if not hasattr(ctx.world, "see"):  # told by the simulator: those with more than a quarter above the bed
        z = float(ctx.world.pose(tray)[0][2]) + ctx.tools.get(tray)["litter"]["surface_z"]
        mine = [(i, ctx.world.pose(i)[0]) for i in ctx.tools.items if i in ctx.world.loose_objects() and ctx.world.inside(i, tray)]
        return [p for i, p in mine if p[2] + 0.25 * ctx.tools.get(i)["size_m"][2] > z]
    mid, hs, R = ctx.world.container_opening(tray)
    z = float(ctx.world.pose(tray)[0][2]) + ctx.tools.get(tray)["litter"]["surface_z"]
    w = ctx.world
    w.turn_to(mid)
    f = w.see(size=(1080, 1920))
    n, _, stat, cen = cv2.connectedComponentsWithStats(_brown(f.rgb).astype(np.uint8))
    out = []
    for k in range(1, n):
        p = f.on_plane(cen[k][None], z)[0]
        if stat[k, cv2.CC_STAT_AREA] >= 12 and np.all(np.abs(((p - mid) @ R)[:2]) < hs - 0.01):
            out.append(p)
    return out


def _brown(rgb):
    """Lumps are dark and brown; clean litter, its shadows, the blue scoop and red tape are not."""
    c = rgb.astype(float)
    return (c[..., 0] > 1.55 * c[..., 2]) & (c[..., 0] < 130) & (c[..., 0] > 12) & (c[..., 1] > 0.5 * c[..., 0])


def _on_scoop(ctx, s, container=None):
    """Whether something lies in the basket; None if the camera can't see into it, or sees the inside of `container`
    behind it: what lies in there shows through the slots."""
    w = ctx.world
    if not hasattr(w, "see"):
        return any(w.touching(i, s.item) for i in w.loose_objects())
    p, R = w.pose(s.item)
    b = s.corners[:8]
    lo, hi = b.min(0), b.max(0)
    quad = p + np.array([[x, y, lo[2]] for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]) @ R.T
    w.turn_to(quad)
    f = w.see(size=(1080, 1920))
    mask = np.zeros(f.rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(f.project(quad)).astype(np.int32), 1)
    inside = mask > 0
    if container:
        c, hs, R = w.container_opening(container)
        rim = np.array([c + R @ [hs[0] * np.cos(a), hs[1] * np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])
        behind = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(behind, np.round(f.project(rim)).astype(np.int32), 1)
        if (behind[inside] > 0).any():
            return None
    c = f.rgb.astype(float)
    blue = (c[..., 2] > 1.4 * c[..., 0]) & inside
    brown = _brown(f.rgb) & inside
    if blue.sum() < 0.08 * max(1, inside.sum()) and brown.sum() < 12:
        return None
    return bool(brown.sum() >= 12)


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
        q = r.reachable_here({hand: [pose]}, ignore=ignore, tol=0.012, straight_in="steady")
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
        q = None if swing else r.reachable_here({hand: over}, ignore=ignore, tol=0.012, straight_in="steady")
        if q is not None:
            return over, q[hand], None
        plan = r.plan({hand: over}, near=over[0][0][:2], ignore=ignore, tol=0.012, carried=carried_bodies(ctx),
                      radii=(0.38, 0.46, 0.54), straight_in=False if swing else "steady")
        if plan is not None and (not swing or r.level_swing(hand, plan.joint_targets[hand][0], s.rel[1], plan.base)):
            return over, plan.joint_targets[hand], plan
    return None


def _most(why):
    """The commonest reasons in plan()'s `stats`."""
    return dict(sorted(((k, v) for k, v in why.items() if isinstance(v, int)), key=lambda k: (k[0] != "no_route", -k[1]))[:4])


def _past(why, n):
    """Whether any spot that plan() tried (its `stats`) failed only after the first n poses."""
    at = [re.search(r"pose (\d+)", k) for k in why]
    return any(a is None or int(a.group(1)) >= n for a in at)


def _ease(r, hand, pose, js):
    """To a pose close by. If that takes the arm in quite another shape, round by a planned way: going straight, the
    elbow swings over and sweeps the scoop along with it. False if there is no such way."""
    if np.abs(np.asarray(js)[1:] - r.arm_joints(hand)[1:]).max() > 0.6 and not r.arm_to(hand, js):
        r.move_hands({hand: (pose[0] + [0, 0, 0.10], r.tcp_pose(hand)[1])}, 1.0, steps=3)
        return False
    r.move_hands({hand: pose}, 0.8, steps=3, joints={hand: js})
    return True


def _push(r, hand, last, to, seconds=1.5, parts=3):
    """Slowly from one pose (hand pose, joints) to the next. Stops at once when the hand is held back on the way. Returns how far
    it trails its orders in the end (m)."""
    (q0, j0), (q1, j1) = last, to
    for k in range(1, parts + 1):
        f = k / parts
        q = (q0[0] + f * (q1[0] - q0[0]), slerp(q0[1], q1[1], f))
        lag = r.move_hands({hand: q}, seconds / parts, correct=int(k == parts), joints={hand: np.asarray(j0) + f * (np.asarray(j1) - j0)})[hand]
        if lag > HELD_BACK and k < parts:
            r.wait(0.3)  # only slow, or stuck?
            lag = float(np.linalg.norm(q[0] - r.tcp_pose(hand)[0]))
            if lag > HELD_BACK:
                return lag
    return lag


def _pass(ctx, s, t, lane, scoop, container, hand, shakes, entry):
    r = ctx.robot
    ignore = item_bodies(ctx, scoop) + tuple(ctx.world.loose_objects())
    s.look(ctx)
    # planned with room below the hand when it is lowest: it passes over the tray's wall, which may stand some mm off
    spare = lambda: [(p - [0, 0, HAND_ROOM], R) for p, R in rise[:2]]  # noqa: E731
    find = lambda **k: r.plan({hand: dig + rise + [top] + spare()}, near=dig[2][0][:2], ignore=ignore, tol=0.01, carried=carried_bodies(ctx),
                              radii=(0.38, 0.46, 0.54), **k)
    for sink in ("deep", 0.024, 0.0):
        dig, rise, top = lane.poses(t, s, sink)
        why = {}
        if find(nearest=False, stats=why) is not None:  # quick: is there any spot to do it from?
            break
        entry["why"] = _most(why)
        if not _past(why, len(dig)):  # nowhere even the push itself works, so another way up won't help
            return "no way to reach it"
    else:
        return "no way to reach it"
    entry["sink"] = sink
    # tucked first: with the scoop held out, the robot may not get past the container to where it has to stand
    entry["tucked"] = _tuck_scoop(ctx, s, hand, ignore)
    s.look(ctx)
    for again in range(3):  # looking from there can show that the tray or scoop sits otherwise: then from a better place
        dig, rise, top = lane.poses(t, s, sink)
        why = {}
        plan = find(stats=why)
        entry["why"] = _most(why)
        if plan is None:
            return "no way there from here"
        if drive(ctx, plan.base, "to the tray"):
            return "base stopped"
        look(ctx, t.item)
        t.find(ctx)
        s.look(ctx)
        dig, rise, top = lane.poses(t, s, sink)
        q = r.reachable_here({hand: dig + rise + [top] + spare()}, ignore=ignore, tol=0.01)
        if q is not None:
            break
    else:
        return "no way there from here"
    entry["stood_again"] = again
    js = q[hand][:-2]  # the arm's own way of reaching each pose, checked against what stands around
    if r.arm_to(hand, js[0]):
        r.move_hands({hand: dig[0]}, 0.5, joints={hand: js[0]})
    else:
        entry["unplanned_approach"] = r.last_unreachable
        level = (np.array([dig[0][0][0], dig[0][0][1], max(dig[0][0][2] + 0.10, float(r.tcp_pose(hand)[0][2]))]), dig[0][1])
        r.move_hands({hand: level}, 1.5, steps=3)
        r.move_hands({hand: dig[0]}, 1.0, steps=3)
    for _ in range(2):  # nose down, it turns a few degrees in the fingers: aim with how it is held now
        if s.look(ctx) < 0.004:
            break
        dig, rise, top = lane.poses(t, s, sink)
        q = r.reachable_here({hand: dig + rise + [top] + spare()}, ignore=ignore, tol=0.01)
        if q is None:
            entry["held_otherwise_out_of_reach"] = True  # digging with the old aim would miss, or press on the rim
            r.move_hands({hand: (dig[0][0] + [0, 0, 0.10], r.tcp_pose(hand)[1])}, 1.0, steps=3)
            return "no way there from here"
        js = q[hand][:-2]
        if not _ease(r, hand, dig[0], js[0]):
            return "no way there from here"
    h = lane.h + t.yaw
    if hasattr(ctx, "truth") and sees(ctx):  # for the record only
        entry["truly_off_mm_mm_deg"] = {t.item: ctx.world.miss(t.item), scoop: ctx.world.miss(scoop)}
    done = []
    for up in (0.0, 0.006):
        if up:  # the tines caught on the tray's floor: out the way it came in, look how it sits in the fingers now, a bit higher
            entry["jammed"] = True
            for q, j in reversed(done):
                r.move_hands({hand: q}, 0.8, steps=2, correct=0, joints={hand: j})
            r.wait(0.5)
            s.look(ctx)
            dig, rise, top = lane.poses(t, s, sink, up)
            q = r.reachable_here({hand: dig + rise + [top] + spare()}, ignore=ignore, tol=0.01)
            if q is None:
                return "no way there from here"
            js = q[hand][:-2]
            if not _ease(r, hand, dig[0], js[0]):
                return "no way there from here"
        lag, done = 0.0, [(dig[0], js[0])]
        for q, j in zip(dig[1:], js[1:]):  # slowly, and let the hand catch up: the litter can hold a weak wrist back
            lag = max(lag, _push(r, hand, done[-1], (q, j)))
            if lag > (HELD_BACK if up else JAMMED):
                break
            done.append((q, j))
            r.wait(0.3)
        if lag <= JAMMED:
            break
    if lag > HELD_BACK:  # caught again. Pushing on would bend the scoop round in the fingers and press the hand on the tray: out the way it came in
        entry["lag_mm"] = round(1000 * lag, 1)
        for q, j in reversed(done):
            r.move_hands({hand: q}, 1.0, steps=2, correct=0, joints={hand: j})
        return "held back" if holding_checks(ctx, scoop, [hand])[0].passed else "dropped the scoop"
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
    full = _on_scoop(ctx, s)
    if sees(ctx):
        entry["saw_something"], entry["truly_something"] = full, any(ctx.truth.touching(i, scoop) for i in ctx.truth.loose_objects())  # for the record only
    if full is False:
        return "nothing on the scoop" if lag < HELD_BACK else "held back"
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
    # by how far the joints turn too: half a turn of the shoulder in a second flung a lump off
    far, turn = np.linalg.norm(over[0][0] - r.tcp_pose(hand)[0]), np.abs(np.asarray(js[0])[1:] - r.arm_joints(hand)[1:]).max()
    r.move_hands({hand: over[0]}, 1.5 + float(max(3.0 * far, 2.0 * turn)), steps=10, correct=1, joints={hand: js[0]})
    r.move_hands({hand: over[1]}, 1.5, steps=4, correct=1, joints={hand: js[1]})
    r.move_hands({hand: over[2]}, 2.0, steps=6, correct=0, joints={hand: js[2]})  # slowly: it should slide, not fly
    d = over[2][0]
    for _ in range(4):  # tap it off
        r.move_hands({hand: (d + [0, 0, 0.012], over[2][1])}, 0.12, correct=0)
        r.move_hands({hand: (d, over[2][1])}, 0.12, correct=0)
    r.wait(0.4)
    r.move_hands({hand: over[1]}, 1.5, steps=4, correct=0)
    r.move_hands({hand: over[0]}, 0.8, steps=2, correct=0)
    # Look only once the scoop is clear of the container: through its slots the camera sees what lies in there
    _tuck_scoop(ctx, s, hand, ignore)
    left = _on_scoop(ctx, s, container)
    if sees(ctx):
        entry["truly_left_on_it"] = any(ctx.truth.touching(i, scoop) for i in ctx.truth.loose_objects())
    return "stuck to the scoop" if left else "tipped" if full else "hidden, tipped"
