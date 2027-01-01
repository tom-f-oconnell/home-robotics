"""Candidates: take a fresh rag, dampen it at the tap without wringing, wipe a flat top with it, drop it in the robot's own tub, and
empty that tub into the hamper. The rags and what is assumed about them: sim/household/cloth.py.

One rag per wipe, none is rinsed or wrung: a rag gets a measured dose of water by how fast it is drawn through a thin stream."""

import json
from functools import lru_cache
from pathlib import Path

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


# ------------------------------------------------------------------ wiping
PRESS_M = 0.0045  # m the roll of cloth is squeezed (it is 14 mm thick): about 3 N (0.7 lbf) on 3 cm2, 10 kPa; wiping tests use 0.7 to 14 kPa
ROLL_M = (0.022, 0.007)  # the cloth bunched under the fingertips: how far its middle is beyond the TCP, and its radius
LANE = 0.024  # m between strokes; a fingertip presses 26 mm
SPEED = 0.22  # m/s
HANG = 0.12  # m, the fingertips this high keep the hanging rag clear of the top; with the hand straight down the arm gets 1 cm higher at most
STAND_Y = -0.105  # m: middle of the base to the front edge, standing flat against the counter
LEAN = (0.30, 0.55, 45.0)


def _wipe_pose(S, x, y, z, turn, flip, up=0.0):
    """TCP pose that lays the rag on the point (x, y) of a top at height z and presses PRESS_M into it. The fingers open away from the robot, so
    that the two loose ends trail back under the finger nearest to it, as under a flat hand. Near the robot the hand points down; further
    out than LEAN[0] from the shoulder (S) it leans over, up to LEAN[2] degrees at LEAN[1]: that is what gains the reach. turn: degrees
    from straight towards the wall, to the right, in which it opens and leans."""
    near, far, most = LEAN
    a = np.radians(most) * np.clip((np.hypot(x - S[0], y - S[1]) - near) / (far - near), 0, 1)
    c, s = np.cos(a), np.sin(a)
    w = np.array([np.sin(np.radians(turn)), np.cos(np.radians(turn))])
    R = tcp_frame(np.array([*(s * w), -c]), [*(-c * w), -s])
    if flip:
        R = np.column_stack([-R[:, 0], -R[:, 1], R[:, 2]])
    return np.array([x, y, z + ROLL_M[1] - PRESS_M + up]) - ROLL_M[0] * R[:, 2] + 0.006 * R[:, 0], R


def lane_poses(S, x, y0, y1, z, turn, flip, edge=True):
    """One stroke from y0 out to y1. At the front edge it starts in front of it, so that the loose ends trail from the first centimetre.
    Returns (poses, how many of them are the way down)."""
    P = lambda y, up=0.0: _wipe_pose(S, x, y, z, turn, flip, up)  # noqa: E731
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

    while left and spots:
        def worth(b):
            return sum(max(0.0, top(x, b) - 0.35) for x in left)

        b = max(spots, key=worth)
        mine = [x for x in left if top(x, b) >= 0.45]
        if not mine:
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
    n = int(np.ceil((hi[0] - lo[0] - 0.026) / LANE))
    xs = [float(x) for x in np.linspace(lo[0] + 0.013, hi[0] - 0.013, n + 1)]
    ignore = item_bodies(ctx, rag)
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
            if fail:
                missed += [(x, float(lo[1]), float(hi[1]), fail.checks[0].value) for x in mine]
                continue
            d_, m_ = _strokes(ctx, hand, mine, blocks, lo[1], hi[1], z, ignore, errs)
            done += d_
            missed += m_
            tuck_rag(ctx, hand)  # high enough to pass over what stands there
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


def _strokes(ctx, hand, xs, blocks, y0, y1, z, ignore, errs):
    """All strokes from one standing place. Returns (metres wiped, [(x, from, to, why) left out]); errs gets the height errors."""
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
            W, n_down = lane_poses(S, x, a, top, z, g["turn"], g["flip"], edge=a < y0 + 0.01)
            got = r.arm_line(hand, W, seed=np.array(g["q"]), ignore=ignore, step=0.02, self_gap=0.012, joint_step=0.5)
            if got:
                return got, n_down, top, g
        return None, 0, a, None

    done, missed = 0.0, []
    for x in xs:
        for a, b in _free_spans(blocks.values(), x, y0, y1 - 0.02, 0.027):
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
            ctx.note("stroke", turn=g["turn"], flip=g["flip"], x=round(x, 3), dx=round(float(x - S[0]), 3), top=round(float(top), 3), err_mm=[round(1000 * e, 1) for e in errs[-int((top - a) / SPEED / dt)::10]])
            done += top - a
            if b - top > 0.01:
                missed.append((x, float(top), float(b), "out of reach"))
            q = r.arm_joints(hand)
            r.move_joint_targets({hand: q + np.r_[HANG - 0.02, np.zeros(len(q) - 1)]}, 0.6)
    return done, missed
