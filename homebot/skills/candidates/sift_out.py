"""Candidate: sift lumps out of a tray of loose grains with a slotted scoop."""

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.robot import rot_about
from homebot.skills.manipulation import _tool_hand_pose, carried_bodies, drive, holding_checks, item_bodies, park_idle


def _tilt(heading, deg):
    """Scoop orientation: pointing along `heading` (rad), nose `deg` below level."""
    return rot_about([0, 0, 1], heading) @ rot_about([0, 1, 0], np.radians(deg))


class _Scoop:
    def __init__(self, ctx, item, hand):
        self.rel = ctx.memory["tool_in_hand"][hand]["rel"]
        b = ctx.tools.feature(item, "basket")
        self.tip = np.array([b["tip_x"], 0.0, b["floor_z"]])
        self.mid = np.array([(b["tip_x"] + b["back_x"]) / 2, 0.0, b["floor_z"]])

    def hand(self, at, heading, deg, point="tip"):
        """Hand pose that puts the scoop's tip (or the middle of its basket) at `at`."""
        R = _tilt(heading, deg)
        return _tool_hand_pose(self.rel, np.asarray(at, float) - R @ getattr(self, point), R)


def _stroke(s, c, half, heading, ahead, surface, floor):
    """Hand poses for one scoop: nose down in behind the lump, forward along the tray's floor
    under it, then turn the nose up through the bed about the hand, which stays above the rim."""
    u = np.array([np.cos(heading), np.sin(heading), 0.0])
    at = lambda along, z: np.array([c[0], c[1], 0.0]) + u * along + [0, 0, z]  # noqa: E731
    r = float(half)
    low = floor + 0.007
    end = min(0.080, ahead - 0.010)
    dig = [s.hand(at(-r - 0.050, surface + 0.03), heading, 38), s.hand(at(-r - 0.022, low), heading, 38),
           s.hand(at(min(0.0, end), low), heading, 32), s.hand(at(end, low), heading, 30)]
    pivot = dig[-1][0] - _tilt(heading, 30) @ (s.rel[0] - s.tip)  # tip position at the end of the push
    grip = pivot - _tilt(heading, 30) @ s.tip  # scoop's own origin: stays about where it is while the nose comes up
    rise = []
    for deg, up in ((18, 0.004), (6, 0.008), (-8, 0.014)):
        R = _tilt(heading, deg)
        rise.append(_tool_hand_pose(s.rel, grip + [0, 0, up], R))
    top = (rise[-1][0] + [0, 0, 0.05], rise[-1][1])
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
        entry["result"] = _one(ctx, s, left[0], tray, scoop, container, hand, shakes, tries.get(left[0], 0), entry)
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


def _one(ctx, s, lump, tray, scoop, container, hand, shakes, attempt, entry):
    r = ctx.robot
    ignore = item_bodies(ctx, scoop) + tuple(ctx.world.loose_objects())
    c, _ = ctx.world.pose(lump)
    half = max(ctx.tools.get(lump)["size_m"][:2]) / 2
    mid, hs, Rt = ctx.world.container_opening(tray)
    base_z = float(ctx.world.pose(tray)[0][2])
    lit = ctx.tools.get(tray)["litter"]
    surface, floor = base_z + lit["surface_z"], base_z + lit["floor_z"]
    loc = (Rt.T @ (c - mid))[:2]

    def room(h):  # distance from the lump to the tray's wall along heading h
        u = (Rt.T @ [np.cos(h), np.sin(h), 0.0])[:2]
        with np.errstate(divide="ignore"):
            t = np.where(np.abs(u) < 1e-6, 9.0, (np.sign(u) * hs - loc) / np.where(np.abs(u) < 1e-6, 1.0, u))
        return float(np.min(t))

    toward = float(np.arctan2(*(c[:2] - np.array(r.base_pose()[:2]))[::-1]))
    heads = [h for h in np.radians(np.arange(0, 360, 30)) + float(np.arctan2(Rt[1, 0], Rt[0, 0]))
             if room(h) > half + 0.022 and room(h + np.pi) > half + 0.055]
    heads.sort(key=lambda h: -np.cos(h - toward))
    heads = heads[attempt % max(1, len(heads)):] + heads[:attempt % max(1, len(heads))]
    plan = None
    for h in heads[:7]:
        dig, rise, top = _stroke(s, c, half, h, room(h), surface, floor)
        plan = r.plan({hand: dig + rise + [top]}, near=dig[2][0][:2], ignore=ignore, tol=0.01, carried=carried_bodies(ctx),
                      radii=(0.38, 0.46, 0.54))
        if plan is not None:
            break
    if plan is None:
        return "no way to reach it"
    entry["heading_deg"] = round(float(np.degrees(h)))
    if drive(ctx, plan.base, "to the tray"):
        return "base stopped"
    level = (np.array([dig[0][0][0], dig[0][0][1], max(dig[0][0][2] + 0.10, float(r.tcp_pose(hand)[0][2]))]), dig[0][1])
    r.move_hands({hand: level}, 1.5, steps=3)
    r.move_hands({hand: dig[0]}, 1.0, steps=3)
    r.move_hands({hand: dig[1]}, 1.0, steps=2, correct=1)
    r.move_hands({hand: dig[2]}, 1.0, steps=3, correct=0)
    r.move_hands({hand: dig[3]}, 1.0, steps=3, correct=0)
    for q in rise:
        r.move_hands({hand: q}, 0.7, steps=1, correct=0)
    r.move_hands({hand: top}, 0.8, steps=2, correct=1)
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
    best = None
    b0 = r.base_pose()
    for hd in sorted(np.radians(np.arange(0, 360, 45)) + h, key=lambda a: -np.cos(a - np.arctan2(cc[1] - b0[1], cc[0] - b0[0]))):
        over = [s.hand(cc + [0, 0, 0.14], hd, -8, "mid"), s.hand(cc + [0, 0, 0.09], hd, 25, "mid"), s.hand(cc + [0, 0, 0.075], hd, 57, "mid")]
        qs = r.reachable_here({hand: over}, ignore=ignore, tol=0.012)
        if qs is not None:
            best = (0.0, over, None)
            break
        plan = r.plan({hand: over}, near=over[0][0][:2], ignore=ignore, tol=0.012, carried=carried_bodies(ctx), radii=(0.38, 0.46, 0.54))
        if plan is not None:
            best = (plan.travel, over, plan)
            break
    if best is None:
        return "no way to the container"
    _, over, plan = best
    if plan is not None and drive(ctx, plan.base, "to the container, with the lump on the scoop"):
        return "base stopped"
    ctx.memory["last_tip"] = over
    r.move_hands({hand: over[0]}, 2.0, steps=6)
    r.move_hands({hand: over[1]}, 0.8, steps=2, correct=0)
    r.move_hands({hand: over[2]}, 0.8, steps=2, correct=0)
    d = over[2][0]
    for _ in range(4):  # tap it off
        r.move_hands({hand: (d + [0, 0, 0.012], over[2][1])}, 0.12, correct=0)
        r.move_hands({hand: (d, over[2][1])}, 0.12, correct=0)
    r.wait(0.4)
    ok = ctx.world.inside(lump, container)
    r.move_hands({hand: over[1]}, 0.6, steps=2, correct=0)
    r.move_hands({hand: over[0]}, 0.6, steps=2, correct=0)
    return "in the container" if ok else "missed the container" if not ctx.world.touching(lump, scoop) else "stuck to the scoop"
