"""Small things on a counter, table or shelf: whether the robot may and can move one, moving it aside, and putting it
back exactly where it stood. For chores that need the surface free (dusting, wiping).

    yes, why = can_move(ctx, "candle")                          # why: one of home_objects.CODES, and words
    run_skill(ctx, "set_aside", {"item": "candle", "surface": "dresser"})   # somewhere else on the same top
    run_skill(ctx, "set_aside", {"item": "candle", "surface": "table"})     # or on another one
    run_skill(ctx, "set_back", {"item": "candle"})              # outputs: off_mm, off_deg

One hand does it, straight from above, and the other may hold a tool. Tops go by name: the `surfaces.Top`s in
ctx.memory["tops"], else the entries of the house tool list that have a "top".
"""

from __future__ import annotations

import math

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.skills.tidy import _hangs, _held, _put, closing_in, pick_up
from homebot.surfaces import Thing, Top

MAX_KG = 0.8  # one pinched hand, with friction 0.5 and some margin. An estimate
WIDE = 0.012  # m the fingers need more than the thing is wide
ABOVE = 0.30  # m over a thing that the hand and wrist need, coming from above
REASONS = ("fixed", "too_heavy", "too_wide", "fragile", "hot_or_plugged_in", "out_of_reach")


def tops(ctx) -> dict:
    if "tops" not in ctx.memory:
        ctx.memory["tops"] = {k: Top(k, tuple(e["top"]["center"]), tuple(e["top"]["half_size"]), e["top"].get("yaw", 0.0), e["top"].get("ceiling"))
                              for k, e in ctx.tools.items.items() if "top" in e}
    return ctx.memory["tops"]


def top_of(ctx, item):
    """The top a thing stands on, by where it is now, or None."""
    p, _ = ctx.world.pose(item)
    low = float(ctx.world.surface_points(item)[:, 2].min())
    for t in tops(ctx).values():
        if np.all(np.abs(t.local(p)) <= np.add(t.half, 0.02)) and abs(low - t.center[2]) < 0.04:
            return t
    return None


def can_move(ctx, item, hand="right"):
    """(may and can be moved, why not: (code, words)). The person's answer in the map (ctx.memory["home"], a
    home_objects.Home, ids in ctx.memory["home_ids"]) goes before the household's list, but not before what is too heavy or wide."""
    e = ctx.tools.get(item)
    home, known = ctx.memory.get("home"), ctx.memory.get("home_ids", {}).get(item)
    says = home.may_move(known, default="none") if home is not None and known is not None else "none"
    if says in ("no", "ask"):
        return False, ("asked_not_to", "the person wants it left alone" if says == "no" else "the person wants to be asked first")
    fixed = next((e[k] for k in ("why_not", "stays") if e.get(k)), None) or ("hot_or_plugged_in" if e.get("plugged") else "fragile" if e.get("fragile") else None)
    if fixed is None and e.get("kind") == "fixture":
        fixed = "fixed"
    if fixed and says != "yes":
        return False, (fixed if fixed in REASONS else "fixed", fixed.replace("_", " "))
    kg = e.get("kg", e.get("mass_kg"))
    if kg is not None and kg > MAX_KG:
        return False, ("too_heavy", f"{kg:.1f} kg ({kg * 2.205:.1f} lb)")
    grip = e.get("grip_m", min(e["size_m"][:2]))
    if grip > ctx.robot.max_opening - WIDE:
        return False, ("too_wide", f"{100 * grip:.0f} cm ({grip / 0.0254:.1f} in), the hand opens {100 * ctx.robot.max_opening:.0f} cm")
    top = top_of(ctx, item)
    if top is not None and top.ceiling is not None and top.ceiling < e["size_m"][2] + ABOVE:
        return False, ("out_of_reach", "the board above leaves no room for a hand from above")
    return True, ("", "")


def _standing(ctx, top, but):
    """Outlines of what stands on a top, as upright boxes round what the robot sees of each thing."""
    out = []
    for k in ctx.world.loose_objects():
        P = ctx.world.surface_points(k)
        if k == but or abs(P[:, 2].min() - top.center[2]) > 0.05:
            continue
        L = top.local(P[:, :2])
        lo, hi = L.min(0), L.max(0)
        if np.all(lo < top.half) and np.all(hi > np.negative(top.half)):
            out.append(Thing(k, tuple(top.world((lo + hi) / 2)), tuple((hi - lo) / 2), top.yaw, float(P[:, 2].max() - top.center[2])))
    return out


def _over(ctx, top, most=0.27):
    """How high the things rise that stay where they are on a top and are low enough to be carried over. Taller ones are gone round."""
    if top.ceiling is not None:
        return 0.0
    loose, tall = set(ctx.world.loose_objects()), 0.0
    for k, e in ctx.tools.items.items():
        if k in loose or "stays" not in e or not ctx.world.bodies(k):
            continue
        P = ctx.world.surface_points(k)
        h = float(P[:, 2].max() - top.center[2])
        if abs(P[:, 2].min() - top.center[2]) < 0.05 and h <= most and (np.abs(top.local(P[:, :2]).mean(0)) < top.half).all():
            tall = max(tall, h)
    return tall


def places(ctx, item, top, keep_clear=None, gap=0.05, step=0.03, margin=0.015):
    """[(x, y)] of the thing's middle where it stands free, turned as it is now, best first: away from the cells that
    still need work (keep_clear: points in the world), and not in front of them, where the tool comes in."""
    P = ctx.world.surface_points(item)
    L = top.local(P[:, :2])
    half, mid = (L.max(0) - L.min(0)) / 2, (L.max(0) + L.min(0)) / 2
    room = np.array(top.half) - half - margin
    if (room < 0).any():
        return []
    X, Y = np.meshgrid(np.arange(-room[0], room[0] + 1e-6, step), np.arange(-room[1], room[1] + 1e-6, step), indexing="ij")
    Q = np.stack([X.ravel(), Y.ravel()], -1)
    ok = np.ones(len(Q), bool)
    for t in _standing(ctx, top, item):
        d = np.maximum(np.abs(Q - top.local(t.xy)) - half - t.half, 0)
        ok &= np.hypot(d[:, 0], d[:, 1]) > gap
    Q = Q[ok]
    if not len(Q):
        return []
    cost = 0.2 * np.hypot(*(Q - mid).T)
    if keep_clear is not None and len(keep_clear):
        K = top.local(np.asarray(keep_clear, float)[:, :2])
        d = np.abs(Q[:, None] - K[None]) - half
        near = (np.hypot(*np.moveaxis(np.maximum(d, 0), -1, 0)) < 0.06).sum(1)
        front = ((d[..., 0] < 0.05) & (Q[:, None, 1] < K[None, :, 1])).sum(1)
        cost = cost + 2.0 * near / len(K) + 1.0 * front / len(K) + 0.05 * (near > 0)
    out = []
    for i in np.argsort(cost):
        if all(np.hypot(*(Q[i] - Q[j])) > 0.07 for j in out):  # a few that are not next to each other
            out.append(i)
    return [tuple(top.world(Q[i])) for i in out]


def _to(ctx, item, spots, yaw, top, label, turns=(0.0,)):
    """Put the held thing down with its own origin at one of spots, turned to yaw (or that much further)."""
    p, R = ctx.world.pose(item)
    m0, goals = _hangs(ctx, item)[0] - p, []
    for more in turns:
        turn = yaw + more - math.atan2(R[1, 0], R[0, 0])
        c, s = math.cos(turn), math.sin(turn)
        goals += [(x + c * m0[0] - s * m0[1], y + s * m0[0] + c * m0[1], float(top.center[2]), turn) for x, y in spots]
    tall = max([t.height for t in _standing(ctx, top, item)] or [0.0])
    # the thing is swung in on the way there: a mug came in exactly as high as a knife block and pushed against it
    return _put(ctx, item, goals, max(min(0.06 + tall, 0.25), 0.06 + _over(ctx, top)), 0.003, label)


def _lift(ctx, item, hand, top, avoid=None):
    over = _over(ctx, top)
    up = max(0.30, over + 0.06 + ctx.tools.get(item)["size_m"][2] if over else 0.0)
    return pick_up(ctx, item, hand, carry_height=max(0.9, float(top.center[2]) + up), choosy=True, avoid=avoid)


@skill(start="one hand is empty and the thing stands on a known top", success="the thing stands elsewhere on a top, upright, where it is not in the way",
       recovery="leave it and work round it", hands="one", status="candidate", tags=("tidy",))
def set_aside(ctx, item: str, surface: str, keep_clear: list | None = None, hand: str = "right"):
    """Move a small thing out of the way: to a free place on `surface` (the top it stands on, or another one). It
    remembers where the thing stood, for set_back. keep_clear: points (x, y) that it must not stand on or in front of."""
    yes, why = can_move(ctx, item, hand)
    if not yes:
        return SkillResult(False, [Check("may_be_moved", False, why[0], source="robot", detail=why[1])], f"aside:{why[0]}")
    here, top = top_of(ctx, item), tops(ctx)[surface]
    if here is None:
        return SkillResult(False, [Check("stands_on_a_top", False, source="robot")], "start:not_on_a_top")
    p0, R0 = ctx.world.pose(item)
    yaw0 = math.atan2(R0[1, 0], R0[0, 0])
    spots = places(ctx, item, top, keep_clear)
    if not spots:
        return SkillResult(False, [Check("room_on_surface", False, surface, source="robot")], "aside:no_room")
    res = _lift(ctx, item, hand, here)
    if not res.ok:
        return res
    p0, R0 = ctx.memory["picked_from"][item]  # seen from close by, so better than what it knew before
    yaw0 = math.atan2(R0[1, 0], R0[0, 0])
    ctx.memory.setdefault("handled", []).append(item)
    ctx.memory.setdefault("stood", {}).setdefault(item, {"pos": [float(v) for v in p0], "yaw": yaw0, "top": here.name})
    fail = _to(ctx, item, spots[:20], yaw0, top, f"aside on {surface}", turns=(0.0, math.pi, 0.25, -0.25))
    if fail:
        if _held(ctx, item) is not None and _to(ctx, item, [p0[:2]], yaw0, here, "back where it stood") is None:
            ctx.memory["stood"].pop(item)
        return fail
    return _placed(ctx, item, top, None, "aside:")


@skill(start="set_aside moved the thing and the hand is empty", success="the thing stands within 2 cm and 15 degrees of where it stood",
       recovery="try again; if it still fails, leave it where it is and say so", hands="one", status="candidate", tags=("tidy",))
def set_back(ctx, item: str, hand: str = "right"):
    """Put a thing that was set aside back where it stood, turned as it was. Outputs off_mm and off_deg."""
    f = ctx.memory.get("stood", {}).get(item)
    if f is None:
        return SkillResult(False, [Check("start_was_set_aside", False, source="robot")], "start:unknown_place")
    top = tops(ctx)[f["top"]]
    if _held(ctx, item) is None:
        res = _lift(ctx, item, hand, top_of(ctx, item) or top, f.get("no_use"))
        if not res.ok:
            return res
    round_ = ctx.tools.get(item).get("round")  # then any turn is as good, and the arm may only manage some of them
    fail = _to(ctx, item, [f["pos"][:2]], f["yaw"], top, "where it stood", turns=[k * math.pi / 6 for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6)] if round_ else (0.0,))
    if fail:  # held like this it doesn't go back: put it down turned as it belongs, so that the next try can hold it another way
        if _held(ctx, item) is not None:
            f.setdefault("no_use", []).append(closing_in(ctx.robot.tcp_pose(hand)[1], 1) - closing_in(ctx.world.pose(item)[1]))
            put_anywhere(ctx, item)
        return fail
    res = _placed(ctx, item, top, f, "back:")
    if res.ok:
        ctx.memory["stood"].pop(item)
    return res


def put_anywhere(ctx, item):
    """Free the hand: put the thing down at any free place on the top where it stood, or on another one. Returns whether that worked."""
    all_, f = tops(ctx), ctx.memory.get("stood", {}).get(item, {})
    for top in sorted(all_.values(), key=lambda t: t.name != f.get("top")):
        spots = places(ctx, item, top)
        if spots and _to(ctx, item, spots[:30], f.get("yaw", 0.0), top, f"down on {top.name}", turns=(0.0, math.pi / 2, math.pi, -math.pi / 2)) is None:
            return True
    return False


def _placed(ctx, item, top, f, label):
    p, R = ctx.world.pose(item)
    checks = [Check("upright", bool(R[2, 2] > 0.95), round(float(R[2, 2]), 2), 0.95, "sim_state", real_robot="head camera"),
              Check("on_top", top_of(ctx, item) is top, top.name, None, "sim_state", real_robot="head camera")]
    out = {}
    if f is not None:
        out["off_mm"] = round(1000 * float(np.hypot(*(p[:2] - np.array(f["pos"][:2])))))
        out["off_deg"] = round(math.degrees(abs((math.atan2(R[1, 0], R[0, 0]) - f["yaw"] + math.pi) % (2 * math.pi) - math.pi)))
        checks += [Check("off_mm", out["off_mm"] <= 20, out["off_mm"], 20, "sim_state", real_robot="head camera"),
                   Check("off_deg", out["off_deg"] <= 15 or bool(ctx.tools.get(item).get("round")), out["off_deg"], 15, "sim_state", real_robot="head camera")]
    home, known = ctx.memory.get("home"), ctx.memory.get("home_ids", {}).get(item)
    if home is not None and known is not None:
        home.moved(known, pos=[float(v) for v in p], on=top.name)
    return SkillResult.from_checks(checks, label, out)
