"""Where to stand to reach straight down with one hand, quickly.

Both robots carry each arm on a vertical lift, so once the hand points straight down over a
thing, going down to it and up again needs only the lift: the arm keeps one shape. This keeps
a table, per hand, of arm shapes with the hand pointing straight down (where the TCP is as seen
from the base, and which way the fingers open), and turns "TCP here, fingers opening this way,
between these heights" into base positions, nearest first. Nothing is searched by IK, and
the vertical moves can't jump to another arm shape.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

import grasping as g

SIDE = {"right": "r", "left": "l"}


class DownReach:
    def __init__(self, robot):
        self.r, self.m = robot, robot.m
        self.table = {}

    def _build(self, hand):
        m, c, s = self.m, self.r.ctrl, SIDE[hand]
        d = mujoco.MjData(m)
        d.qpos[:] = self.r.d.qpos
        g._set_base(m, d, 0, 0, 0)
        adr, jid = np.array(c.qadr[s]), c.jids[s]
        lo, hi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]
        site = m.site(f"{s}_tcp").id
        free = [np.linspace(lo[k] * 0.97, hi[k] * 0.97, n) for k, n in ((1, 11), (2, 13), (3, 13))]
        rolls = np.linspace(lo[5], hi[5], 5)

        def fk(q):
            d.qpos[adr] = q
            mujoco.mj_kinematics(m, d)
            return d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()

        rows = []
        for a in free[0]:
            for b in free[1]:
                for e in free[2]:
                    # the fifth joint tips the hand: find where it points straight down
                    q = np.array([0.0, a, b, e, 0.0, 0.0])
                    best = None
                    z = []
                    ts = np.linspace(lo[4], hi[4], 7)
                    for t in ts:
                        q[4] = t
                        z.append(-fk(q)[1][2, 2])
                    k = int(np.argmax(z))
                    l_, h_ = ts[max(k - 1, 0)], ts[min(k + 1, 6)]
                    for _ in range(12):  # ternary search on "how far down it points"
                        t1, t2 = l_ + (h_ - l_) / 3, h_ - (h_ - l_) / 3
                        q[4] = t1
                        z1 = -fk(q)[1][2, 2]
                        q[4] = t2
                        z2 = -fk(q)[1][2, 2]
                        l_, h_ = (l_, t2) if z1 > z2 else (t1, h_)
                    q[4] = (l_ + h_) / 2
                    p, R = fk(q)
                    if -R[2, 2] < 0.9998 or p[0] < 0.10:  # in front of the front wheels only
                        continue
                    for roll in rolls:
                        q[5] = roll
                        p, R = fk(q)
                        rows.append(np.r_[p, math.atan2(R[1, 1], R[0, 1]), q])
        self.table[hand] = np.array(rows).reshape(-1, 10)


def table(robot, hand):
    if not hasattr(robot, "_down"):
        robot._down = DownReach(robot)
    if hand not in robot._down.table:
        robot._down._build(hand)
    return robot._down.table[hand]


def carry_shape(robot, hand, held_radius=0.12, z=1.0):
    """The straight-down arm shape that sticks out least around the base with the hand at height
    z, keeping what it holds (a disc of held_radius) off the robot's front and the other arm."""
    if not hasattr(robot, "_carry"):
        robot._carry = {}
    if hand in robot._carry:
        return robot._carry[hand]
    T, m, c, s = table(robot, hand), robot.m, robot.ctrl, SIDE[hand]
    d2, adr = mujoco.MjData(m), np.array(c.qadr[s])
    lift = m.jnt_range[c.jids[s][0]]
    links = [m.body(f"link_{s}{k}").id for k in ("2", "3", "4", "5", "6")]
    sel = np.flatnonzero((T[:, 0] > 0.12 + held_radius) & (T[:, 0] < 0.75) & (np.abs(T[:, 1]) < 0.35)
                         & (z - T[:, 2] > lift[0]) & (z - T[:, 2] < lift[1]))
    best = None
    for k in sel:
        d2.qpos[:] = robot.d.qpos
        g._set_base(m, d2, 0, 0, 0)
        d2.qpos[adr] = np.r_[z - T[k, 2], T[k, 5:]]
        mujoco.mj_kinematics(m, d2)
        P = np.r_[d2.xpos[links][:, :2], [T[k, :2]]]
        out = max(P[:, 0].max() + 0.05, T[k, 0] + held_radius) + 1.5 * max(np.abs(P[:, 1]).max() - 0.24, 0) + 0.5 * max(np.abs(T[k, 1]) + held_radius - 0.27, 0)
        if best is not None and out >= best[0]:
            continue
        mujoco.mj_forward(m, d2)
        if g.robot_collisions(m, d2, (), self_collide=True) and any(a.startswith("link") and b.startswith(("link", "base")) for a, b in g.robot_collisions(m, d2, (), self_collide=True)):
            continue
        if robot.self_room(d2)[0] < 0.015:
            continue
        best = (out, {"q": T[k, 5:].copy(), "z0": float(T[k, 2]), "tcp": T[k, :2].copy()})
    robot._carry[hand] = None if best is None else best[1]
    return robot._carry[hand]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def plan_down(robot, hand, options, ignore=(), carried=(), max_checks=600, max_routes=8, stats=None, floor_points=None, avoid=()):
    """The cheapest way found to do one of `options`: a list of dicts with xy, yaw (the way the
    fingers open), z_low, z_high, an optional cost (m of driving it is worth avoiding) and
    either_way (default True: the hand may as well arrive turned half round) and clear
    (x, y, radius: a disc of floor that must be free of the base, for what is set down there; or several of them, for a long thing).
    Returns {"base", "q" (arm joints 2 to 6), "z0" (TCP height at lift 0), "option"} or None.
    `ignore`: bodies the hand may touch (the thing itself). `floor_points` (n, 2 or 3): points on
    loose things the base must not stand on, to rule out most places at once. `avoid`: base poses that didn't work, not to go near again."""
    T, m, c, s = table(robot, hand), robot.m, robot.ctrl, SIDE[hand]
    stats = {} if stats is None else stats
    lift_lo, lift_hi = m.jnt_range[c.jids[s][0]]
    b0 = np.array(robot.base_pose())
    rows = []
    for i, o in enumerate(options):
        for flip in (0.0, np.pi) if o.get("either_way", True) else (0.0,):
            yaw = _wrap(o["yaw"] - T[:, 3] + flip)
            cs, sn = np.cos(yaw), np.sin(yaw)
            x, y = o["xy"][0] - (cs * T[:, 0] - sn * T[:, 1]), o["xy"][1] - (sn * T[:, 0] + cs * T[:, 1])
            fits = (o["z_low"] - T[:, 2] >= lift_lo + 0.003) & (o["z_high"] - T[:, 2] <= lift_hi - 0.003)
            dist = np.hypot(x - b0[0], y - b0[1])
            head = np.where(dist > 0.05, np.arctan2(y - b0[1], x - b0[0]), yaw)
            t1 = np.minimum(np.abs(_wrap(head - b0[2])) + np.abs(_wrap(yaw - head)), np.abs(_wrap(head + np.pi - b0[2])) + np.abs(_wrap(yaw - head - np.pi)))
            low = dist + 0.3 * t1 + o.get("cost", 0.0)
            if o.get("clear") is not None:  # what is set down there must end up clear of the base
                from .simple_env import CHASSIS

                (x0, x1), (y0, y1) = CHASSIS
                for px, py, rad in np.reshape(o["clear"], (-1, 3)):
                    u, v = cs * (px - x) + sn * (py - y), -sn * (px - x) + cs * (py - y)
                    gap = np.hypot(np.maximum(np.maximum(x0 - u, u - x1), 0), np.maximum(np.maximum(y0 - v, v - y1), 0))
                    fits &= gap > rad + 0.04
            k = np.flatnonzero(fits)
            rows.append(np.c_[low[k], x[k], y[k], yaw[k], k, np.full(len(k), i)])
    rows = np.concatenate(rows) if rows else np.zeros((0, 6))
    stats["shapes"] = len(rows)
    rows = rows[np.argsort(rows[:, 0])]
    if floor_points is not None and len(floor_points) and len(rows):
        from .simple_env import CHASSIS

        (x0, x1), (y0, y1) = CHASSIS
        ok = np.ones(len(rows), bool)
        cs, sn = np.cos(rows[:, 3]), np.sin(rows[:, 3])
        for px, py in np.unique(np.round(np.asarray(floor_points)[:, :2] / 0.03) * 0.03, axis=0):
            dx, dy = px - rows[:, 1], py - rows[:, 2]
            u, v = cs * dx + sn * dy, -sn * dx + cs * dy
            ok &= ~((u > x0 - 0.06) & (u < x1 + 0.06) & (v > y0 - 0.06) & (v < y1 + 0.06))
        stats["on loose things"] = int((~ok).sum())
        rows = rows[ok]
    nav = getattr(robot, "navigator", None)
    if nav is not None and len(rows):  # only places the base can get to, in the order of how far that is
        nav.survey(robot, carried)
        cost = np.array([o.get("cost", 0.0) for o in options])
        cells = {}
        for n, r in enumerate(rows):
            key = (round(r[1] / 0.05), round(r[2] / 0.05), round(r[3] / 0.15))
            if key not in cells:
                cells[key] = nav.lower_bound(*r[1:4])
            rows[n, 0] = cells[key] + cost[int(r[5])]
        stats["can't get there"] = int(np.isinf(rows[:, 0]).sum())
        stats["way"] = [len(nav.dist), *(f"{' '.join(k)} {v}" for k, v in sorted(nav.last.get("by", {}).items(), key=lambda k: -k[1])[:5])]  # where it can get to, and what is most in the way
        rows = rows[np.isfinite(rows[:, 0])]
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
    failed = {}  # places where the arm hit something: a few tries each, then elsewhere
    d2 = mujoco.MjData(m)
    adr = np.array(c.qadr[s])
    here, there = (robot.tcp_pose(h)[0] for h in (hand, "left" if hand == "right" else "right"))
    at = {b: robot.d.xpos[m.body(b).id] for b in carried}
    along = tuple(b for b in carried if b not in ignore and np.linalg.norm(at[b] - there) < np.linalg.norm(at[b] - here))  # what the other hand holds goes with the base
    held = tuple(b for b in carried if b not in along)
    other = {f"link_{SIDE[h]}{k}" for h in SIDE if h != hand for k in ("5", "6", "7l", "7r")}
    adr_along = robot._moving(along)[1] if along else []
    checks = routes = 0
    start_near = robot.near_things(tuple(b0), carried)
    best = None
    tried = [tuple(a) for a in avoid]
    for low, x, y, yaw, k, i in rows:
        if best is not None and low >= best["cost"] - 0.3:
            break
        if checks >= max_checks or routes >= max_routes:
            break
        if any(np.hypot(x - a, y - b) < 0.15 and abs(_wrap(yaw - e)) < 0.35 for a, b, e in tried):
            continue  # near a place whose route failed or that was already good
        if robot.keep_out is not None and robot.keep_out(x, y, yaw):
            stats["keep_out"] = stats.get("keep_out", 0) + 1
            continue
        cell = (round(x / 0.12), round(y / 0.12), round(yaw / 0.3))
        if failed.get(cell, 0) >= 6:
            continue
        checks += 1
        o, row = options[int(i)], T[int(k)]
        d2.qpos[:] = robot.d.qpos
        g._set_base(m, d2, x, y, yaw)
        if adr_along:
            robot._with_base(d2, adr_along, (x, y, yaw))
        d2.qpos[adr[1:]] = row[5:]
        bad = None
        for z in np.linspace(o["z_high"], o["z_low"], 4):
            d2.qpos[adr[0]] = z - row[2]
            mujoco.mj_forward(m, d2)
            hits = g.robot_collisions(m, d2, ignore, touch_ok=(), self_collide=True)
            if adr_along:
                hits = [h for h in hits if not (h[0] in other and h[1].startswith(along))]
            if hits:
                bad = "hits " + " ".join(hits[0])
                break
            if z == o["z_low"] or z == o["z_high"]:
                room, who = robot.self_room(d2)
                if room < 0.012:
                    bad = "self " + " ".join(who)
                    break
                if robot.bump_force is not None:  # it goes by its own eyes: the arm keeps off things by more than they can be out of place
                    near = robot.arm_near(d2, ignore)
                    if near:
                        bad = "close " + " ".join(near)
                        break
        if bad:
            failed[cell] = failed.get(cell, 0) + 1
            stats[bad] = stats.get(bad, 0) + 1
            continue
        base = (float(x), float(y), float(yaw))
        near = robot.near_things(base, carried)  # the arm as it is now must fit there too
        if any(dist < start_near.get(p, 1.0) - 0.005 for p, dist in near.items()):
            stats["no room to arrive"] = stats.get("no room to arrive", 0) + 1
            failed[cell] = failed.get(cell, 0) + 1
            continue
        if robot.arm_way(hand, {"z0": float(row[2]), "q": row[5:]}, o["z_high"], base=base, held=held, along=along) is None:
            stats["no way for the arm"] = stats.get("no way for the arm", 0) + 1
            stats["arm met"] = getattr(robot, "arm_block", None)
            failed[cell] = failed.get(cell, 0) + 2
            continue
        routes += 1
        route = robot.path_to(*base, carried=carried)
        tried.append(base)
        if route is None:
            stats["no_route"] = stats.get("no_route", 0) + 1
            stats["route_why"] = getattr(getattr(robot, "navigator", None), "last", None)
            continue
        cost = robot.path_cost([tuple(b0)] + route) + o.get("cost", 0.0) + (nav.tight(base) if nav is not None else 0.0)
        if best is None or cost < best["cost"]:
            best = {"cost": cost, "base": base, "q": row[5:].copy(), "z0": float(row[2]), "option": int(i)}
    return best
