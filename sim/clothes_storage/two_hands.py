"""Both hands take a folded garment by the same edge, side by side, carry it and lay it in
the drawer. One hand lets the garment droop together, so that it lands crumpled (carry_bench.py).
Used by put_away.py --two-hands.

The plan starts from the end: base and arm positions that lay the garment down, then a way for the
arms to turn the garment level in front of the robot without the hands moving relative to
each other, and with the arms like that a place for the base from which they take it off the table.

Nobody holds the drawer while both hands lay the garment down. If it then has to be dragged to
the back, the left hand holds the drawer and the right one drags.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import mujoco
import numpy as np

import put_away as pa
import self_check
from two_hands_reach import L_, R_, both_ik, follow, toed
from two_hands_reach import hit as hit_room

dr, fs, g, al = pa.dr, pa.fs, pa.g, pa.al
X, Y, Z = np.eye(3)
CORNERS = (0.04, 0.08)  # m: the hands are this much closer together than the garment is wide, so each is 2 or 4 cm from a corner
NARROW = 0.09  # closer together than this, the hands don't fit side by side
TILTS, LOWS = (0, 25, 45, 60), (0.022, 0.045, 0.08, 0.12)  # for lay_paths: from above to nearly level, and letting go from higher up
FAR = np.array([0.0, -4.0, 0.0])  # where nothing is in the way, for checking the arms against each other
LIFT = 0.10
LET_GO = 0.010  # m that each finger opens
WRIST_GIVES = 0.55  # rad
APART = 0.010  # m that planned motions keep between any two parts of the robot: arms under load sag and lag behind by some mm
PALM_CLEAR = 0.02  # m: a hand that presses on a garment keeps its palm this much higher than its fingertips
DEEPER = 0.015  # m: a pressing hand may end up this much lower than planned
BACK_OFF = np.array([[0, 0, 0.10], [0, -0.06, 0.08], [0, -0.05, 0.04], [0, 0, 0.05]])
COME_FROM = np.array([[0, -0.08, 0], [0, -0.15, -0.03]])
LEANS = np.radians((0, 12, -12, 24, -24, 36, -36, 50, -50))  # by how much the hands may turn about the held edge while laying: the cloth hinges there


@dataclass
class Plan:
    edge: str
    base: np.ndarray  # while laying
    lay: list  # for each pose of lay_paths up to backing off: [(right, left)] arm targets leading there
    at: int  # index of letting go
    way: int
    apart: float
    turn: list = field(default_factory=list)  # arm targets from level to lay[0]
    pick_base: np.ndarray | None = None
    pick: tuple = ()  # (right, left) with the hands at the garment's edge on the table
    aside: np.ndarray | None = None  # where the left arm waits while the right one drags
    drag: list = field(default_factory=list)  # the right arm's targets for dragging
    into: tuple = (0.0, 1.0)  # the way the hands go in, on the table
    hold: tuple | None = None  # the left arm's targets: above the drawer's edge, at it


def rot(axis, a):
    """Turn by a about the axis, right-handed."""
    k = np.cross(np.eye(3), axis / np.linalg.norm(axis))
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def turn_level(c2, d2, base, q, p, R, off, toe, h, out_by):
    """Arm targets that turn the garment from hanging at `p` (hands as R) to level, hands pointing along
    h, with the hands where they are relative to each other. Where the garment goes relative to the robot
    meanwhile is left to the solver, which moves the base for that (only here, in thought).
    out_by: m per step that the hands also go out, away from the robot (the wrists come closer to it as they
    turn). Returns ([(qr, ql)], base pose at the end) or None."""
    m = c2.m
    x = np.r_[base, q[0], q[1]]
    x[:2] += FAR[:2] - base[:2]
    c = p + np.r_[FAR[:2] - base[:2], 0]
    axis = np.cross(R[:, 2], h)
    lean = np.arccos(np.clip(R[:, 2] @ h, -1, 1))
    out = [q]
    n = int(np.ceil(lean / 0.12))
    for k in range(1, n + 1):
        A = rot(axis, lean * k / n)
        x = x.copy()
        x[:2] -= out_by * h[:2]
        new, e = both_ik(c2, d2, x, {R_: (c + off, A @ toed(R, off, toe)), L_: (c - off, A @ toed(R, -off, toe))}, 40)
        if e > 0.006 or np.abs(np.r_[new[4:9], new[10:]] - np.r_[x[4:9], x[10:]]).max() > 0.6:
            return None
        x = new
        g._set_base(m, d2, *x[:3])
        if hit_self(c2, d2, x[3:9], x[9:]):
            return None
        out.append((x[3:9].copy(), x[9:].copy()))
    return out, x[:3] - np.r_[FAR[:2] - base[:2], 0]


def reach_out(c2, d2, turned, base, h, step=0.03, most=10):
    """The level pose as it is, then with the hands further and further out (step, m), and further in, so
    that the base finds room in front of the table: [(arm targets, base pose relative to the same garment)]."""
    yield turned, base
    m = c2.m
    for sign in (1, -1):
        out, x = list(turned), np.r_[base, *turned[-1]]
        g._set_base(m, d2, *base)
        d2.qpos[c2.qadr[R_]], d2.qpos[c2.qadr[L_]] = turned[-1]
        mujoco.mj_kinematics(m, d2)
        aim = {s: g.tcp_pose(m, d2, s) for s in (R_, L_)}
        move = FAR[:2] - base[:2]
        x[:2] += move
        aim = {s: (p + [*move, 0], R) for s, (p, R) in aim.items()}
        for _ in range(most):
            x = x.copy()
            x[:2] -= sign * step * h[:2]
            new, e = both_ik(c2, d2, x, aim, 40, stay=True)
            if e > 0.006 or np.abs(np.r_[new[4:9], new[10:]] - np.r_[x[4:9], x[10:]]).max() > 0.6:
                break
            x = new
            g._set_base(m, d2, *x[:3])
            if hit_self(c2, d2, x[3:9], x[9:]):
                break
            out = [*out, (x[3:9].copy(), x[9:].copy())]
            yield out, x[:3] - np.r_[move, 0]


def near_self(c2, d2, least=APART):
    """Which two parts of the robot are closer together than this, for the joints in d2 (None: none)."""
    if not hasattr(c2, "gaps"):
        c2.gaps = self_check.SelfCheck(c2)
    gap, who = c2.gaps.gap(d2)
    return who if gap < least else None


def hit_self(c2, d2, qr, ql):
    d2.qpos[c2.qadr[R_]], d2.qpos[c2.qadr[L_]] = qr, ql
    mujoco.mj_forward(c2.m, d2)
    return bool(g.robot_collisions(c2.m, d2, ["garment"], touch_ok=g.FINGERS[R_] + g.FINGERS[L_], touch_tol=0.006, self_collide=True) or near_self(c2, d2))


def hit(w, c2, d2, qr, ql):
    """What a pose of both arms would touch, or that two parts of the robot would be too close together."""
    if bad := hit_room(w, c2, d2, qr, ql):
        return bad
    d2.qpos[c2.qadr[R_]], d2.qpos[c2.qadr[L_]] = qr, ql
    if who := near_self(c2, d2):
        return f"{who[0]} too close to {who[1]}"
    return None


def gives_way(c2, d2, qr, ql):
    """Which parts of the robot would meet if the wrists were pushed aside: a fold that lands on others or on the drawer's edge turns
    the 5th joint of both arms by up to 0.5 rad, more than the distance that planned poses keep."""
    for a in (WRIST_GIVES, -WRIST_GIVES):
        for s, q, sg in ((R_, qr, -1), (L_, ql, 1)):
            d2.qpos[c2.qadr[s]] = q
            d2.qpos[c2.qadr[s][4]] += sg * a
        if who := near_self(c2, d2, 0.003):
            return f"{who[0]} on {who[1]} once the wrists are pushed"
    return None


def on_drawer(w, d2):
    """Whether fingers press on a drawer, for the joints that hit() has just looked at. It lets fingertips go 6 mm into things, as on a
    table top, but two hands like that push the drawer shut with 130 N (29 lbf)."""
    hits = g.robot_collisions(w.m, d2, ["garment"], tol=0.001)
    return next((f"{a} presses on {b}" for a, b in hits if b.startswith("drawer")), None)


def lowest(m, d2, bodies):
    """z (m) of the lowest point of these bodies' meshes that can touch things."""
    low = []
    for b in bodies:
        b = m.body(b)
        for i in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]):
            if m.geom_contype[i] and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                a, n = m.mesh_vertadr[m.geom_dataid[i]], m.mesh_vertnum[m.geom_dataid[i]]
                low.append(d2.geom_xpos[i][2] + (m.mesh_vert[a:a + n] @ d2.geom_xmat[i].reshape(3, 3)[2]).min())
    return min(low)


def on_its_palm(w, c2, d2, q):
    """Whether the right hand at q leans so far that its palm would lie on the garment, and not only the fingertips. The palm then pushes too, to one side, and turns the garment."""
    d2.qpos[c2.qadr[R_]] = q
    mujoco.mj_kinematics(w.m, d2)
    return lowest(w.m, d2, ["link_r5", "link_r6"]) < lowest(w.m, d2, g.FINGERS[R_]) + PALM_CLEAR


def out_of_the_way(w, c2, d2, rights, lays):
    """Where the left arm waits while the right one works alone (rights: its targets): as it stands after laying, higher, or folded up."""
    top = c2.m.jnt_range[c2.jids[L_][0], 1]
    rest = np.asarray(w.rest_left, float)
    for q in (lays, raised(lays, 0.15, c2, L_), np.r_[top, lays[1:]], *(np.r_[z, rest[1:]] for z in (rest[0], top, (rest[0] + top) / 2, 0.1))):
        if not any(hit(w, c2, d2, x, q) for x in rights):
            return q
    return None


def place_for_pick(w, c2, d2, base, level, mid, h, grasp):
    """Base pose and arm targets with which the level hands are at the garment's edge."""
    qr, ql = (q.copy() for q in level)
    yaw = np.arctan2(1.0, 0.0) - np.arctan2(h[1], h[0])  # h has to become +Y
    B = rot(Z, yaw)
    xy = grasp[:2] - (B @ np.r_[mid[:2] - base[:2], 0])[:2]
    dz = grasp[2] - mid[2]
    lim = [w.m.jnt_range[c2.jids[s][0]] for s in (R_, L_)]
    for q, (lo, hi) in zip((qr, ql), lim):
        q[0] += dz
        if not lo <= q[0] <= hi - LIFT:
            return None
    new = np.r_[xy, base[2] + yaw]
    for back in (0.10, 0.05, 0.0):
        g._set_base(w.m, d2, new[0], new[1] - back, new[2])
        for up in ((0.0,) if back else (0.0, LIFT)):
            a, b = qr.copy(), ql.copy()
            a[0] += up
            b[0] += up
            if hit(w, c2, d2, a, b):
                return None
    return new, (qr, ql)


def plan(w, ctrl, spot, edges, tries=1000, seed=0):
    """Returns (Plan or None, why not)."""
    m, size = w.m, dr.TYPES[w.kind][0 if spot.style == "flat" else 1]
    why = Counter()
    aparts = [size[0] - c for c in CORNERS if size[0] - c >= NARROW]
    if not aparts:
        return None, {"garment too narrow for two hands": 1}
    garment = w.d.body("garment").xpos.copy()
    fingers = lambda opening: [g.open_fingers(m, d2, s, opening) for s in (R_, L_)]  # noqa: E731
    d2 = mujoco.MjData(m)
    c2 = al.Controller(m, d2)
    rng = np.random.default_rng(seed)
    away = {"front": -Y, "back": Y, "left": -X, "right": X}.get(spot.facing, -Y)
    options = []
    for held in edges:
        h = -away if held == "spine" else away
        if h[1] < -0.5:  # the hands would point at the robot, which then can't stand in front of the table
            continue
        for k, (poses, at) in enumerate(pa.lay_paths(w, spot, size, held, TILTS, LOWS, clear=0.10 + size[2] / 2)):
            options += [(held, k // 2, poses, at, h, a, toe) for a in aparts for toe in (0.0, 0.2)]
    options = [options[i] for i in rng.permutation(len(options))]
    holder = pa.Holder(w, ctrl, spot.drawer)
    for t in range(tries):
        held, way, poses, at, h, apart, toe = options[t % len(options)]
        lay = poses[: at + 2]
        first = at // 2
        p, R = lay[first]
        R0 = R
        # stand somewhere in front of the drawer, each hand on its own arm's side
        toward = np.arctan2(h[1], h[0])
        yaw = np.clip(toward + rng.uniform(-1.2, 1.2), np.pi / 2 - 1.6, np.pi / 2 + 1.6)
        dist = rng.uniform(0.20, 0.80)
        side = rng.uniform(-0.55, 0.55)
        fwd, right = np.array([np.cos(yaw), np.sin(yaw), 0]), np.array([np.sin(yaw), -np.cos(yaw), 0])
        xy = (p - dist * fwd - side * right)[:2]
        along = np.cross(h, Z)
        s = 1 if along @ right >= 0 else -1
        if abs(along @ right) < 0.5 and rng.random() < 0.5:
            s = -s
        off = s * apart / 2 * along
        R = rot(off / np.linalg.norm(off), rng.uniform(-0.6, 0.6)) @ R0
        d2.qpos[:] = w.d.qpos
        fingers(size[2] / 2 + LET_GO)  # around the garment, and a little wider to let go of it: closed ones would seem to fit where these don't
        g._set_base(m, d2, *xy, yaw)
        # Solve with the hands leaning towards level first. Straight down, the arm can turn the hand
        # about its axis in two ways, and most answers then have the wrist where it can't lean.
        axis, lean = np.cross(R[:, 2], h), np.arccos(np.clip(R[:, 2] @ h, -1, 1))
        first_lean = max(0.0, lean - 1.1)
        q, err = None, 1.0
        for f in (first_lean, first_lean / 2, 0.0) if first_lean else (0.0,):
            A = rot(axis, f)
            aim = {R_: (p + off, A @ toed(R, off, toe)), L_: (p - off, A @ toed(R, -off, toe))}
            if q is None:
                q = np.r_[xy, yaw, *(c2._ik_search(sd, *aim[sd], 60, 0.02)[0] for sd in (R_, L_))]
                q, err = both_ik(c2, d2, q, aim, 80)
            else:
                q, err = both_ik(c2, d2, q, aim, 40)
            if err > 0.006:
                break
        if err > 0.006 or (ctrl.pitch_arm and q[6] < 0):
            why["both hands together can't reach"] += 1
            continue
        base = q[:3].copy()
        g._set_base(m, d2, *base)
        at_pose, segs, bad = {first: (q[3:9], q[9:])}, {}, hit(w, c2, d2, q[3:9], q[9:]) or on_drawer(w, d2) or gives_way(c2, d2, q[3:9], q[9:])
        lat = off / np.linalg.norm(off)
        leans = {first: 0.0}
        for order in (range(first + 1, len(lay)), range(first - 1, -1, -1)):
            prev = at_pose[first]
            for i in order:
                if bad:
                    break
                was = leans[i - 1 if i > first else i + 1]
                goals = [lay[i][0]]
                if i == len(lay) - 1:  # backing off from the garment: whichever way is free
                    goals += [lay[i - 1][0] + x for x in BACK_OFF]
                elif i == 0:  # where it comes from, above the drawer: nearer to the robot will do too
                    goals += [lay[0][0] + x for x in COME_FROM]
                for goal, lean_i in ((x, was + y) for x in goals for y in LEANS if abs(was + y) < 1.1):
                    Ri = rot(lat, lean_i) @ R
                    a = [follow(c2, d2, sd, prev[j], goal + o, toed(Ri, o, toe)) for j, (sd, o) in enumerate(((R_, off), (L_, -off)))]
                    if a[0] is None or a[1] is None or len(a[0]) != len(a[1]):
                        bad = f"an arm can't follow to pose {i} of {len(lay)}, way {way}"
                        continue
                    both = list(zip(*a))
                    bad = next((x for x in (hit(w, c2, d2, *b) or on_drawer(w, d2) or gives_way(c2, d2, *b) for b in both) if x), None)
                    if not bad:
                        leans[i] = lean_i
                        break
                if bad:
                    break
                if i > first:
                    segs[i] = both
                else:
                    segs[i + 1] = both[-2::-1] + [prev]
                at_pose[i] = prev = both[-1]
            if bad:
                break
        if bad:
            why[bad] += 1
            continue
        segs[0] = [at_pose[0]]
        pl = Plan(held, base, [segs[i] for i in range(len(lay))], at, way, apart)
        edge_y = garment[1] - size[1] / dr.SEGMENTS / 2
        grasp = np.array([garment[0], edge_y + pa.NUDGE, garment[2]])
        levels = [lev for out_by in (0.02, 0.0, 0.04) if (lev := turn_level(c2, d2, base, at_pose[0], lay[0][0], rot(lat, leans[0]) @ R, off, toe, h, out_by))]
        if not levels:
            why["can't turn it level"] += 1
            continue
        for turned, stand in (x for lev in levels for x in reach_out(c2, d2, *lev, h)):
            got = place_for_pick(w, c2, d2, stand, turned[-1], lay[0][0], h, grasp)
            if got:
                pl.turn, (pl.pick_base, pl.pick) = turned[::-1], got
                break
        else:
            why["no room to pick it up like that"] += 1
        if pl.pick_base is None:
            continue
        drag = poses[at + 2:]
        if drag:  # by the right hand alone
            g._set_base(m, d2, *base)
            fingers(0.0)
            # Like it was while laying, or steeper, whichever keeps the wrist off the drawer's front all the way, also pressed further down
            for RR in [drag[0][1]] + [g.tcp_frame(-np.cos(x) * Z + np.sin(x) * Y, sg * X) for x in np.radians((0, 20, 40)) for sg in (1, -1)]:
                d2.qpos[c2.qadr[L_]] = at_pose[0][1]
                prev, ok, pl.drag, way_there = pl.lay[-1][-1][0], True, [], []
                for k, (pp, _) in enumerate(drag):
                    if k:
                        path = follow(c2, d2, R_, prev, pp, RR)
                    else:
                        q, e = c2._ik_search(R_, pp, RR, 120, 0.004)
                        path = [q] if e < 0.006 else None
                    if path is None:
                        ok = False
                        break
                    prev = path[-1]
                    pl.drag.append(prev)
                    way_there += path
                lower = np.r_[DEEPER, np.zeros(len(prev) - 1)]
                if ok and not on_its_palm(w, c2, d2, prev):
                    going = [*way_there, *(x - lower for x in way_there[1:-1])]  # coming down and backing off count too
                    pl.aside = out_of_the_way(w, c2, d2, going, at_pose[0][1])
                    if pl.aside is not None:
                        break
                ok = False
            if not ok:
                why["can't push it to the back from there"] += 1
                continue
            if w.stays:
                return pl, {**why, "tries": t + 1}
            if holder(base, pl.drag, 0):
                pl.hold = holder.found[tuple(base)]
            elif any(hit(w, c2, d2, x, pl.aside) for x in pl.drag):
                why["left arm in the way of dragging"] += 1
                continue
        return pl, {**why, "tries": t + 1}
    return None, dict(why.most_common(5))


# ------------------------------------------------------------------------------- doing it
def play(ctrl, targets, seconds):
    """Both arms through the targets [(right, left)] together, without stopping in between."""
    d, aids = ctrl.d, np.r_[ctrl.aids[R_], ctrl.aids[L_]]
    adr = np.r_[ctrl.qadr[R_], ctrl.qadr[L_]].astype(int)
    pts = np.array([d.ctrl[aids]] + [np.r_[a, b] for a, b in targets])
    n = max(1, int(seconds / ctrl.m.opt.timestep))
    for i in range(n):
        f = (0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)) * (len(pts) - 1)
        k = min(int(f), len(pts) - 2)
        d.ctrl[aids] = pts[k] + (f - k) * (pts[k + 1] - pts[k])
        ctrl.run(ctrl.m.opt.timestep)
    for _ in range(20):  # the lifts lag behind
        if np.abs(d.qpos[adr] - pts[-1]).max() < 0.01:
            break
        ctrl.run(0.1)


def raised(q, up, ctrl, side):
    q = np.array(q, float)
    q[0] = min(q[0] + up, ctrl.m.jnt_range[ctrl.jids[side][0], 1])
    return q


def swing(w, ctrl, qr, ql, seconds=2.5, ignore=("garment",)):
    """Both arms to (qr, ql) through free space, in an order in which nothing touches."""
    m, d = w.m, w.d
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    now = (d.qpos[ctrl.qadr[R_]].copy(), d.qpos[ctrl.qadr[L_]].copy())
    goal = (np.asarray(qr, float), np.asarray(ql, float))
    top = [m.jnt_range[ctrl.jids[s][0], 1] for s in (R_, L_)]
    folded = [np.r_[t, al.Controller.STOW[1:] if len(al.Controller.STOW) == 6 else n[1:]] for t, n in zip(top, now)]
    ways = [[goal], [(goal[0], now[1]), goal], [(now[0], goal[1]), goal]]
    for up in (0.15, 0.4):
        a = tuple(np.r_[min(n[0] + up, t), n[1:]] for n, t in zip(now, top))
        b = tuple(np.r_[min(q[0] + up, t), q[1:]] for q, t in zip(goal, top))
        ways += [[a, b, goal], [a, (b[0], a[1]), b, goal], [a, (a[0], b[1]), b, goal]]
    if ctrl.pitch_arm:
        ways += [[(folded[0], now[1]), (folded[0], folded[1]), (goal[0], folded[1]), goal],
                 [(now[0], folded[1]), (folded[0], folded[1]), (folded[0], goal[1]), goal]]

    def bumps(way):
        n, prev = 0, now
        for q in way:
            k = max(2, int(np.ceil(max(np.abs(b - a).max() for a, b in zip(prev, q)) / 0.08)))
            for f in np.linspace(0, 1, k + 1)[1:]:
                for s, a, b in zip((R_, L_), prev, q):
                    d2.qpos[ctrl.qadr[s]] = a + f * (b - a)
                mujoco.mj_forward(m, d2)
                n += bool(g.robot_collisions(m, d2, ignore, touch_ok=g.FINGERS[R_] + g.FINGERS[L_], touch_tol=0.006, self_collide=True) or near_self(ctrl, d2))
            prev = q
        return n

    best = None
    for way in ways:
        n = bumps(way)
        if best is None or n < best[0]:
            best = (n, way)
        if n == 0:
            break
    for q in best[1]:
        play(ctrl, [q], seconds)
    return best[0]


def shift_pick(w, pl, off):
    """The fold lies `off` (x, y, turn about its middle) from where the plan has it: stand that much elsewhere to pick it up."""
    mid = w.sight.usual[:2]
    A = rot(Z, off[2])[:2, :2]
    pl.pick_base = np.r_[mid + off[:2] + A @ (pl.pick_base[:2] - mid), pl.pick_base[2] + off[2]]
    pl.into = tuple(A @ [0.0, 1.0])


def holds(w):
    return [g.holding(w.m, w.d, s, "garment") for s in (R_, L_)]


def pick(w, ctrl, tr, pl):
    m, d = w.m, w.d
    size = dr.TYPES[w.kind][0 if w.style == "flat" else 1]
    tr.stage = "pick"
    z0 = d.body("garment").xpos[2]
    x, y, yaw = pl.pick_base
    g.drive_base(ctrl, d.qpos[m.joint("base_x").qposadr[0]], pa.CLEAR_Y, yaw, clear_y=None)
    if n := swing(w, ctrl, *pl.pick):
        tr.notes.append(f"arms touched something on the way to the table ({n})")
    for s in (R_, L_):
        g.set_gripper(ctrl, s, size[2] / 2 + 0.018, seconds=0.3)
    into = pl.into
    g.drive_base(ctrl, x, min(pa.CLEAR_Y, y - 0.10), yaw, clear_y=None)
    g.drive_base(ctrl, x - 0.10 * into[0], y - 0.10 * into[1], yaw, clear_y=None)
    g.drive_base(ctrl, x, y, yaw, clear_y=None, speed=0.15)
    ctrl.set(g.GRIPPER[L_], 0.0)
    g.close_gripper(ctrl, R_)
    up = [raised(q, LIFT, ctrl, s) for q, s in zip(pl.pick, (R_, L_))]
    play(ctrl, [tuple(up)], 1.2)
    ctrl.run(0.3)
    if not all(holds(w)) or d.body("garment").xpos[2] < z0 + 0.05:
        tr.notes.append(f"didn't get hold of the garment (right, left: {holds(w)})")
        return False
    g.drive_base(ctrl, x, min(y - 0.3, pa.CLEAR_Y), yaw, clear_y=None)
    return True


def stand_firm(w, base):
    """The wheels hold the base where it is meant to stand (None: no longer). With nothing but a commanded speed of zero, the
    simulated base creeps away from a steady push, 10 cm while a fold is laid down. Motors that hold their angle don't."""
    sight = getattr(w, "sight", None)
    m = sight.m if sight else w if isinstance(w, mujoco.MjModel) else w.m
    if sight and base is not None:  # the wheels hold it where it is, which isn't quite where it thinks
        base = sight.d.qpos[sight.base]
    for j, v, k in zip(("base_x", "base_y", "base_yaw"), (0.0, 0.0, 0.0) if base is None else base, (8000.0, 8000.0, 3000.0)):
        i = m.joint(j).id
        m.jnt_stiffness[i], m.qpos_spring[m.jnt_qposadr[i]] = (0.0, 0.0) if base is None else (k, v)


def place(w, ctrl, spot, tr, pl):
    m, d = w.m, w.d
    tr.result |= dict(way=pl.way, two_hands=True, apart_cm=round(100 * pl.apart), drawer_held=pl.hold is not None)
    tr.stage = "carry"
    # turn it from level to hanging, going to the height for driving at the same time
    start = pl.lay[0][-1]
    room = [m.jnt_range[ctrl.jids[s][0], 1] - max(q[k][0] for q in pl.turn) for k, s in enumerate((R_, L_))]
    up = float(np.clip(min(room), 0.0, 0.10))
    now = d.qpos[ctrl.qadr[R_][0]] - pl.turn[0][0][0]  # both lifts are off by this much from the plan's level pose
    n = len(pl.turn)
    path = []
    for i, q in enumerate(pl.turn):
        z = now + (up - now) * min(1.0, i / max(1, n // 3))  # height first, hands level or nearly
        path.append(tuple(np.r_[a[0] + z, a[1:]] for a in q))
    lo_hi = [m.jnt_range[ctrl.jids[s][0]] for s in (R_, L_)]
    path = [tuple(np.r_[np.clip(a[0], *lim), a[1:]] for a, lim in zip(q, lo_hi)) for q in path]
    play(ctrl, path[:1], 1.0)
    play(ctrl, path, 0.35 * n + 1.0)
    if not all(holds(w)):
        tr.notes.append(f"lost hold while turning it (right, left: {holds(w)})")
        return False
    base = pl.base
    g.drive_base(ctrl, base[0], pa.CLEAR_Y, base[2], clear_y=pa.CLEAR_Y)
    g.drive_base(ctrl, *base, clear_y=None, speed=0.25)
    stand_firm(w, base)
    ctrl.run(0.5)
    if not all(holds(w)):
        tr.notes.append(f"lost hold while carrying (right, left: {holds(w)})")
        return False
    q_drawer = lambda: d.qpos[m.joint(f"drawer{spot.drawer}").qposadr[0]]  # noqa: E731
    was = q_drawer()
    play(ctrl, [start], 1.0)
    tr.stage = "place"
    for seg in pl.lay[1: pl.at + 1]:
        play(ctrl, seg, max(0.45, 0.35 * len(seg)) if spot.style == "flat" else 1.0)
    ctrl.run(0.4)
    if not all(holds(w)):
        tr.notes.append(f"lost it while laying it down (right, left: {holds(w)})")
    lies = pa.body_points(w).mean(0)
    size = dr.TYPES[w.kind][0 if spot.style == "flat" else 1]
    opened = size[2] / 2 + LET_GO
    ctrl.set(g.GRIPPER[L_], opened)
    g.set_gripper(ctrl, R_, opened, seconds=0.6)
    play(ctrl, pl.lay[pl.at + 1], 1.2)
    tr.result["letting_go_moved_cm"] = round(100 * float(np.linalg.norm(pa.body_points(w).mean(0) - lies)), 1)
    tr.result["drawer_slid_laying_cm"] = round(100 * float(was - q_drawer()), 1)
    if pl.drag:
        above = pl.drag[0]
        aside = pl.hold[0] if pl.hold else pl.aside
        g.close_gripper(ctrl, R_, seconds=0.5)
        if n := swing(w, ctrl, above, aside, 1.5):
            tr.notes.append(f"arms touched something before dragging ({n})")
        if pl.hold:
            g.set_gripper(ctrl, L_, 0.025, seconds=0.2)
            ctrl.move_joints(L_, pl.hold[1], 1.2, transit=False)
            g.close_gripper(ctrl, L_, seconds=0.8)
            if not g.holding(m, d, L_, f"drawer{spot.drawer}"):
                tr.notes.append("the other hand missed the drawer's edge")
        pa.drag_back(w, ctrl, spot, tr, pl.drag)
        if pl.hold:
            g.set_gripper(ctrl, L_, 0.025, seconds=0.5)
            ctrl.move_joints(L_, pl.hold[0], 1.0, transit=False)
    tr.result["drawer_slid_cm"] = round(100 * float(was - q_drawer()), 1)
    q = [raised(d.qpos[ctrl.qadr[s]], 0.12, ctrl, s) for s in (R_, L_)]
    play(ctrl, [tuple(q)], 1.0)
    stand_firm(w, None)
    g.drive_base(ctrl, base[0], pa.CLEAR_Y, base[2], clear_y=None)
    # the left arm has nothing more to do, and the right one closes the drawer
    if n := swing(w, ctrl, d.qpos[ctrl.qadr[R_]].copy(), w.rest_left, 1.5):
        tr.notes.append(f"arms were close to something on the way back ({n})")
    return True
