"""Base, lift, arms and fingers moving at the same time, for scripts that used to do one after the other.

    go(ctrl, (x, y, yaw), keep_out, side="r", first=q1, then=q2, grip={"r": 0.05})

drives to a base pose and meanwhile takes one arm to joints q1 (folding it away, or turning what it holds into the
way it is carried) and on to q2 (what it needs on arrival). Everything is worked out before anything moves:

- **The way of the base** is one a base with two driven wheels can really go: straight along its own heading, turning
  on the spot, and turning as it goes where there's room for the curve. It may start or end backwards instead of turning right round. (The simulated base could slide sideways,
  and grasping.drive_base does.)
- **The arm's way** comes from the arm planner, once as things are and once as they will be on arrival. Arm against the robot's
  own body doesn't depend on where the base is, so that is settled there.
- **When each starts**: the whole robot, and what it holds, is checked against everything around it all along the
  combined motion. The base sets off as early, and the arm unfolds as late, as it can without waiting. Where that isn't clear the two
  are pulled apart in time, until they are one after the other again.

Speeds and accelerations are those of the separate moves. Nothing got faster; less waits.
What can't be done together is in robot/aharobot/README.md, "Moving several things at once".
"""

from __future__ import annotations

import copy
import itertools
import os

import mujoco
import numpy as np

import grasping as g
import hands

ON = os.environ.get("HOMEBOT_TOGETHER", "0") == "1"  # scripts that were tried with it switch it on themselves
CLEAR = (0.02, 0.01)  # m to everything around, tried in this order
LOOK = 0.025  # s between the moments that are checked
SHIFT = 0.25  # s by which base and arm are pulled apart at a time
SPEED, TURN = 0.4, 1.0  # m/s, rad/s
ACCEL, TURN_ACCEL = 0.5, 1.5  # m/s2, rad/s2
REVERSE = 1.4  # a metre backwards counts as this many: the head camera looks ahead
FEW = 8  # routes to look at closely
BACK_MOST = 1.2  # m it goes backwards at a time
JOINTS = ("base_x", "base_y", "base_yaw")
OTHER = {"l": "r", "r": "l"}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------------------ the base's way
def trapezoid(length, v, a, dt):
    """Positions every dt along `length`, at most v fast, with at most a to speed up and slow down."""
    L = abs(length)
    if L < 1e-9:
        return np.zeros(0)
    ramp = min(v / a, np.sqrt(L / a))
    top = a * ramp
    T = 2 * ramp + (L - a * ramp**2) / top
    t = np.arange(1, int(np.ceil(T / dt)) + 1) * dt
    t = np.minimum(t, T)
    s = np.where(t < ramp, 0.5 * a * t**2, np.where(t < T - ramp, 0.5 * a * ramp**2 + top * (t - ramp), L - 0.5 * a * (T - t) ** 2))
    return np.sign(length) * s


def seconds(length, v, a):
    L = abs(length)
    return 0.0 if L < 1e-9 else 2 * np.sqrt(L / a) if L < v * v / a else L / v + v / a


def legs_cost(legs, speed=SPEED, accel=ACCEL, turn_accel=TURN_ACCEL) -> float:
    return sum(seconds(n, TURN, turn_accel) if kind == "turn" else seconds(n, speed, accel) * (REVERSE if n < 0 else 1) for kind, n in legs)


def tidy(legs):
    """Without the empty ones, and with what goes on in the same direction joined."""
    out = []
    for kind, n in legs:
        if abs(n) < 1e-4:
            continue
        if out and out[-1][0] == kind and (kind == "turn" or out[-1][1] * n > 0):
            out[-1] = (kind, out[-1][1] + n)
        else:
            out.append((kind, n))
    return out


def along(length, v0, v1, v, a, dt):
    """Speeds every dt over `length` (m), from v0 to v1, at most v; None if it is too short to change speed in."""
    L = abs(length)
    top = min(v, np.sqrt(a * L + (v0 * v0 + v1 * v1) / 2))
    if top < max(v0, v1) - 1e-9:
        return None
    t0, t1 = (top - v0) / a, (top - v1) / a
    t2 = (L - (top * top - v0 * v0) / (2 * a) - (top * top - v1 * v1) / (2 * a)) / max(top, 1e-9)
    T = t0 + t1 + max(t2, 0.0)
    n = max(1, int(np.ceil(T / dt)))
    t = (np.arange(n) + 0.5) * dt
    x = np.minimum(np.minimum(v0 + a * t, top), v1 + a * np.maximum(T - t, 0))
    return np.sign(length) * x * L / max(x.sum() * dt, 1e-12)


def curve(turn, v, turn_accel, dt):
    """Turning by `turn` at a steady v (m/s, minus = backwards) instead of on the spot: (turning speeds every dt, metres of
    the straight leg before, and of the one after, that it takes the place of)."""
    w = np.diff(np.r_[0.0, trapezoid(turn, TURN, turn_accel, dt)]) / dt
    a = np.cumsum(w) * dt - w * dt / 2
    x, y = v * np.cos(a).sum() * dt, v * np.sin(a).sum() * dt
    after = y / np.sin(turn)
    return w, x - after * np.cos(turn), after


def drive_along(start, legs, dt, speed=SPEED, accel=ACCEL, turn_accel=TURN_ACCEL, rolling=None):
    """Base poses every dt. rolling: {which leg of tidy(legs): speed (m/s) at which to take that turn without stopping}.
    None if it can't be done like that."""
    legs, rolling = tidy(legs), rolling or {}
    bends = {i: curve(legs[i][1], np.sign(legs[i - 1][1]) * v, turn_accel, dt) for i, v in rolling.items()}
    vs, ws = [np.zeros(0)], [np.zeros(0)]
    for i, (kind, n) in enumerate(legs):
        if kind == "turn":
            w = bends[i][0] if i in bends else np.diff(np.r_[0.0, trapezoid(n, TURN, turn_accel, dt)]) / dt
            v = np.full(len(w), np.sign(legs[i - 1][1]) * rolling[i] if i in bends else 0.0)
        else:
            n = n - (bends[i - 1][2] if i - 1 in bends else 0.0) - (bends[i + 1][1] if i + 1 in bends else 0.0)
            if n * legs[i][1] < 0:
                return None
            v = along(n, rolling.get(i - 1, 0.0), rolling.get(i + 1, 0.0), speed, accel, dt)
            if v is None:
                return None
            w = np.zeros(len(v))
        vs.append(v)
        ws.append(w)
    v, w = np.concatenate(vs), np.concatenate(ws)
    yaw = start[2] + np.cumsum(w) * dt
    mid = yaw - w * dt / 2
    way = np.c_[start[0] + np.cumsum(v * np.cos(mid)) * dt, start[1] + np.cumsum(v * np.sin(mid)) * dt, yaw]
    return np.r_[np.array(start, float)[None], way]


def without_stops(start, legs, blocked, dt, **how):
    """The same way with its corners taken at a roll, each as fast as there is room for. blocked(poses) -> bool."""
    legs = tidy(legs)
    corners = [i for i in range(1, len(legs) - 1) if legs[i][0] == "turn" and legs[i - 1][1] * legs[i + 1][1] > 0 and 0.05 < abs(legs[i][1]) < 2.6]
    best, rolling = drive_along(start, legs, dt, **how), {}
    for i in corners:
        for v in (0.4, 0.33, 0.26, 0.2, 0.14, 0.08):
            way = drive_along(start, legs, dt, rolling=rolling | {i: v}, **how) if v <= how.get("speed", SPEED) else None
            if way is not None and len(way) < len(best) and not blocked(way):
                best, rolling = way, rolling | {i: v}
                break
    return best


def way_there(start, goal, keep_out, dt, closer=(False, True), few=None, leaving=None, **how):
    """Base poses every dt, for each route that keep_out allows, quickest first. A route is: a bit along the heading it has, turn, straight
    across, turn, and a bit along the heading it ends with. Any of them may be left out. If none is clear, it may also turn once more
    on leaving and on arriving, as it has to beside the open dishwasher. closer, few, leaving: see reachable()."""
    start, goal = np.array(start, float), np.array(goal, float)
    every = max(1, int(0.05 / dt))
    u = lambda a: np.array([np.cos(a), np.sin(a)])  # noqa: E731
    seen, tight = {}, keep_out is not None and keep_out(*start)

    def blocked(way):
        if keep_out is None:
            return False
        if tight:  # it stands a millimetre or so too near already: let it get away from there
            way = way[np.hypot(*(way[:, :2] - start[:2]).T) > 0.02]
            if not len(way):
                return True
        if hasattr(keep_out, "many"):  # all at once, if it can: a few of them first
            way = way[every::every]
            return bool(len(way)) and bool(keep_out.many(way[::8]).any() or keep_out.many(way).any())
        for q in way[every::every]:
            k = tuple(np.round(q, 3))
            if k not in seen:
                seen[k] = bool(keep_out(*q))
            if seen[k]:
                return True
        return False

    clear = lambda at, legs: not blocked(drive_along(at, legs, dt, **how))  # noqa: E731

    def straight(at, sign, step, most):
        """(distance, pose) as far as is clear along the heading, forwards and backwards."""
        out = []
        for to in (1, -1):
            here = at
            for n in np.arange(step, most + 0.001, step) * to:
                if not clear(here, [("go", to * step)]):
                    break
                here = np.r_[at[:2] + n * u(at[2]), at[2]]
                out.append((sign * n, here))
        return out

    def ends(at, sign, more):
        """[(legs, pose)] to leave `at` by (sign 1), or to arrive at it by (sign -1, legs in the order they're driven)."""
        out = [([("go", 0.0)], at)]
        near = straight(at, sign, 0.1, 1.2)
        out += [([("go", n)], q) for n, q in near]
        for n, q in [(0.0, at), *near[1::2]] if more else ():
            for t in (0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.57, -1.57):
                if clear(q, [("turn", t)]):
                    q2 = np.r_[q[:2], q[2] + t]
                    out += [([("go", n), ("turn", sign * t), ("go", k)][::sign], q3) for k, q3 in straight(q2, sign, 0.2, 1.0)]
        return out

    for more in closer:
        if leaving is None or more not in leaving:
            off = ends(start, 1, more)
            if leaving is not None:
                leaving[more] = off
        off = off if leaving is None else leaving[more]
        on = ends(goal, -1, more)
        # every pair of them, joined by: turn, straight (also backwards if it isn't far), turn
        T = lambda a: np.where(np.abs(a) < TURN**2 / ta, 2 * np.sqrt(np.abs(a) / ta), np.abs(a) / TURN + TURN / ta) * (np.abs(a) > 1e-9)  # noqa: E731, B023
        S = lambda n: np.where(n < v * v / ac, 2 * np.sqrt(n / ac), n / v + v / ac)  # noqa: E731, B023
        v, ac, ta = (how.get(k, x) for k, x in (("speed", SPEED), ("accel", ACCEL), ("turn_accel", TURN_ACCEL)))
        (A, c0), (B, c1) = ((np.array([q for _, q in e]), np.array([legs_cost(legs, **how) for legs, _ in e])) for e in (off, on))
        dx, dy = B[None, :, 0] - A[:, None, 0], B[None, :, 1] - A[:, None, 1]
        far, h = np.hypot(dx, dy), np.arctan2(dy, dx)
        h = np.stack([np.where(far < 0.003, A[:, None, 2], h), h + np.pi])
        cost = c0[:, None] + c1 + T(wrap(h - A[:, None, 2])) + T(wrap(B[:, 2] - h)) + S(far) * np.array([1, REVERSE])[:, None, None]
        cost[1][(far >= BACK_MOST) | (far < 0.003)] = np.inf

        def joined():
            for k in np.argsort(cost, axis=None, kind="stable"):
                w, i, j = np.unravel_index(k, cost.shape)
                if not np.isfinite(cost[w, i, j]):
                    return
                mid = [("turn", wrap(h[w, i, j] - A[i, 2])), ("go", float(far[i, j]) * (-1 if w else 1)), ("turn", wrap(B[j, 2] - h[w, i, j]))]
                if clear(A[i], mid):
                    yield off[i][0] + mid + on[j][0]

        # the quickest few, and then again with their corners taken at a roll: that changes which is quickest
        ways = list(itertools.islice(joined(), few or FEW))
        if few:
            yield from ways
            return
        ways = [(w, drive_along(start, w, dt, **how)) for w in ways]
        ways = [without_stops(start, w, blocked, dt, **how) for w, _ in ways] + [w for _, w in ways]
        if ways:
            yield from sorted(ways, key=len)
            return


def reachable(start, keep_out, dt=0.02):
    """f(x, y, yaw): whether a route leads there from start. Quick, for trying many places; it may say no to one that takes more turning."""
    leaving = {}
    return lambda x, y, yaw: next(way_there(start, (x, y, yaw), keep_out, dt, (False,), 1, leaving), None) is not None


# ---------------------------------------------------------------- the whole robot against the rest
class Around:
    """Whether the robot, and what it holds, keeps clear of everything else."""

    def __init__(self, ctrl, side, held, grip):
        m, d = ctrl.m, ctrl.d
        self.ctrl, self.m, self.side = ctrl, m, side
        self.pm, self.pd = copy.copy(m), mujoco.MjData(m)
        self.pd.qpos[:] = d.qpos
        for s, w in (grip or {}).items():  # as wide as the fingers get on the way
            g.open_fingers(m, self.pd, s, max(w, abs(d.qpos[m.joint(f"joint_{s}7r").qposadr[0]])))
        mine = set(g.robot_bodies(m))
        self.robot = frozenset(mine)
        self.held = held
        if held is not None:
            mine |= set(g.subtree(m, m.body(held).name))
            self.rel = g.grasp_transform(m, d, side, m.body(held).name)
            self.item = m.jnt_qposadr[m.body_jntadr[held]]
        mine = np.isin(m.geom_bodyid, list(mine))
        solid = (m.geom_contype | m.geom_conaffinity) > 0
        plane = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        self.pm.geom_contype[:] = np.where(solid & mine, 3, 0)  # 1 meets the rest of the world, 2 its own other parts
        self.pm.geom_conaffinity[:] = np.where(solid & mine, 2, solid & ~mine & ~plane)
        self.hand = {m.body(f"link_{s}{k}").id: s for s in "rl" for k in ("7l", "7r")}  # the two fingers of a hand
        if held is not None:
            self.hand |= {b: side for b in [*g.subtree(m, m.body(held).name), *(m.body(f"link_{side}{k}").id for k in "456")]}
        self.pm.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        self.mine = mine
        self.base = [m.joint(j).qposadr[0] for j in JOINTS]
        self.now = d.qpos[ctrl.qadr[side]].copy()
        self.ends, self.blocker, self.clear = {}, "keep_out", 0.0
        self.wrists = {s: tuple(m.body(f"link_{s}{k}").id for k in "46") for s in "rl"}

    def place(self, base, q, other=None):
        """The robot, and what it holds, as they will be."""
        pm, pd = self.pm, self.pd
        if other is not None:
            pd.qpos[self.ctrl.qadr[OTHER[self.side]]] = other
        pd.qpos[self.base] = base
        pd.qpos[self.ctrl.qadr[self.side]] = q
        mujoco.mj_kinematics(pm, pd)
        if self.held is not None:
            p, R = g.tcp_pose(pm, pd, self.side)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (R @ self.rel[1]).ravel())
            pd.qpos[self.item:self.item + 3] = p + R @ self.rel[0]
            pd.qpos[self.item + 3:self.item + 7] = quat
            mujoco.mj_kinematics(pm, pd)

    def near(self, base, q, other=None) -> dict:
        self.place(base, q, other)
        pm, pd = self.pm, self.pd
        mujoco.mj_comPos(pm, pd)
        mujoco.mj_collision(pm, pd)
        out, n = {}, pd.ncon
        for (a, b), dist in zip(pm.geom_bodyid[pd.contact.geom[:n]].tolist(), pd.contact.dist[:n].tolist()):
            if a in self.hand and self.hand[a] == self.hand.get(b):
                continue
            out[(a, b)] = min(dist, out.get((a, b), 9.0))
        for s, pair in self.wrists.items():
            if (dist := g.wrist_gap(pm, pd, s)) < self.clear:
                out[pair] = dist
        return out

    def begin(self, clear, ends):
        """Keep `clear` metres, but for what is nearer already at one of `ends` [(base, q)]: that may stay so near."""
        self.clear = clear
        self.pm.geom_margin[:] = np.where(self.mine, clear, 0.0)
        self.ends = {}
        for base, q in ends:
            for k, dist in self.near(base, q).items():
                self.ends[k] = min(dist, self.ends.get(k, 9.0))

    def free(self, base, q, other=None) -> bool:
        for k, dist in self.near(base, q, other).items():
            spare = 0.0005 if k[0] in self.robot and k[1] in self.robot else 0.002  # its own parts come no nearer than they do at the ends
            if dist < min(self.clear, self.ends.get(k, 9.0) - spare):
                self.blocker = " near ".join(self.m.body(b).name for b in k)
                return False
        return True


def arm_way(ctrl, side, q, d=None, q0=None, held=None, secs=2.0):
    """Joint targets every step from q0 (now) to q, and whether they were planned round things. None if the planner finds no way.
    d: as the robot and the world will be when it starts. q may also be [(joints, seconds), ...], to be gone through as they are."""
    P = ctrl.planner
    if isinstance(q, list):
        out, at = [], np.array([ctrl.d.ctrl[a] for a in ctrl.aids[side]]) if q0 is None or d is not None else q0
        for to, t in q:
            n = max(1, int(t / ctrl.m.opt.timestep))
            out.append(at + (0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n))[:, None] * (np.asarray(to, float) - at))
            at = np.asarray(to, float)
        return np.vstack(out)
    q0 = ctrl.d.qpos[ctrl.qadr[side]].copy() if q0 is None else q0
    if P is None:
        q0 = np.array([ctrl.d.ctrl[a] for a in ctrl.aids[side]]) if d is None else q0
        n = max(1, int(secs / ctrl.m.opt.timestep))
        a = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
        return q0 + a[:, None] * (np.asarray(q, float) - q0)
    was, usual = P.d, P.timeout
    try:
        P.d = ctrl.d if d is None else d
        for P.timeout in (usual, 5 * usual):
            path = P.plan(side, q, q_start=q0, held=held)
            if path is not None:
                return P.timed(path, P.HELD_SPEED if held is not None else 1.0)
    finally:
        P.d, P.timeout = was, usual
    return None


# ----------------------------------------------------------------------------- both together
def _arms_clear(ctrl, side, A1, A3, every) -> bool:
    """Whether both arms can set off at once without coming near each other."""
    P = ctrl.planner
    if P is None:
        return False
    P.begin(OTHER[side], 0.015, None)
    n = max(len(A1), len(A3))
    for k in range(0, n, every):
        P.pd.qpos[ctrl.qadr[side]] = A1[min(k, len(A1) - 1)]
        near = P.distances(A3[min(k, len(A3) - 1)])
        if k == 0:
            usual = near
        if any(dist < min(0.015, usual.get(p, 9.0) - 0.002) for p, dist in near.items()):
            return False
    return True


def _creep(see, todo, here, o0, dt, d):
    """The same, slower wherever a hand or what it holds is low and out beyond the bumper (hands.py)."""
    base, arm, far = todo["base"], todo["arm"], todo["other"]
    n = len(base)
    if n < 3:
        return todo
    ks = np.unique(np.r_[np.arange(0, n, max(1, int(0.05 / dt))), n - 1])
    H, held = hands.of(see.m), () if see.held is None else (see.held,)
    P, moving = [], np.r_[np.abs(np.diff(base[ks], axis=0)).max(1), 0.0] > 1e-5
    for k, go_on in zip(ks, moving):
        if arm is None and far is None and P:  # the same shape all the way: only the base moves it
            c, s = np.cos(base[k][2] - base[0][2]), np.sin(base[k][2] - base[0][2])
            q = P[0][0] - [*base[0][:2], 0]
            to = lambda x: np.stack([c * x[..., 0] - s * x[..., 1] + base[k][0], s * x[..., 0] + c * x[..., 1] + base[k][1]], -1)  # noqa: B023, E731
            P.append((np.c_[to(q), q[:, 2]], P[0][1], tuple(to(x - base[0][:2]) for x in P[0][2])))
            continue
        see.place(base[k], here if arm is None else arm[k], o0 if far is None else far[k])
        p = H.corners(see.pd, held).reshape(-1, 3)
        P.append((p, H.is_out(p, base[k]), H.servos(see.pd)))
    f, late, most = np.ones(len(ks)), 0.0, H.most(d, held)
    for i in range(len(ks) - 1):
        bad = P[i][1] | P[i + 1][1]
        if moving[i] and bad.any():
            dT = (ks[i + 1] - ks[i]) * dt
            v = np.hypot(*(P[i + 1][0] - P[i][0])[bad, :2].T).max() / dT
            f[i] = min(1.0, most / max(v, 1e-9))
            late += dT / f[i] * hands.blind(P[i][0][bad, :2], P[i][2], *((base[ks[i + 1]] - base[ks[i]]) / dT))
    if f.min() > 0.99:
        return todo
    f[-1] = f[-2]
    slow = np.minimum(f, np.minimum(np.r_[f[1:], 1.0], np.r_[1.0, f[:-1]]))  # slowed down by the time it matters
    each = np.interp(np.arange(n), ks, slow)
    t = np.r_[0.0, np.cumsum(1.0 / each[:-1])]
    grid = np.arange(0.0, t[-1] + 1.0)
    k = np.interp(grid, t, np.arange(n))
    pick = lambda A: None if A is None else np.stack([np.interp(k, np.arange(n), A[:, i]) for i in range(A.shape[1])], 1)  # noqa: E731
    return todo | dict(base=pick(base), arm=pick(arm), other=pick(far), total_s=len(grid) * dt, crept_s=(len(grid) - n) * dt, blind_s=late)


def _cost(todo):
    return todo["total_s"] + 0.5 * todo.get("blind_s", 0.0)


def plan(ctrl, goal, keep_out, side, first=None, then=None, grip=None, held=None, secs=2.0, most=12, other=None, **how):
    """dict(base=poses every step, arm=joint targets every step or None, ...), or why not (str).
    If the rule for low hands (hands.py) makes that slow, other ways are worked out too and the quickest is taken: a first
    move saved for the arrival, and the arm lifted on the way, high enough for what it holds."""
    todo = _schedule(ctrl, goal, keep_out, side, first, then, grip, held, secs, most, other, **how)
    if not hands.RULE or not isinstance(todo, str) and todo["crept_s"] < 0.5:
        return todo
    ways = [(first, then, other)]
    if first is not None and then is None and other is None and not isinstance(first, list):
        ways.append((None, first, None))
    found = [] if isinstance(todo, str) else [todo]
    for k, (a, b, o) in enumerate(ways):
        if k:
            found.append(_schedule(ctrl, goal, keep_out, side, a, b, grip, held, secs, most, o, **how))
        q = ctrl.d.qpos[ctrl.qadr[side]].copy() if a is None else np.asarray(a, float)
        up = _lift_needed(ctrl, side, q, held, grip)
        if up:
            found.append(_schedule(ctrl, goal, keep_out, side, a, b, grip, held, secs, most, o, up=up, **how))
    good = [f for f in found if not isinstance(f, str)]
    return min(good, key=_cost) if good else todo


def _lift_needed(ctrl, side, q, held, grip) -> float:
    """m that the lift has to go up for the arm at q to be allowed anywhere, or 0 if it is, or if it can't be."""
    see, H = Around(ctrl, side, held, grip), hands.of(ctrl.m)
    see.place(np.zeros(3), q)
    p = H.corners(see.pd, () if held is None else (held,)).reshape(-1, 3)
    bad = H.is_out(p, np.zeros(3))
    if not bad.any():
        return 0.0
    up = hands.lim.LOW + 0.01 - float(p[bad, 2].min())
    top = float(ctrl.m.jnt_range[ctrl.jids[side][0], 1]) - 0.005
    return up if q[0] + up <= top else 0.0


def _schedule(ctrl, goal, keep_out, side, first=None, then=None, grip=None, held=None, secs=2.0, most=12, other=None, pace=1.0, up=0.0, **how):
    """What plan gives, for one way of doing it. up: m to lift the arm by once it is through with `first` and there is room,
    until `then`, or until just before it arrives."""
    m, d = ctrl.m, ctrl.d
    dt = m.opt.timestep
    start = np.array([d.qpos[m.joint(j).qposadr[0]] for j in JOINTS])
    goal = np.array([goal[0], goal[1], start[2] + wrap(goal[2] - start[2])])
    here = d.qpos[ctrl.qadr[side]].copy()
    A1 = A2 = None
    q1 = here
    if first is not None:
        A1 = arm_way(ctrl, side, first, held=held, secs=secs)
        if A1 is None:
            return "no way for the arm before driving"
        q1 = np.asarray(first, float)
    see = Around(ctrl, side, held, grip)
    every = max(1, int(round(LOOK / dt)))
    low, U, back = q1, None, 2.0 * np.pi * up
    if up:
        q1 = low + np.r_[up, np.zeros(5)]
        U = arm_way(ctrl, side, [(q1, max(0.5, back))], q0=low)
        then = [(low, max(0.5, back))] if then is None else then
    if then is not None:
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        see.begin(CLEAR[0], [(goal, q1)])
        see.near(goal, q1)
        d2.qpos[:] = see.pd.qpos
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_comPos(m, d2)
        A2 = arm_way(ctrl, side, then, d2, q1, held, secs)
        if A2 is None:
            return "no way for the arm on arrival"
    A3 = None
    if other is not None:  # worked out for when this arm is through with its first move
        d3 = mujoco.MjData(m)
        see.begin(CLEAR[0], [(goal, q1)])
        see.near(goal, q1)
        d3.qpos[:] = see.pd.qpos
        mujoco.mj_kinematics(m, d3)
        mujoco.mj_comPos(m, d3)
        A3 = arm_way(ctrl, OTHER[side], other, d3, None, None, secs)
        if A3 is None:
            return "no way for the other arm"
        both = A1 is not None and _arms_clear(ctrl, side, A1, A3, every)
    o0 = d.qpos[ctrl.qadr[OTHER[side]]].copy()
    n1 = 0 if A1 is None else len(A1)
    n2 = 0 if A2 is None else len(A2)
    nu = 0 if U is None else len(U)
    ends = [(start, here), (start, low), (goal, q1)] + ([(goal, A2[-1])] if n2 else [])
    for clear in CLEAR:
        see.near(goal, q1, o0)
        see.begin(clear, ends)
        for way in itertools.islice(way_there(start, goal, keep_out, dt, **how), most):
            if pace < 1.0:  # the same way, slower
                x = np.linspace(0, len(way) - 1, int(len(way) / pace))
                way = np.stack([np.interp(x, np.arange(len(way)), way[:, i]) for i in range(3)], 1)
            nb = len(way)
            if not up and not all(see.free(way[k], q1) for k in range(nb - 1, -1, -2 * every)):
                continue
            base = lambda k, s: way[np.clip(k - s, 0, nb - 1)]  # noqa: E731, B023
            jump = int(SHIFT / dt)
            s1 = 0
            if n1:
                for s1 in [*range(0, n1, jump), n1]:
                    if all(see.free(base(k, s1), A1[k]) for k in range(s1, n1, every)):
                        break
            n0, su = n1, n1
            if up:
                for su in range(n1, max(n1, s1 + nb) + 1, jump):
                    if all(see.free(base(k, s1), low if k < su else U[min(k - su, nu - 1)]) for k in range(n1, s1 + nb, 2 * every)):
                        break
                else:
                    continue
                n0 = su + nu
            s2, tries = s1 + nb, [None]
            if n2:
                all_s2 = [*range(max(n0, s1 + nb - n2), s1 + nb, jump), max(n0, s1 + nb)]
                tries = [s2 for s2 in all_s2 if all(see.free(base(k, s1), A2[k - s2]) for k in range(s2, min(s1 + nb, s2 + n2), every))] or all_s2[-1:]
                tries = tries[:: max(1, len(tries) // 3)] if hands.RULE else tries[:1]
            s3, n3 = 0, 0
            if A3 is not None:
                n3 = len(A3)
                at = lambda k: A1[k] if k < n1 else q1  # noqa: E731
                for s3 in [*([0] if both else []), *range(n1, max(n1, s1 + nb), jump), max(n1, s1 + nb)]:
                    if all(see.free(base(k, s1), at(k), A3[min(k - s3, n3 - 1)]) for k in range(s3, max(s1 + nb, n1), every)):
                        break
                see.near(goal, q1, o0)
            best = None
            for s2 in tries:
                n = max(s1 + nb, n0, s3 + n3, s2 + n2 if n2 else 0)
                arm = None
                if n1 or n2 or up:
                    arm = np.tile(q1, (n, 1))
                    if up:
                        arm[:su] = low
                        arm[su:su + nu] = U
                    if n1:
                        arm[:n1] = A1
                    if n2:
                        arm[s2:s2 + n2] = A2
                        arm[s2 + n2:] = A2[-1]
                far = None if A3 is None else np.vstack([np.tile(o0, (s3, 1)), A3, np.tile(A3[-1], (n - s3 - n3, 1))])
                todo = dict(base=way[np.clip(np.arange(n) - s1, 0, nb - 1)], arm=arm, other=far, clear=clear, base_s=nb * dt, arm_s=(n1 + nu + n2) * dt,
                            waited_s=s1 * dt, total_s=n * dt, crept_s=0.0)
                if hands.RULE:
                    todo = _creep(see, todo, here, o0, dt, d)
                if best is None or _cost(todo) < _cost(best):
                    best = todo
            return best
    return f"no clear way for the base: {see.blocker}" + (f" {np.round(start, 2).tolist()} to {np.round(goal, 2).tolist()}" if see.blocker == "keep_out" else "")


def _fingers_from(ctrl, side, arm, to) -> int:
    """From which step of the arm's way on the fingers can go to `to` without hitting the robot itself: closed they may fit
    beside the upper arm, and open too, but not half open. The start if that is never so."""
    d2 = mujoco.MjData(ctrl.m)
    d2.qpos[:] = ctrl.d.qpos
    now = abs(d2.qpos[ctrl.m.joint(f"joint_{side}7r").qposadr[0]])
    for k in range(0, 1 if arm is None else len(arm), 20):
        if arm is not None:
            d2.qpos[ctrl.qadr[side]] = arm[k]
        for w in np.linspace(now, to, 6):
            g.open_fingers(ctrl.m, d2, side, w)
            if g.self_gap(ctrl.m, d2, side) < g.SELF_STOP:
                break
        else:
            return k
    return 0


def play(ctrl, side, todo, grip=None, settle=0.3):
    """Carry it out, one step of the simulation at a time."""
    m, d = ctrl.m, ctrl.d
    dt = m.opt.timestep
    adr = [m.joint(j).qposadr[0] for j in JOINTS]
    act = [m.actuator(j).id for j in JOINTS]
    base, arm = todo["base"], todo["arm"]
    fingers = {s: (_fingers_from(ctrl, s, arm if s == side else None, w), w) for s, w in (grip or {}).items()}
    v = np.gradient(base, dt, axis=0) if len(base) > 1 else np.zeros_like(base)
    if arm is not None:
        aids = ctrl.aids[side]
        lead = ctrl.planner.lead[side] if ctrl.planner is not None else 0.0
        off = (np.array([d.ctrl[a] for a in aids]) - d.qpos[ctrl.qadr[side]]) if ctrl.planner is not None else np.zeros(6)
        speed = np.gradient(arm, dt, axis=0) if len(arm) > 1 else np.zeros_like(arm)
        fade = np.linspace(1, 0, len(arm))[:, None]
        cmd = np.clip(arm + off * fade + speed * lead, *m.actuator_ctrlrange[aids].T)
    far, lead2 = todo.get("other"), 0.0
    if far is not None:
        oids = ctrl.aids[OTHER[side]]
        off2 = (np.array([d.ctrl[a] for a in oids]) - d.qpos[ctrl.qadr[OTHER[side]]]) if ctrl.planner is not None else np.zeros(6)
        lead2 = ctrl.planner.lead[OTHER[side]] if ctrl.planner is not None else 0.0
        far = np.clip(far + off2 * np.linspace(1, 0, len(far))[:, None] + np.gradient(far, dt, axis=0) * lead2, *m.actuator_ctrlrange[oids].T)
    for k in range(len(base)):
        for s, (at, w) in fingers.items():
            if k == min(at, len(base) - 1):
                ctrl.set(g.GRIPPER[s], w)
        e = base[k] - d.qpos[adr]
        h = d.qpos[adr[2]]
        u, w = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        ahead = v[k][:2] @ u + 3.0 * (e[:2] @ u)  # what two wheels can do: forwards, and turn
        turn = v[k][2] + 4.0 * wrap(e[2]) + 8.0 * (v[k][:2] @ u) * (e[:2] @ w)
        d.ctrl[act] = [ahead * u[0], ahead * u[1], turn]
        if arm is not None:
            d.ctrl[aids] = cmd[k]
        if far is not None:
            d.ctrl[oids] = far[k]
        ctrl.step(k == len(base) - 1 or arm is None and k % 5 == 0)
    d.ctrl[act] = 0.0
    if arm is not None:
        for _ in range(int(0.5 / dt)):
            if np.max(np.abs(d.qpos[ctrl.qadr[side]] - arm[-1])) < 0.01:
                break
            ctrl.step()
    ctrl.run(settle)


LOG: list = []


def go(ctrl, goal, keep_out, side="r", first=None, then=None, grip=None, settle=0.3, secs=2.0, held=None, **how) -> bool:
    """See above. held: name of what the hand holds, for a robot without a planner (which knows).
    pace: this share of the usual driving speed. other: joints for the other arm, which moves once this one has made its `first` move. False, without moving, if no way was found: do it one after the other then."""
    m, d = ctrl.m, ctrl.d
    held = m.body(held).id if held else ctrl.planner.held_body(side) if ctrl.planner is not None else None
    t0 = float(d.time)
    todo = plan(ctrl, goal, keep_out, side, first, then, grip, held, secs, **how)
    if isinstance(todo, str):
        LOG.append(dict(at=round(t0, 1), why=todo))
        return False
    play(ctrl, side, todo, grip, settle)
    at = np.array([d.qpos[m.joint(j).qposadr[0]] for j in JOINTS])
    LOG.append(dict(at=round(t0, 1), base_s=round(todo["base_s"], 1), arm_s=round(todo["arm_s"], 1), took_s=round(float(d.time) - t0, 1), crept_s=round(todo["crept_s"], 1),
                    off_mm=round(1000 * float(np.hypot(*(at[:2] - np.asarray(goal[:2])))), 1)))
    return True
