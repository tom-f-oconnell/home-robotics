"""Dusting flat tops and shelves with a short fluffy duster (Swiffer Duster kind): dust_tops.

The base stands still in front of a piece of furniture and the arm strokes the duster over it. The strokes come
from homebot/surfaces.py: they go round what stands there, and what stays undusted is known beforehand.
pick_tool and put_back_tool get the duster and bring it back.

Written by Claude in the project thread, 2027-01-01."""

import dataclasses
import math

import numpy as np

from homebot.core import Check, SkillResult, skill
from homebot.eyes import look, sees
from homebot.skills.manipulation import _tool_hand_pose, holding_checks, item_bodies, item_grasp_rel, park_idle
from homebot.skills.tidy import drive
from homebot.surfaces import Cover, Thing, Tool
from sim.household import duster as dg  # the duster's sizes, as the household's list would have them

GIVE = 0.014  # m the fluff is pressed flat: about 1 N
SPEED = 0.22  # m/s along a stroke
HOVER = 0.045  # m the fluff is lifted between strokes
OUT = 0.11  # m: the fluff's middle this far in front of the edge is outside
MID = (dg.HEAD[0] + dg.HEAD[1]) / 2
HAND_BACK = MID - dg.FORK + dg.FORK * math.cos(dg.BEND)  # level distance from the fluff's middle back to the hand
HAND_UP = dg.R - GIVE + dg.FORK * math.sin(dg.BEND)  # the hand above the top while stroking
LATERAL = (np.arange(0.14, 0.721, 0.02), np.arange(-0.60, 0.601, 0.02))  # the hand's places in the base's frame


def tool_shape() -> Tool:
    """What of the duster and the hand has to stay clear of things. The fluff itself may brush them."""
    h0 = dg.R - GIVE
    parts = [(s, 0.020, h0, 0.012) for s in np.arange(-0.068, 0.091, 0.02)]  # the fork with some fluff round it
    parts.append((-0.078, 0.015, h0, 0.012))  # its tip
    soft = len(parts), dg.R
    for t in np.arange(0.0, dg.FORK + 0.01, 0.025):  # the handle, rising
        parts.append((MID - dg.FORK + t * math.cos(dg.BEND), 0.020, h0 + t * math.sin(dg.BEND), 0.012))
    parts += [(HAND_BACK - 0.01, 0.06, HAND_UP, 0.03), (HAND_BACK + 0.06, 0.105, HAND_UP + 0.025, 0.055), (HAND_BACK + 0.12, 0.105, HAND_UP + 0.05, 0.055)]
    w = math.sqrt(dg.R**2 - (dg.R - GIVE) ** 2)
    return Tool(half=(w, (dg.HEAD[1] - dg.HEAD[0]) / 2), parts=tuple(parts), soft=soft, angles=tuple(np.radians([0, 25, -25, 50, -50])), room=0.008, overhang=0.02, front=0.07)


TOOL = tool_shape()


class Reach:
    """Where a hand can be held level with the handle's slope, in the base's frame: for each way it may point, a grid of
    places with one arm shape each. The lift gives the height, so one table does for every top."""

    def __init__(self, robot, hand, elbow):
        self.r, self.hand, self.elbow, self.mixes, self.got = robot, hand, elbow, {}, {}  # elbow: which way it bends. A stroke can't change that

    def at(self, turn, z=None):
        """(ok (nx, ny), q (nx, ny, 6), z): turn is the way the duster points, from the base's own heading; z the hand's height
        (in steps of 5 cm: the arm meets the head or the base at some heights only)."""
        turn = round(turn / 0.05) * 0.05
        if turn not in self.mixes:
            self.mixes[turn] = self._mixes(turn)
        best, z0, lift = self.mixes[turn]
        z = z0 if z is None else z
        key = turn, round(z / 0.05)
        if key not in self.got:
            import grasping as g
            import mujoco

            from homebot.robot import SIDE

            r, side = self.r, SIDE[self.hand]
            d2 = mujoco.MjData(r.m)
            d2.qpos[:] = r.d.qpos
            g._set_base(r.m, d2, 0, 0, 0)
            c = type(r.ctrl)(r.m, d2)
            xs, ys = LATERAL
            ok, Q = np.zeros((len(xs), len(ys)), bool), np.zeros((len(xs), len(ys), 6))
            for (i, j), (_, q) in best.items():
                q = q.copy()
                q[0] += z - z0
                if not lift[0] <= q[0] <= lift[1]:
                    continue
                d2.qpos[c.qadr[side]] = q
                mujoco.mj_forward(r.m, d2)
                if r.self_room(d2)[0] > 0.025:
                    ok[i, j], Q[i, j] = True, q
            # a place only counts if the ones beside it do: near the edge of the reach the last mm of a solution are missing
            full = ok.copy()
            for ax in (0, 1):
                for by in (-1, 1):
                    n = np.roll(full, by, ax)
                    n[(0 if by == 1 else -1,) if ax == 0 else (slice(None), 0 if by == 1 else -1)] = False
                    ok &= n
            self.got[key] = ok, Q, z
        return self.got[key]

    def _mixes(self, turn):
        """{(i, j): (off, joint values)}, the height they are for, and the lift's range."""
        import mujoco

        import grasping as g
        from homebot.robot import SIDE

        r, side = self.r, SIDE[self.hand]
        d2 = mujoco.MjData(r.m)
        d2.qpos[:] = r.d.qpos
        g._set_base(r.m, d2, 0, 0, 0)
        c = type(r.ctrl)(r.m, d2)
        xs, ys = LATERAL
        lim = r.m.jnt_range[c.jids[side]]
        # shoulder, elbow and the joint after it all turn about the vertical: keep the other joints as they are in one level
        # pose, and every mix of those three with the same sum points the hand the same way
        if not hasattr(self, "level"):
            q, err = c.ik_pose(side, np.array([0.45, 0.2 if side == "l" else -0.2, r.tcp_pose(self.hand)[0][2]]), hand_R(0.0), iters=200)
            assert err < 0.005, "no level pose found"
            d2.qpos[c.qadr[side]] = q
            mujoco.mj_kinematics(r.m, d2)
            up = np.sign([d2.xaxis[j][2] for j in c.jids[side][1:4]])
            self.level = q, up
        q0, up = self.level
        d2.qpos[c.qadr[side]] = q0
        adr, site = c.qadr[side], r.m.site(f"{side}_tcp").id
        total = up @ q0[1:4] + turn
        z, best = None, {}
        for q2 in np.linspace(*lim[1], 91):
            for q3 in np.linspace(*((BENT, lim[2][1]) if self.elbow else (lim[2][0], -BENT)), 46):
                q4 = (total - up[0] * q2 - up[1] * q3) * up[2]
                q4 = (q4 + math.pi) % (2 * math.pi) - math.pi
                if not lim[3][0] + 0.05 < q4 < lim[3][1] - 0.05:
                    continue
                d2.qpos[adr[1:4]] = q2, q3, q4
                mujoco.mj_kinematics(r.m, d2)
                p = d2.site_xpos[site]
                z = float(p[2])
                i, j = round((p[0] - xs[0]) / 0.02), round((p[1] - ys[0]) / 0.02)
                if 0 <= i < len(xs) and 0 <= j < len(ys):
                    k, off = (i, j), math.hypot(p[0] - xs[i], p[1] - ys[j])
                    if k not in best or off < best[k][0]:
                        best[k] = off, np.r_[q0[0], q2, q3, q4, q0[4:]]
        return best, z, lim[0]

    def mask(self, turn, P, z):
        """Whether places P (n, 2) in the base's frame are in reach."""
        ok, _, _ = self.at(turn, z)
        xs, ys = LATERAL
        i, j = np.rint((P[:, 0] - xs[0]) / 0.02).astype(int), np.rint((P[:, 1] - ys[0]) / 0.02).astype(int)
        inside = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(ys))
        return inside & ok[np.clip(i, 0, len(xs) - 1), np.clip(j, 0, len(ys) - 1)]

    def shape(self, turn, p, z):
        """Joint values for the hand near p at height z: a start for the exact solution."""
        ok, Q, z0 = self.at(turn, z)
        xs, ys = LATERAL
        q = Q[int(np.clip(np.rint((p[0] - xs[0]) / 0.02), 0, len(xs) - 1)), int(np.clip(np.rint((p[1] - ys[0]) / 0.02), 0, len(ys) - 1))].copy()
        q[0] += z - z0
        return q


def duster_R(heading):
    """The duster's rotation when its fluff lies flat and points along `heading` (world)."""
    f = np.array([math.cos(heading), math.sin(heading), 0.0])
    Rf = np.stack([[0, 0, 1.0], np.cross(f, [0, 0, 1.0]), f], 1)
    return Rf @ dg.flat_to_hand().T


def hand_R(heading):
    return duster_R(heading)  # the hand is taken to hold it straight; what is really so goes in through the held pose


BENT = 0.1  # rad: with a straighter elbow to start from, the arm often can't follow the way in, and 0.2 reaches less far
UNSEEN = 0.05  # m more room round a thing the camera hasn't found yet: it may stand that far from where it was


def tuck(ctx, hand):
    """The other arm to its side; if the furniture leaves no way for it, from a little further back."""
    from .pouring import _back_off

    if park_idle(ctx, hand) is False and not (_back_off(ctx) and park_idle(ctx, hand)):
        ctx.note("the other arm stays out", hand=hand)


def look_over(ctx, name, seen):
    """Look at what stands on a top, once from each place to stand, nearest first; the other things a look found stay put."""
    here = np.array(ctx.robot.base_pose()[:2])
    todo = [k for k, t in ctx.memory["on_top"].items() if t == name and ctx.world.known(k) and k not in ctx.memory.get("held", {}).values()]
    for k in sorted(todo, key=lambda k: np.linalg.norm(ctx.world.pose(k)[0][:2] - here)):
        if look(ctx, k).get(k):
            seen.add(k)
    if set(todo) - seen:
        ctx.note("not seen, taken to stand where it was", top=name, items=sorted(set(todo) - seen))


def things_on(ctx, name):
    """The outlines of what stands on a top, where the robot has them."""
    out = []
    for k, t in ctx.memory["on_top"].items():
        if t != name:
            continue
        p, R = ctx.world.pose(k)
        e, yaw = ctx.tools.get(k), math.atan2(R[1, 0], R[0, 0])
        room = UNSEEN if k not in getattr(ctx.world, "seen", {k: 0}) else 0.012 if e["kg"] < 0.3 else 0.006
        room += 0.02 * (k in ctx.memory.get("put_back", ()))  # it stands where it belongs: a brush now would spoil that
        c, s = math.cos(yaw), math.sin(yaw)
        for (dx, dy), half, height, low in e.get("outlines") or [((0, 0), e["half_size_m"], e["height_m"], 0.0)]:
            tall = height + (0.02 if e["kg"] < 0.3 else 0.0)  # nor pass so low over a light thing that a sagging handle drags it along
            out.append(Thing(k, (p[0] + c * dx - s * dy, p[1] + s * dx + c * dy), tuple(half), yaw, tall, low, room))
    return out


class Duster:
    def __init__(self, ctx, hand):
        self.ctx, self.r, self.hand = ctx, ctx.robot, hand
        r = ctx.robot
        if not hasattr(r, "_dust_reach"):
            r._dust_reach = {}
        self.modes = r._dust_reach.setdefault(hand, [Reach(r, hand, e) for e in (True, False)])
        self.reach = self.modes[0]
        self.sag, self.trail, self.entry = 0.0, [], None

    # geometry between the top's frame and the hand ------------------------
    def hand_pose(self, top, angle, p, lift=0.0):
        """Hand pose that has the fluff's middle over p (the top's frame), pressed (lift 0) or raised."""
        head = top.yaw + math.pi / 2 + angle
        R = duster_R(head)
        xy = top.world(p)
        at = np.array([*xy, top.center[2] + dg.R - GIVE + lift + self.sag]) - R @ dg.along(MID)
        return _tool_hand_pose(self.ctx.memory["tool_in_hand"][self.hand]["rel"], at, R)

    def to_base(self, top, angle, P, base):
        """Where the hand is for head places P, in the base's frame."""
        head = top.yaw + math.pi / 2 + angle
        H = top.world(P) - HAND_BACK * np.array([math.cos(head), math.sin(head)])
        d, c, s = H - base[:2], math.cos(base[2]), math.sin(base[2])
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)

    def reach_fn(self, top, base):
        z = top.center[2] + HAND_UP
        lo, hi = self.heights()
        if not lo <= z <= hi - HOVER:
            return lambda ang, P: np.zeros(len(P), bool)
        def ok(ang, P):
            P = np.asarray(P, float)
            got = self.reach.mask(top.yaw + math.pi / 2 + ang - base[2], self.to_base(top, ang, P, base), z)
            if top.ceiling is not None and got.any():  # and the places outside where it goes straight in
                s = np.maximum((P[:, 1] + top.half[1] + OUT) / math.cos(ang), 0)
                for f in (1.0, 0.5):
                    got &= self.reach.mask(top.yaw + math.pi / 2 + ang - base[2], self.to_base(top, ang, P + f * s[:, None] * [math.sin(ang), -math.cos(ang)], base), z)
            return got

        return ok

    def heights(self):
        """The lowest and highest the hand gets in this posture."""
        ok, Q, z0 = self.reach.at(0.0)
        from homebot.robot import SIDE

        lo, hi = self.r.m.jnt_range[self.r.ctrl.jids[SIDE[self.hand]][0]]
        q = float(np.median(Q[ok][:, 0]))
        return z0 + lo - q + 0.003, z0 + hi - q - 0.003

    # where to stand ---------------------------------------------------------
    def enough_here(self, top, cover, share=0.8):
        """The arm shape table that lets it do most of what is left from where the base is now, or None."""
        left, base = cover.free & ~cover.done, self.r.base_pose()
        for mode in self.modes:
            self.reach = mode
            f, m = self.reach_fn(top, base), np.zeros(len(left), bool)
            for ang in TOOL.angles:
                xs, ys, ok = cover._grid(TOOL, ang)
                G = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)[ok.ravel()][::3]
                for p in G[f(ang, G)] if len(G) else ():
                    m |= cover.swept(TOOL, ang, p, p)
            if left.any() and (m & left).sum() > share * left.sum():
                return mode
        return None

    def stands(self, top, cover, only=None, most=6, least=0.010):
        """Base poses in front of a top, best first, each for what the ones before leave. [((base, arm shape table), m2)]"""
        r, out, fine = self.r, [], cover
        need = fine.free & ~fine.done & (True if only is None else only)
        cover = Cover(top, fine.things, size=0.025, step=0.04)  # coarse will do for this
        near = np.rint((cover.cells + top.half) / (2 * np.array(top.half)) * [fine.nx, fine.ny] - 0.5).astype(int)
        left = cover.free & need.reshape(fine.nx, fine.ny)[np.clip(near[:, 0], 0, fine.nx - 1), np.clip(near[:, 1], 0, fine.ny - 1)]
        if not left.any():
            return out
        nav = getattr(r, "navigator", None)
        if nav is not None:
            nav.survey(r, item_bodies(self.ctx, "duster"))
        # for each way of pointing: the cells every head place covers
        sets = []
        for ang in TOOL.angles:
            xs, ys, ok = cover._grid(TOOL, ang)
            G = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)[ok.ravel()]
            if len(G):
                sets.append((ang, G, np.array([cover.swept(TOOL, ang, p, p) for p in G])))
        cands = []
        for turn in (0.0, 0.4, -0.4):
            for back in (0.45, 0.55, 0.65, 0.75, 0.85):
                for x in np.arange(-top.half[0] - 0.3, top.half[0] + 0.31, 0.10):
                    xy = top.world((x, -top.half[1] - back))
                    base = (float(xy[0]), float(xy[1]), float(top.yaw + math.pi / 2 + turn))
                    if r.keep_out is not None and r.keep_out(*base):
                        continue
                    way = nav.lower_bound(*base) if nav is not None else 0.0
                    if not np.isfinite(way):
                        continue
                    for mode in self.modes:
                        self.reach = mode
                        f = self.reach_fn(top, base)
                        m = np.zeros(len(left), bool)
                        for ang, G, S in sets:
                            k = f(ang, G)
                            if k.any():
                                m |= S[k].any(0)
                        if (m & left).any():
                            cands.append(((base, mode), m, way))
        while cands and len(out) < most:
            v = [float((m & left).sum()) * cover.area - 0.0015 * w for _, m, w in cands]
            k = int(np.argmax(v))
            base, m, _ = cands[k]
            new = float((m & left).sum()) * cover.area
            if new < least:
                break
            out.append((base, new))
            left = left & ~m
        return out

    # moving -----------------------------------------------------------------
    def line(self, poses, seed=None):
        return self.r.arm_line(self.hand, poses, seed=seed, ignore=item_bodies(self.ctx, "duster"), step=0.03, tol=0.006, tries=1, joint_step=0.6)

    def now(self):
        from homebot.robot import SIDE

        return np.array([self.r.d.ctrl[a] for a in self.r.ctrl.aids[SIDE[self.hand]]])

    def glide(self, qs, seconds):
        self.trail += [self.now(), *qs]
        self.r.glide(self.hand, qs, seconds)

    def go(self, top, cover, ways, ang, p, here):
        """Bring the fluff over p, raised by HOVER. here: (angle, place) it is at on this top, or None. Returns whether it got there."""
        goal = self.hand_pose(top, ang, p, HOVER)
        if here is not None:
            way = ways.way(ang, p)
            if way:
                poses = [self.hand_pose(top, a, q, HOVER) for a, q in way] + [goal]
                legs = self.line([self.r.tcp_pose(self.hand), *poses], self.now())
                if legs:
                    self.glide([q for leg in legs for q in leg], max(0.25, ways.far(ang, p) / 0.35))
                    return True
            if not self.leave(top, cover, *here):
                return False
        # in from outside: planned to a place in front of the top, then straight in; or from above
        via = []
        x, y, yaw = self.r.base_pose()
        if top.ceiling is not None:
            s = (p[1] + top.half[1] + OUT) / math.cos(ang)
            first = (p[0] + s * math.sin(ang), p[1] - s * math.cos(ang)) if s > 0 else p
            start = self.hand_pose(top, ang, first, HOVER)
        else:
            most = self.heights()[1] - top.center[2] - HAND_UP - 0.01
            edge = ways.edge(ang, p)
            if edge:  # down at the front edge, and from there between the things
                ang0, first = edge[0]
                start = self.hand_pose(top, ang0, first, min(0.10, most))
                via = [self.hand_pose(top, a, q, HOVER) for a, q in edge]
                ang = ang0
            else:
                start = self.hand_pose(top, ang, p, min(0.12, most))
        turn = top.yaw + math.pi / 2 + ang - yaw
        c, s_ = math.cos(yaw), math.sin(yaw)
        d = start[0][:2] - [x, y]
        loc = (c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1])
        legs = self.line([start, *via, goal], self.reach.shape(turn, loc, start[0][2]))
        if legs is None or not self.r.arm_to(self.hand, legs[0][0]):
            self.why = self.r.last_unreachable
            return False
        self.trail, self.entry = [], edge[0] if top.ceiling is None and edge else None
        self.glide([q for leg in legs for q in leg], max(0.4, sum(float(np.linalg.norm(b[0] - a[0])) for a, b in zip([start, *via], [*via, goal])) / 0.25))
        return True

    def above(self, top, cover, ang, p):
        """Whether it can come straight down on p from over everything around it."""
        return top.ceiling is None and self.heights()[1] - top.center[2] - HAND_UP > 0.12 and all(cover.fits(TOOL, ang, [p], up)[0] for up in (0.12, 0.22, 0.32, 0.45))

    def leave(self, top, cover, ang, p):
        """Out of a compartment, or off an open top: back to its front edge and up."""
        if top.ceiling is not None:
            return self.out(top, cover, ang, p)
        ways = [self.ways.edge(ang, p)]
        if self.entry:  # the place it came in by was in reach
            self.ways.start(ang, p)
            back = self.ways.way(*self.entry)
            ways.insert(0, back[::-1] if back else None)
        for edge in ways:
            if not edge:
                continue
            poses = [self.hand_pose(top, a, q, HOVER) for a, q in edge[::-1]] + [self.hand_pose(top, *edge[0], 0.10)]
            legs = self.line([self.r.tcp_pose(self.hand), *poses], self.now())
            if legs:
                s = sum(math.dist(u[1], v[1]) for u, v in zip(edge, edge[1:]))
                self.glide([q for leg in legs for q in leg], max(0.4, s / 0.3 + 0.3))
                return True
        up = min(max([t.height for t in cover.things] or [0]) + 0.05, self.heights()[1] - top.center[2] - HAND_UP - 0.01)
        if all(cover.fits(TOOL, ang, [p], h)[0] for h in np.arange(HOVER, max(up, 0.05) + 0.03, 0.03)):
            legs = self.line([self.r.tcp_pose(self.hand), self.hand_pose(top, ang, p, max(up, 0.05))], self.now())
            if legs:
                self.glide(legs[1], max(0.3, up / 0.3))
                return True
        self.glide(self.trail[::-1], 1.0)  # the way it came, stroke by stroke
        return True

    def out(self, top, cover, ang, p):
        """Straight back out of a compartment."""
        s = (p[1] + top.half[1] + OUT) / math.cos(ang)
        if s <= 0:
            return True
        to = self.hand_pose(top, ang, (p[0] + s * math.sin(ang), p[1] - s * math.cos(ang)), HOVER)
        legs = self.line([self.r.tcp_pose(self.hand), self.hand_pose(top, ang, p, HOVER), to], self.now())
        if legs is None:
            self.why = self.r.last_unreachable
            return False
        self.glide([q for leg in legs for q in leg], max(0.4, s / 0.3))
        return True

    def stroke(self, top, s):
        """Down, along, up. Returns whether it was done."""
        n = max(2, int(s.length / 0.10) + 1)
        way = [self.hand_pose(top, s.angle, np.asarray(s.a) + t * np.subtract(s.b, s.a)) for t in np.linspace(0, 1, n)]
        up = self.hand_pose(top, s.angle, s.b, HOVER)
        legs = self.line([self.r.tcp_pose(self.hand), *way, up], self.now())
        if legs is None:
            self.why = self.r.last_unreachable
            return False
        self.glide(legs[1], 0.35)
        # the arm hangs a little: see how far the hand is from where it should be, and make that good from now on
        off = float(way[0][0][2] - self.r.tcp_pose(self.hand)[0][2])
        self.sag = float(np.clip(self.sag + 0.5 * off, -0.01, 0.015))
        if s.length > 0.005:
            self.glide([q for leg in legs[2:-1] for q in leg], max(0.3, s.length / SPEED))
        self.glide(legs[-1], 0.3)
        return True

    def carry(self, z=1.05):
        """Fluff hanging down close to the robot, for driving. z: how high the hand is then (m)."""
        shape = self.r.carry_shape(self.hand, 0.06)
        if shape is None:
            return False
        q = np.r_[np.clip(z - shape["z0"], 0, 1.5), shape["q"]]
        for up in (0.0, 0.10, 0.25):  # from close beside something the planner sees no way: a little higher first
            if up and not self.r.raise_hand(self.hand, up):
                continue
            if self.r.arm_to(self.hand, q):
                return True
        self.ctx.note("arm not drawn in", why=str(self.r.last_unreachable)[:200])
        return False


def _ends_free(cov, s):
    """The stroke without the bits at its ends where the raised head, its fluff hanging down, would meet something; None if little is left."""
    a, b = np.asarray(s.a, float), np.asarray(s.b, float)
    n = max(1, math.ceil(s.length / 0.01))
    t = np.linspace(0, 1, n + 1)
    solid = Cover(cov.top, [k for k in cov.things if k.low <= 0.005])  # brushing what hangs above (a TV's screen) with the fluff is no harm
    ok = np.flatnonzero(solid.fits(TOOL, s.angle, a + t[:, None] * (b - a), HOVER))
    if not len(ok) or (ok[-1] - ok[0]) < 0.3 * n and s.length > 0.005:
        return None
    if len(ok) == n + 1:
        return s
    a, b = tuple(a + t[ok[0]] * (b - a)), tuple(a + t[ok[-1]] * (b - a))
    return dataclasses.replace(s, a=a, b=b, mask=cov.swept(TOOL, s.angle, a, b))


def _half(cover, s):
    """The first half of a stroke, where the arm can't do all of it."""
    b = tuple((np.array(s.a) + s.b) / 2)
    return dataclasses.replace(s, b=b, mask=cover.swept(TOOL, s.angle, s.a, b))


def _next(strokes, ways, here):
    """Take the nearest stroke off the list, turned the way round that starts nearer."""
    def far(s, e):
        return ways.far(s.angle, e) if here is not None else math.dist(e, (0, 0)) + 0.1 * abs(s.angle)
    best = min(((min(far(s, s.a), 9.0) + 1e-3 * i, i, False) for i, s in enumerate(strokes)), default=None)
    back = min(((min(far(s, s.b), 9.0) + 1e-3 * i, i, True) for i, s in enumerate(strokes)), default=None)
    _, i, turned = min(best, back)
    s = strokes.pop(i)
    return dataclasses.replace(s, a=s.b, b=s.a) if turned else s


@skill(start="the hand holds the duster; the tops' places and what stands on them are known",
       success="at least 90% of what the plan could reach was stroked with the fluff pressed on it, and the duster is still held",
       recovery="dust again what is left (it remembers); move things aside first if they block much", hands="one", status="candidate",
       tags=("tool", "dust", "clean"))
def dust_tops(ctx, tops: list, hand: str = "left", tool: str = "duster", max_stands: int = 6, rest: bool = False):
    """Stroke a fluffy duster over shelves and other flat tops, round whatever stands on them. Keeps the tally of
    what was dusted per top in memory, so calling it again only does what is left. rest: go for small patches too, as where something stood."""
    r = ctx.robot
    D = Duster(ctx, hand)
    covers = ctx.memory.setdefault("dusting", {})
    rows = {}
    tuck(ctx, hand)
    for name in tops:
        top = ctx.memory["tops"][name]
        cov = Cover(top, things_on(ctx, name))
        if name in covers:
            cov.done |= covers[name].done
        covers[name] = cov
        if not sees(ctx):  # how it hangs in the hand by now; by camera the robot doesn't know that yet
            ctx.memory["tool_in_hand"][hand]["rel"] = item_grasp_rel(ctx, tool, [hand])[hand]
        t0, n, failed, seen = r.d.time, 0, 0, set()
        small = 0.003 if rest else 0.010
        stay = None if rest else D.enough_here(top, cov)
        if stay is None:
            D.carry()
        stands = [((r.base_pose(), stay), 0.0)] if stay is not None else D.stands(top, cov, most=max_stands, least=small)
        again = True
        for (base, D.reach), _new in stands:
            bad = None
            if stay is None:
                D.carry()
                bad = drive(ctx, base, f"to {name}")
            if bad:
                ctx.note("did not get there", top=name, why=bad.failure)
                continue
            if sees(ctx):  # everything on it stands a little otherwise than remembered
                look_over(ctx, name, seen)
            fresh = Cover(top, things_on(ctx, name))  # a light thing may have been brushed a little to the side since
            fresh.done = cov.done
            cov = covers[name] = fresh
            f = D.reach_fn(top, base if stay is None else r.base_pose())
            D.ways = ways = cov.ways(TOOL, HOVER, f)
            gen, plan = cov.strokes(TOOL, reach=f, least=0.0012), []
            try:
                s = next(gen)
                while True:
                    s = _ends_free(cov, s)
                    fits = s is not None and (ways.edge(s.angle, s.a) is not None or D.above(top, cov, s.angle, s.a))  # it can get there
                    if fits:
                        plan.append(s)
                    s = gen.send(fits)
            except StopIteration:
                pass
            if not plan:
                continue
            here = None
            while plan:
                if here is not None:
                    ways.start(*here)
                s = _next(plan, ways, here)
                if not D.go(top, cov, ways, s.angle, s.a, here):
                    here = None  # not over the top any more, or can't tell
                elif D.stroke(top, s) or (s.length > 0.12 and D.stroke(top, s := _half(cov, s))):
                    cov.tick(s)
                    n += 1
                    here = (s.angle, s.b)
                    continue
                else:
                    here = (s.angle, s.a)
                failed += 1
                ctx.note("stroke left out", top=name, angle=round(math.degrees(s.angle)), a=np.round(s.a, 2).tolist(), why=str(getattr(D, "why", None))[:160])
            if here is not None:
                D.leave(top, cov, *here)
            if again and base is stands[-1][0][0]:  # what was left out may go from somewhere else
                again, stay = False, None
                D.carry()
                stands += D.stands(top, cov, most=2, least=0.015)
            if not all(c.passed for c in holding_checks(ctx, tool, [hand])):
                return SkillResult(False, [Check("still_held", False, tool, source="robot")], "dust:dropped")
        rows[name] = {"share": round(cov.share(), 3), "strokes": n, "left_out": failed, "stands": len(stands), "s": round(r.d.time - t0, 1), "blocked_m2": cov.blocked_by()}
        ctx.note("dusted", top=name, **rows[name])
    D.carry()
    checks = [Check("strokes_done", all(v["strokes"] and v["left_out"] <= 0.2 * (v["strokes"] + v["left_out"]) for v in rows.values()), rows, "at most 1 in 5 left out", "robot"), *holding_checks(ctx, tool, [hand])]
    return SkillResult.from_checks(checks, "dust:", {"tops": rows})


TURNED = math.radians(8)  # a duster turned this far in the fingers is set back in its stand and gripped again


def turned_in_hand(ctx, hand, item):
    """How far a tool has turned in the fingers since it was gripped (rad), from where it is seen to be now."""
    was, now = ctx.memory["straight_in_hand"], item_grasp_rel(ctx, item, [hand])[hand][1]
    return float(math.acos(np.clip((np.trace(was.T @ now) - 1) / 2, -1, 1)))


def straighten(ctx, hand, item):
    """Back into its stand as it hangs in the hand now, and a fresh grip. Returns the failed result, or None."""
    from ..manipulation import pick_tool, put_back_tool

    ctx.note("the duster has turned in the hand", deg=round(math.degrees(turned_in_hand(ctx, hand, item)), 1))
    ctx.memory["tool_in_hand"][hand]["rel"] = item_grasp_rel(ctx, item, [hand])[hand]
    res = put_back_tool(ctx, item, hand, rise=0.24)
    if not res.ok and all(c.passed for c in holding_checks(ctx, item, [hand])):
        ctx.note("not straightened, going on as it hangs", why=res.failure)
        return None
    if res.ok:
        res = pick_tool(ctx, item, hand, point="handle", lift=0.24, from_above=True)
    if res.ok:
        ctx.memory["straight_in_hand"] = ctx.memory["tool_in_hand"][hand]["rel"][1]
    return None if res.ok else res


MOVE_FOR = 0.003  # m2 of dust that moving a thing has to free


@skill(start="the left hand holds the duster; the tops' places and what stands on them are known",
       success="every top is dusted, also where small things stood; they stand where they stood, and what was worked round is on the map's list",
       recovery="call it again: it remembers what is dusted and what still has to go back", hands="both", status="candidate",
       tags=("tool", "dust", "clean", "tidy"))
def dust_and_tidy(ctx, tops: list, hand: str = "left", tool: str = "duster"):
    """Dust tops with one hand; with the other, move small things aside once the rest is dusted, dust where they stood and put them
    back. What can't or mustn't be moved is dusted round and flagged in ctx.memory["home"] (home_objects.Home), if there is one."""
    from .set_aside import can_move, set_aside, set_back

    other = "right" if hand == "left" else "left"
    checks, rows, flagged, moved = [], {}, {}, {}
    ctx.memory["straight_in_hand"] = ctx.memory["tool_in_hand"][hand]["rel"][1]

    def make_room(top):
        """The duster's arm above the other one while that moves things: at the same height, what it lifts meets the duster's forearm."""
        if ctx.memory["tops"][top].center[2] < 1.0:
            Duster(ctx, hand).carry(1.5)

    home, ids = ctx.memory.get("home"), ctx.memory.setdefault("home_ids", {})
    for name in tops:
        if turned_in_hand(ctx, hand, tool) > TURNED:
            bad = straighten(ctx, hand, tool)
            if bad:
                return bad
        res = dust_tops(ctx, [name], hand, tool)
        if res.failure and "dropped" in res.failure:
            return res
        cov = ctx.memory["dusting"][name]
        out, why_not = [], {}
        make_room(name)
        for k, m2 in sorted(cov.blocked_by().items(), key=lambda q: -q[1]):
            if m2 < MOVE_FOR:
                continue
            yes, why = can_move(ctx, k, other)
            if not yes:
                why_not[k] = why, m2
                continue
            # it must not stand where dust still lies, nor where it stands now
            dirt = cov.top.world(cov.cells[~cov.done][::3]).tolist()
            r1 = set_aside(ctx, k, name, dirt, other)
            if r1.ok:
                out.append(k)
            else:
                ctx.note("not moved", item=k, why=r1.failure)
                why_not[k] = ("no_room" if "no_room" in r1.failure else "not_seen" if "not seen" in r1.failure else "out_of_reach" if "stand" in r1.failure else "dropped", r1.failure), m2
                if k in ctx.memory.get("stood", {}):
                    out.append(k)  # lifted, and put down or dropped somewhere
                if other in ctx.memory.get("held", {}):
                    break  # still in the hand: it goes back next
        if out:
            res = dust_tops(ctx, [name], hand, tool, rest=True)
            if res.failure and "dropped" in res.failure:
                return res
        if out:
            make_room(name)
        for k in out:
            for _ in range(3):
                r2 = set_back(ctx, k, other)
                if r2.ok:
                    break
            moved[k] = r2.outputs.get("off_mm") if r2.ok else r2.failure
            checks.append(Check(f"{k}_back", r2.ok, moved[k], source="robot"))
        cov = ctx.memory["dusting"][name]
        waited = sum(m2 for k, m2 in cov.blocked_by().items() if k in out)  # dust under the things where they waited
        if waited >= 0.01 and other not in ctx.memory.get("held", {}):
            ctx.memory["put_back"] = set(out)
            res = dust_tops(ctx, [name], hand, tool, rest=True)
            if res.failure and "dropped" in res.failure:
                return res
        ctx.memory.pop("put_back", None)
        tuck(ctx, hand)
        cov = ctx.memory["dusting"][name]
        for k, (why, m2) in why_not.items():
            flagged[k] = {"on": name, "code": why[0], "why": why[1], "blocked_m2": m2}
            if home is not None:
                p, R = ctx.world.pose(k)
                e = ctx.tools.get(k)
                if k not in ids:
                    ids[k] = home.see(e["name"], pos=[float(v) for v in p], size=e["size_m"], yaw=math.atan2(R[1, 0], R[0, 0]), on=name).id
                if home.may_move(ids[k], default="none") != "no":
                    home.flag(ids[k], chore="dust_shelves", code=why[0], why=why[1], surface=name, blocked_m2=m2)
        rows[name] = {"share": round(cov.share(), 3), "moved": out, "left": sorted(why_not)}
        ctx.note("dusted and tidied", top=name, **rows[name])
    checks += holding_checks(ctx, tool, [hand])
    if not sees(ctx):  # so that it goes back into its stand upright
        ctx.memory["tool_in_hand"][hand]["rel"] = item_grasp_rel(ctx, tool, [hand])[hand]
    return SkillResult.from_checks(checks, "dust:", {"tops": rows, "moved": moved, "flagged": flagged, "summary": home.summary("dust_shelves") if home is not None else ""})


PASS_UNDER = 1.12  # m: a rag hanging from the raised hand passes above this


@skill(start="both hands are empty; fresh rags in their box, room in the tub", success="every open top that may get damp was wiped with a fresh, slightly damp rag, and what was moved stands where it stood",
       recovery="call it again for the tops that were missed", status="candidate", tags=("dust", "cloth", "wipe"))
def dust_damp(ctx, tops: list, spare: str | None = None, hamper: str = "laundry_hamper"):
    """Dust open tops with a slightly damp rag from the sink, a fresh one for each. Small things wait on `spare` meanwhile (default: another
    top, not the one with the rag box, where the arm works). Only for tops the household's list says may get damp (damp_ok): not bare or waxed
    wood, paper, electronics. Shelves with a board above, and tops with a tall thing that stays (a table lamp), are for the dry duster: the arm
    can't pass over that with a rag hanging down."""
    from .rags import _stands_on, wipe_counters
    from .set_aside import can_move

    why = {}
    for t in tops:
        e = ctx.tools.get(t)
        tall = [k for k in _stands_on(ctx, t) if not can_move(ctx, k)[0] and ctx.world.surface_points(k)[:, 2].max() > PASS_UNDER]
        if not e.get("damp_ok"):
            why[t] = "must not get damp"
        elif e["top"].get("ceiling"):
            why[t] = "a board above it"
        elif tall:
            why[t] = f"{tall[0]} is too tall to pass over"
    yes, no = [t for t in tops if t not in why], why
    if spare is None:
        spare = next((t for t, e in ctx.tools.items.items() if "top" in e and t not in tops and "rag_box" not in _stands_on(ctx, t)), None)
    if not yes:
        return SkillResult(False, [Check("start_may_get_damp", False, no, source="robot")], "start:not_for_damp", {"dry_duster": no})
    res = wipe_counters(ctx, yes, ("water",), hamper, wetness="slightly damp", spare=spare, chore="dust_shelves")
    res.outputs["dry_duster"] = no
    return res
