"""Where to stand, and in what order, to work over a floor with a long-handled tool without
ever rolling a wheel over floor that has been done. Used for wet mopping.

The robot stands still, works a fan of strokes in front of it, then drives to the next spot.
The plan is a list of spots. After each one, the way to every later spot and to the exit has
to stay dry, so the plan works back from the far end of the room towards the door.

Nothing here knows about MuJoCo or about a particular robot: it takes the room's boxes, the
tool's shape (Mop) and where the wheels are (WHEELS), and moves the base only as a
differential drive can (straight along its heading, or turning on the spot).

    plan = FloorPlanner(room, mop).plan(start, exit_pose)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, dijkstra

sys.path.append(str(Path(__file__).resolve().parents[1] / "robot" / "aharobot"))
import variants  # noqa: E402

# Ground contacts in the base frame: two driven front wheels, two rear casters. The casters
# trail, so their contact wanders by CASTER_TRAIL around the pivot.
WHEELS = variants.CONTACTS
WHEEL_R = (0.03, 0.03, 0.07, 0.07)
GRID = 0.10  # m between base positions
DIRS = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1),
        (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)]
HEADINGS = np.array([math.atan2(b, a) for a, b in DIRS])


@dataclass
class Mop:
    """Tool and arm geometry the plan needs. Distances are measured from the shoulder axis
    of the arm that holds it, along a stroke's direction."""

    shoulder: tuple = variants.SHOULDER  # in the base frame
    pad: tuple = (0.14, 0.064)  # half sizes: across the stroke, along it
    length: float = 0.90  # floor joint to the hand, along the handle
    joint_h: float = 0.045  # that joint's height
    top: float = 1.17  # floor joint to the top end of the handle
    tilt: float = math.radians(36)  # handle's lean from upright while pushing. A pushed mop jams when
    # tan(lean) is less than the pad's friction (0.45 here, so 24 degrees); see set_down
    hand_near: float = 0.40  # hand's distance from the shoulder: nearest and farthest
    hand_far: float = 0.70
    fan: tuple = tuple(np.radians([-50, -40, -30, -20, -10, 0, 10, 20]))
    set_down: float = 0.93  # where the head is put on the floor, straight below the hand...
    step_in: float = 0.23  # ...while the base stands this much further forward; it then backs up, which tips the handle
    set_down_angles: float = math.radians(13)  # the hand can only reach that far out within this much of straight ahead
    near: float = 0.66  # the last sweeps pull the head in to about here (pulling cannot jam)
    spray: tuple = (1.50, 0.24)  # how far from the shoulder a spray lands, and half its width there
    short: float = 0.025  # the head may end up this much short of where a stroke aims, after the robot has looked and leant further
    past: float = 0.05  # ...or this much past it: kept in mind for wet floor and carpet
    carry: tuple = (0.07, 0.42, -0.30, 0.28)  # what is in front of the base while driving (x0, x1, y0, y1)
    lead: float = 0.50  # how far the hand may go past a stroke's angle to bring the head round to it (rad)...
    swing: tuple = (math.radians(-74), math.radians(41))  # ...but never beyond these angles
    lift: float = 0.60  # the hand's distance when it lifts the head off, handle upright
    arms: tuple | None = None  # ((x0, x1), (y0, y1)): how far both arms reach out round the base, where they pass over furniture but not through walls
    elbow: tuple = (0.0, 0.70)  # an elbow that swings out level: how far from the shoulder, and its lowest height
    wrist: float = 0.10  # the gripper's housing reaches this far to the side of the handle's plane
    clear: float = 0.04  # m kept between the tool or hand and furniture
    head_h: float = 0.10  # the head with its bottle is about this tall and stays this low

    def head_range(self):
        return self.near, self.hand_far + self.length * math.sin(self.tilt)

    def spray_angles(self, strokes) -> list:
        """Where to spray from a spot: up to three sprays wet most of the fan ahead. Not where a
        stroke stops short of furniture, and not further round than the other hand can follow."""
        at = sorted((q.angle for q in strokes if q.angle > -0.6 and q.far >= self.head_range()[1] - 0.05), reverse=True)
        return [at[i] for i in sorted({0, len(at) // 2, len(at) - 1})] if at else []

    def lean_at(self, head: float) -> float:
        """The handle's lean with the head this far out: the hand stays near while the
        handle leans over, then goes out with the lean kept."""
        return min(self.tilt, math.asin(np.clip((head - self.hand_near) / self.length, 0, 1)))


@dataclass
class Stroke:
    angle: float  # in the base frame, about the shoulder
    near: float  # head's distance from the shoulder at either end
    far: float
    down: bool = True  # there is room to set the head down here, with the handle upright


@dataclass
class Spot:
    base: tuple
    strokes: list
    route: list = field(default_factory=list)  # (x, y, yaw) waypoints from the spot before
    new_cells: int = 0


@dataclass
class FloorPlan:
    spots: list
    exit_route: list
    cells: np.ndarray
    want: np.ndarray  # cells that are open floor
    can: np.ndarray  # cells some spot could reach, wet floor aside
    done: np.ndarray  # cells this plan covers
    size: float

    def summary(self) -> dict:
        a = self.size ** 2
        w = max(int(self.want.sum()), 1)
        return {"open_floor_m2": round(float(self.want.sum() * a), 2), "reachable_share": round(float((self.can & self.want).sum() / w), 3),
                "planned_share": round(float((self.done & self.want).sum() / w), 3), "spots": len(self.spots),
                "strokes": sum(len(s.strokes) for s in self.spots),
                "drive_m": round(sum(_length(s.route) for s in self.spots) + _length(self.exit_route), 1)}


def _length(route) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(route, route[1:])))


def wheel_points(base) -> np.ndarray:
    x, y, yaw = base
    c, s = math.cos(yaw), math.sin(yaw)
    w = np.array(WHEELS)
    return np.c_[x + c * w[:, 0] - s * w[:, 1], y + s * w[:, 0] + c * w[:, 1]]


class FloorPlanner:
    def __init__(self, room, mop: Mop | None = None, size: float = 0.05, hall: float = 1.6, margin: float = 0.05,
                 zone=None, wet_margin: float = 0.02, strokes: bool = True, soft=None):
        """zone: optional fn(points (n, 2)) -> mask of the floor to do (default: the whole
        room). hall: how far out through the doorway (metres past the wall) the base may go.
        strokes=False: only for route(), which is much quicker to set up. soft: optional fn(points (n, 2)) -> mask of
        the floor that must stay dry (carpet, rugs, and whatever may be): no stroke or spray comes near, and the base goes round it if it can."""
        self.room, self.mop, self.size = room, mop or Mop(), size
        self.margin, self.wet_margin = margin, wet_margin
        # walls reach higher than they are drawn (rooms.room.ROOM_H): the hand works above a metre, where it used to seem to have room
        self.boxes = [replace(b, center=np.r_[b.center[:2], 1.2], half=np.r_[b.half[:2], 1.2]) if b.owner.startswith("wall_") else b for b in room.boxes()]
        c = self.mop.carry
        self._carry = ((c[0], c[1]), (c[2], c[3]))
        x0, x1 = -room.length / 2 - hall, room.length / 2
        y0, y1 = -room.width / 2, room.width / 2
        # floor cells also cover the hall, so that wheels there have something to be on
        self.nx, self.ny = int(round((x1 - x0) / size)), int(round((y1 - y0) / size))
        self.x0, self.y0 = x0, y0
        gx, gy = np.meshgrid(x0 + (np.arange(self.nx) + 0.5) * size, y0 + (np.arange(self.ny) + 0.5) * size, indexing="ij")
        self.cells = np.c_[gx.ravel(), gy.ravel()]
        self.want = room.free_cells(self.cells, 0.0, legs=True)
        if zone is not None:
            self.want &= zone(self.cells)
        self.soft = np.zeros(len(self.cells), bool) if soft is None else np.asarray(soft(self.cells), bool) & (self.want | (self.cells[:, 0] < -room.length / 2 - 0.05))
        self.want &= ~self.soft  # (what furniture stands on is neither)
        self._lattice(x0, x1, y0, y1)
        if strokes:
            self._stations()

    # ---------------------------------------------------------------- base motion
    def _base_blocked(self, p, margin) -> bool:
        """The chassis, or the mop and arms carried in front of it, too close to something."""
        if self.mop.arms and self.room.keep_out(*p, margin=0.02, outline=self.mop.arms, only_walls=True):
            return True
        return self._elbow_blocked(p) or self.room.keep_out(*p, margin=margin) or self.room.keep_out(*p, margin=margin - 0.02, outline=self._carry)

    def _elbow_blocked(self, p) -> bool:
        reach, low = self.mop.elbow
        if not reach:
            return False
        c, s = math.cos(p[2]), math.sin(p[2])
        sx, sy = self.mop.shoulder
        q = np.array([p[0] + c * sx - s * sy, p[1] + s * sx + c * sy])
        for b in self.boxes:
            if b.center[2] + b.half[2] > low:
                d, cb, sb = q - np.asarray(b.center[:2]), math.cos(b.yaw), math.sin(b.yaw)
                e = np.abs([cb * d[0] + sb * d[1], -sb * d[0] + cb * d[1]]) - np.asarray(b.half[:2])
                if np.hypot(*np.maximum(e, 0)) < reach:
                    return True
        return False

    def _touched(self, bases) -> list[np.ndarray]:
        """Indices of the floor cells under the wheels, for poses sampled along one move."""
        out = []
        for b in bases:
            for p, r in zip(wheel_points(b), WHEEL_R):
                r = r + self.wet_margin
                i0, i1 = int((p[0] - r - self.x0) / self.size), int((p[0] + r - self.x0) / self.size)
                j0, j1 = int((p[1] - r - self.y0) / self.size), int((p[1] + r - self.y0) / self.size)
                for i in range(max(i0, 0), min(i1, self.nx - 1) + 1):
                    for j in range(max(j0, 0), min(j1, self.ny - 1) + 1):
                        out.append(i * self.ny + j)
        return out

    def _lattice(self, x0, x1, y0, y1):
        xs, ys = np.arange(x0 + 0.1, x1, GRID), np.arange(y0 + 0.1, y1, GRID)
        self.xs, self.ys = xs, ys
        n = len(xs) * len(ys) * 16
        ok = np.zeros(n, bool)
        self.poses = np.array([(x, y, h) for x in xs for y in ys for h in HEADINGS])
        for i, p in enumerate(self.poses):
            ok[i] = not self._base_blocked(p, self.margin)
        self.ok = ok

        def idx(i, j, k):
            return (i * len(ys) + j) * 16 + k % 16

        a, b, cost, rows, cols = [], [], [], [], []
        for i in range(len(xs)):
            for j in range(len(ys)):
                for k in range(16):
                    s = idx(i, j, k)
                    if not ok[s]:
                        continue
                    di, dj = DIRS[k]
                    for t, c in ((idx(i, j, k + 1), 0.15), (idx(i + di, j + dj, k) if 0 <= i + di < len(xs) and 0 <= j + dj < len(ys)
                                                             else None, GRID * math.hypot(di, dj))):
                        if t is None or not ok[t]:
                            continue
                        p, q = self.poses[s], self.poses[t]
                        turn = (q[2] - p[2] + math.pi) % (2 * math.pi) - math.pi
                        steps = [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]), p[2] + f * turn) for f in (0, 1 / 3, 2 / 3, 1)]
                        if t != idx(i + di, j + dj, k) and self._base_blocked(steps[1], self.margin - 0.01):
                            continue  # a turn; straight moves are 10 to 22 cm, with both ends clear
                        e = len(a)
                        a.append(s), b.append(t), cost.append(c)
                        cells = set(self._touched(steps))
                        rows += [e] * len(cells)
                        cols += cells
        self.ea, self.eb, self.ec = np.array(a), np.array(b), np.array(cost)
        self.E = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(a), len(self.cells)))
        if self.soft.any():  # the wet pad hangs over what the base drives over, and a loose rug can bunch up
            self.ec = self.ec * (1 + 2 * ((self.E @ self.soft.astype(np.float32)) > 0))

    def _graph(self, wet):
        dry = (self.E @ wet.astype(np.float32)) == 0 if wet.any() else np.ones(len(self.ea), bool)
        n = len(self.poses)
        return sp.csr_matrix((self.ec[dry], (self.ea[dry], self.eb[dry])), shape=(n, n))

    def node(self, pose) -> int:
        """The nearest usable lattice pose."""
        d = np.hypot(self.poses[:, 0] - pose[0], self.poses[:, 1] - pose[1])
        d = d + 0.3 * np.abs((self.poses[:, 2] - pose[2] + np.pi) % (2 * np.pi) - np.pi) + 1e3 * ~self.ok
        return int(d.argmin())

    def reachable(self, start) -> np.ndarray:
        """Mask of the lattice poses there is a way to, with the floor dry."""
        out = np.zeros(len(self.poses), bool)
        out[breadth_first_order(self._graph(np.zeros(len(self.cells), bool)), self.node(start), directed=False, return_predecessors=False)] = True
        return out

    def route(self, start, goal, wet=None):
        """Waypoints from start to goal with moves a differential drive can make, or None.
        wet: cells to keep the wheels off."""
        wet = np.zeros(len(self.cells), bool) if wet is None else wet
        return self._route(self._graph(wet), self.node(start), self.node(goal), wet)

    def crosses(self, route, wet) -> bool:
        """Whether a wheel comes within the margin of a wet cell on this route."""
        poses = []
        for a, b in zip(route, route[1:]):
            turn = (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi
            n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.03), int(abs(turn) / 0.06))
            poses += [(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * turn) for f in np.linspace(0, 1, n)]
        return bool(poses) and bool(np.asarray(wet)[self._touched(poses)].any())

    # ---------------------------------------------------------------- strokes
    def _tool_clear(self, base, angle, rs, above=0.0) -> np.ndarray:
        """For head distances rs along one stroke: whether the head, the leaning handle and
        the hand stay out of the furniture. above: only look at what is higher than this."""
        m = self.mop
        x, y, yaw = base
        c, s = math.cos(yaw), math.sin(yaw)
        sx, sy = x + c * m.shoulder[0] - s * m.shoulder[1], y + s * m.shoulder[0] + c * m.shoulder[1]
        th = yaw + angle
        u, v = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        P, r = self._tool_points(rs)
        keep = P[0, :, 2] > above
        P, r = P[:, keep], r[keep]
        along = P[:, :, 0]
        w = np.stack([sx + along * u[0] + P[:, :, 1] * v[0], sy + along * u[1] + P[:, :, 1] * v[1], P[:, :, 2]], -1).reshape(-1, 3)
        # only boxes near the stroke matter
        mid = (rs[0] + rs[-1]) / 2 - 0.3
        near = np.hypot(self._bc[:, 0] - sx - mid * u[0], self._bc[:, 1] - sy - mid * u[1]) < self._brad + 1.1
        if not near.any():
            return np.ones(len(rs), bool)
        d = np.abs(np.einsum("bij,bpj->bpi", self._bR[near], w[None] - self._bc[near][:, None])) - self._bh[near][:, None]
        gap2 = (np.maximum(d, 0) ** 2).sum(-1).min(0).reshape(len(rs), -1)
        return np.all(gap2 > r ** 2, axis=1)

    def _gap(self, base, pts, rad) -> bool:
        """Whether points (along, across, height) about the shoulder, with radii, are clear of
        the furniture. along and across are in the base's own directions."""
        m = self.mop
        c, s = math.cos(base[2]), math.sin(base[2])
        x, y = m.shoulder[0] + pts[:, 0], m.shoulder[1] + pts[:, 1]
        w = np.c_[base[0] + c * x - s * y, base[1] + s * x + c * y, pts[:, 2]]
        near = np.hypot(self._bc[:, 0] - base[0], self._bc[:, 1] - base[1]) < self._brad + 1.6
        if not near.any():
            return True
        d = np.abs(np.einsum("bij,bpj->bpi", self._bR[near], w[None] - self._bc[near][:, None])) - self._bh[near][:, None]
        return bool(np.all((np.maximum(d, 0) ** 2).sum(-1).min(0) > rad ** 2))

    def _upright_clear(self, base, at) -> bool:
        """Whether the tool, held upright at each (angle, distance) in `at`, and the hand and
        forearm behind it are clear: a table top that a leaning handle passes over can be in
        the way of an upright one."""
        m, pts, rad = self.mop, [], []
        for a, rho in at:
            u, v = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
            for e in (-0.115, 0.0, 0.115):
                pts.append((rho * u[0] + e * v[0], rho * u[1] + e * v[1], m.head_h)), rad.append(0.045)
            for t in np.arange(0.12, m.top + 0.01, 0.06):
                pts.append((rho * u[0], rho * u[1], t + m.joint_h)), rad.append(m.clear + (0.045 if t < 0.32 else 0.02))
            for k in (0.0, 0.08, 0.16, 0.24):
                pts.append(((rho - k) * u[0], (rho - k) * u[1], m.length + m.joint_h)), rad.append(m.wrist + m.clear)
        return self._gap(base, np.array(pts), np.array(rad))

    def _tool_points(self, rs):
        """Points with a radius that stand for the head, the leaning handle, and the hand and
        forearm, for each head distance in rs: (distance from the shoulder, across, height)."""
        key = tuple(np.round(rs, 4))
        if getattr(self, "_tool_key", None) == key:
            return self._tool
        m, all_pts = self.mop, []
        for rr in rs:
            t0 = m.lean_at(rr)
            pts, rad = [], []
            for a in (-0.115, -0.07, 0.0, 0.07, 0.115):
                for h in (0.02, m.head_h):
                    pts.append((rr, a, h)), rad.append(0.055 if h < 0.05 else 0.045)
            for t in np.arange(0.12, m.top + 0.01, 0.06):
                pts.append((rr - t * math.sin(t0), 0.0, t * math.cos(t0) + m.joint_h))
                rad.append(m.clear + (0.045 if t < 0.32 else 0.02))  # the bottle, then the bare handle
            hand = (rr - m.length * math.sin(t0), m.length * math.cos(t0) + m.joint_h)
            for k in (0.0, 0.08, 0.16, 0.24):  # the hand comes from behind and a little below
                pts.append((hand[0] - k * math.cos(t0), 0.0, hand[1] - k * math.sin(t0))), rad.append(m.wrist + m.clear)
            all_pts.append(pts)
        self._tool_key, self._tool = key, (np.array(all_pts), np.array(rad))
        return self._tool

    def _stations(self):
        bs = self.boxes
        self._bc = np.array([b.center for b in bs])
        self._bh = np.array([b.half for b in bs])
        self._bR = np.array([[[math.cos(b.yaw), math.sin(b.yaw), 0], [-math.sin(b.yaw), math.cos(b.yaw), 0], [0, 0, 1]] for b in bs])
        self._brad = np.hypot(self._bh[:, 0], self._bh[:, 1])
        m = self.mop
        lo, hi = m.head_range()
        rs = np.linspace(lo, hi, 11)
        self.st_node, self.st_strokes = [], []
        rows, cols = [], []
        n_st = 0
        exc_r, exc_c = [], []
        for i in np.flatnonzero(self.ok):
            base = self.poses[i]
            fwd = lambda f: (base[0] + f * math.cos(base[2]), base[1] + f * math.sin(base[2]), base[2])  # noqa: E731
            if self._base_blocked(fwd(m.step_in), self.margin):
                continue
            runs = [[]]  # strokes next to each other: the head slides from one to the next
            for ang in m.fan:
                ok = self._tool_clear(base, ang, rs)
                n = len(rs) if ok.all() else int(np.argmin(ok))  # clear from the nearest point out to here
                while n and self._wets_soft(base, ang, rs[n - 1]):
                    n -= 1
                if n and rs[n - 1] >= m.set_down + 0.05:
                    down = abs(ang) <= m.set_down_angles and self._upright_clear(base, [(ang, f) for f in np.arange(m.set_down, m.hand_near + m.step_in, -0.1)])
                    runs[-1].append(Stroke(float(ang), float(rs[0]), float(rs[n - 1]), down))
                elif runs[-1]:
                    runs.append([])
            runs = [r for r in runs if len(r) >= 2 and any(q.down for q in r)]
            if not runs:
                continue
            strokes = max(runs, key=len)
            # the hand leads the head round, past the outer strokes: it needs room there too
            # (all the way: a table's corner can be in between), and at the end the handle is
            # upright on the way back to straight ahead
            def room(a, side):
                end = np.clip(a + side * m.lead, *m.swing)
                swing = np.linspace(a, end, max(2, int(abs(end - a) / 0.09) + 1))
                return all(self._tool_clear(base, t, np.array([m.set_down]), above=0.5)[0] for t in swing)

            def lifts(a):
                return self._upright_clear(base, [(t, m.lift) for t in np.linspace(a, 0, max(2, int(abs(a) / 0.09) + 1))])

            while strokes and not (room(strokes[0].angle, -1) and lifts(strokes[0].angle)):
                strokes = strokes[1:]
            while strokes and not room(strokes[-1].angle, 1):
                strokes = strokes[:-1]
            if len(strokes) < 2 or not any(q.down for q in strokes):
                continue
            c = set(self._touched([fwd(f) for f in np.linspace(0, m.step_in, 5)]))
            exc_r += [n_st] * len(c)
            exc_c += c
            for q in strokes:
                c = self.stroke_cells(base, q)
                rows += [n_st] * len(c)
                cols += list(c)
            self.st_node.append(int(i)), self.st_strokes.append(strokes)
            n_st += 1
        S = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_st, len(self.cells)))
        S.data[:] = 1.0
        S.data = np.minimum(S.data, 1.0)
        self.X = sp.csr_matrix((np.ones(len(exc_r), np.float32), (exc_r, exc_c)), shape=(n_st, len(self.cells)))  # under the wheels while stepping in
        self.S = S @ sp.diags(self.want.astype(np.float32))
        self.st_node = np.array(self.st_node)

    def _wets_soft(self, base, ang, far) -> bool:
        return self.soft.any() and bool(self.soft[self.stroke_cells(base, Stroke(ang, 0.50, far + self.mop.past), shrink=-0.08)].any())

    def sprays(self, base, strokes) -> list:
        """Mop.spray_angles, without those that could land on carpet."""
        return [a for a in self.mop.spray_angles(strokes) if self.may_spray(base, a)]

    def may_spray(self, base, angle) -> bool:
        """Whether a spray at this angle from this spot stays clear of carpet: 2 cm, and the 5 to 6 cm that `soft` has round it already."""
        r, half = self.mop.spray
        return not (self.soft.any() and self.soft[self.stroke_cells(base, Stroke(angle, 0.9, r + 0.02), shrink=0.0, half=half + 0.02)].any())

    def wet_cells(self, base, strokes) -> np.ndarray:
        """Mask of the floor that may be wet after working a spot: the strokes with some room for
        error, what the last sweeps drag in, and the spray, which lands beyond the strokes."""
        m, wet = self.mop, np.zeros(len(self.cells), bool)
        for q in strokes:
            wet[self.stroke_cells(base, Stroke(q.angle, 0.50, q.far + m.past), shrink=-0.08)] = True
        for a in self.sprays(base, strokes):
            wet[self.stroke_cells(base, Stroke(a, 0.9, m.spray[0]), shrink=0.0, half=m.spray[1])] = True
        return wet

    def stroke_cells(self, base, q: Stroke, shrink: float = 0.01, half: float | None = None) -> np.ndarray:
        """Cells whose centres the pad passes over."""
        m = self.mop
        x, y, yaw = base
        c, s = math.cos(yaw), math.sin(yaw)
        sx, sy = x + c * m.shoulder[0] - s * m.shoulder[1], y + s * m.shoulder[0] + c * m.shoulder[1]
        th = yaw + q.angle
        mid = (q.near + q.far) / 2
        cx, cy = sx + mid * math.cos(th), sy + mid * math.sin(th)
        R = max(0.5, (q.far - q.near) / 2 + 0.3)
        i0, i1 = max(int((cx - R - self.x0) / self.size), 0), min(int((cx + R - self.x0) / self.size) + 1, self.nx)
        j0, j1 = max(int((cy - R - self.y0) / self.size), 0), min(int((cy + R - self.y0) / self.size) + 1, self.ny)
        if i0 >= i1 or j0 >= j1:
            return np.zeros(0, int)
        idx = (np.arange(i0, i1)[:, None] * self.ny + np.arange(j0, j1)).ravel()
        d = self.cells[idx] - (sx, sy)
        along, across = d @ (math.cos(th), math.sin(th)), d @ (-math.sin(th), math.cos(th))
        return idx[(np.abs(across) < (half or m.pad[0]) - shrink) & (along > q.near - m.pad[1] + shrink) & (along < q.far - m.short + m.pad[1] - shrink)]

    # ---------------------------------------------------------------- the plan
    def _trim(self, strokes, useful):
        """Leave out strokes at either end that do nothing new, but keep one that the head can
        be set down at."""
        a, b = 0, len(strokes)
        ok = lambda a, b: any(q.down for q in strokes[a:b])  # noqa: E731
        while b - a > 1 and not useful[a] and ok(a + 1, b):
            a += 1
        while b - a > 1 and not useful[b - 1] and ok(a, b - 1):
            b -= 1
        return strokes[a:b]

    def _route(self, graph, a, b, wet):
        if a == b:
            return [tuple(self.poses[a])]
        _, pred = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
        if pred[b] < 0:
            return None
        path = [b]
        while path[-1] != a:
            path.append(int(pred[path[-1]]))
        pts = [tuple(self.poses[i]) for i in path[::-1]]
        out = [pts[0]]  # merge moves of one kind
        for p, q in zip(pts[1:], pts[2:] + [None]):
            if q is None:
                out.append(p)
                break
            same_yaw = abs(p[2] - out[-1][2]) < 1e-6 and abs(q[2] - p[2]) < 1e-6
            on_spot = math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) < 1e-6 and math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-6
            back = same_yaw and np.dot(np.subtract(p[:2], out[-1][:2]), np.subtract(q[:2], p[:2])) < 0
            turn = lambda s, t: (t - s + math.pi) % (2 * math.pi) - math.pi  # noqa: E731
            if (same_yaw and not back) or (on_spot and turn(out[-1][2], p[2]) * turn(p[2], q[2]) > 0 and abs(turn(out[-1][2], p[2])) < 2.0):
                continue
            out.append(p)
        return out

    def plan(self, start, exit_pose, min_new: int = 12, top: int = 80, look: float = 3.0, travel: float = 12.0,
             max_spots: int = 80, stop_share: float = 0.995, skip=None) -> FloorPlan:
        """Greedy: of the spots that cover the most new floor, take the one that leaves the
        most of the rest still doable. look weighs floor that a spot would cut off, travel
        is how many cells a metre of driving is worth. skip: cells done in an earlier round."""
        S = self.S
        already = np.zeros(len(self.cells), bool) if skip is None else np.asarray(skip, bool)
        wet = np.zeros(len(self.cells), bool)  # wheels keep off
        mopped = wet.copy()  # sprayed floor is wet too, but still has to be mopped
        cur, ex = self.node(start), self.node(exit_pose)
        can = np.asarray(S.sum(0)).ravel() > 0
        # how far each cell is from the exit: far floor goes first
        dist = dijkstra(self._graph(wet), directed=False, indices=ex)
        open_st = np.isfinite(dist[self.st_node])
        can = np.asarray(S[open_st].sum(0)).ravel() > 0
        far = np.where(open_st, dist[self.st_node], 0)
        cell_far = np.zeros(len(self.cells))
        Sc = S.tocoo()
        near = np.full(len(self.cells), np.inf)
        np.minimum.at(near, Sc.col, np.where(open_st, far, np.inf)[Sc.row])
        cell_far = np.where(np.isfinite(near), near, 0)
        weight = 1.0 + 0.5 * cell_far / max(cell_far.max(), 1e-6)
        spots = []
        doable = can & ~already
        while len(spots) < max_spots:
            G = self._graph(wet)
            D = dijkstra(G, directed=False, indices=cur)
            reach = np.isfinite(D[self.st_node]) & ((self.X @ wet.astype(np.float32)) == 0)
            left = doable & ~mopped & ~already
            if left.sum() < (1 - stop_share) * can.sum():
                break
            gain = np.asarray(S @ (left * weight)).ravel()
            new = np.asarray(S @ left.astype(np.float32)).ravel()
            score = np.where(reach & (new >= min_new), gain - travel * D[self.st_node].clip(0, 1e3), -np.inf)
            best = None
            order = np.argsort(-score)[: int(np.isfinite(score).sum())]
            # the best few, and a spread of the rest: the best by new floor often shut themselves in
            pick = np.r_[order[:top // 2], order[top // 2::max(1, (len(order) - top // 2) // top)]]
            tried = 0
            for i in pick:
                if tried >= top and best is not None:
                    break
                strokes = self._trim(self.st_strokes[i], [left[self.stroke_cells(self.poses[self.st_node[i]], q)].sum() >= 3 for q in self.st_strokes[i]])
                base = self.poses[self.st_node[i]]
                w2, m2 = wet | self.wet_cells(base, strokes), mopped.copy()
                for q in strokes:
                    m2[self.stroke_cells(base, q)] = True
                G2 = self._graph(w2)
                seen = np.zeros(len(self.poses), bool)
                seen[breadth_first_order(G2, self.st_node[i], directed=False, return_predecessors=False)] = True
                if not seen[ex]:
                    continue
                tried += 1
                still = np.asarray(S[seen[self.st_node]].sum(0)).ravel() > 0
                lost = float((left & ~m2 & ~still).sum())
                val = score[i] - look * lost
                if best is None or val > best[0]:
                    best = (val, i, strokes, w2, m2, still, new[i])
            if best is None:
                break
            _, i, strokes, w2, m2, still, nw = best
            route = self._route(G, cur, self.st_node[i], wet)
            spots.append(Spot(tuple(float(v) for v in self.poses[self.st_node[i]]), strokes, route, int(nw)))
            wet, mopped = w2, m2
            doable = still | mopped
            cur = self.st_node[i]
        done = np.zeros(len(self.cells), bool)
        for s in spots:
            for q in s.strokes:
                done[self.stroke_cells(s.base, q)] = True
        out = self._route(self._graph(wet), cur, ex, wet)
        return FloorPlan(spots, out, self.cells, self.want, can, done, self.size)


def plan_rounds(planner: FloorPlanner, start, exit_pose, rounds: int = 2, tries=((3.0, 12.0), (3.0, 4.0), (1.5, 12.0), (6.0, 8.0)),
                done=None, **kw) -> list[FloorPlan]:
    """One plan per round. The floor dries between rounds, so a later round can reach what
    an earlier one had to leave. Each round keeps the best of a few greedy settings."""
    out, done = [], np.zeros(len(planner.cells), bool) if done is None else done
    for _ in range(rounds):
        best = max((planner.plan(start, exit_pose, look=lk, travel=tr, skip=done, **kw) for lk, tr in tries),
                   key=lambda p: (p.done & planner.want & ~done).sum() - 4 * len(p.spots))
        if not best.spots:
            break
        done = done | best.done
        out.append(best)
    return out


def show(plan: FloorPlan, planner: FloorPlanner, path):
    """A picture of the plan from above."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    img = np.full((planner.nx, planner.ny, 3), 1.0)
    st = np.where(~plan.want, 0, np.where(plan.done, 3, np.where(plan.can, 2, 1))).reshape(planner.nx, planner.ny)
    for k, c in {0: (1, 1, 1), 1: (0.95, 0.75, 0.7), 2: (0.98, 0.9, 0.6), 3: (0.65, 0.82, 0.95)}.items():
        img[st == k] = c
    ax.imshow(img.transpose(1, 0, 2), origin="lower", extent=(planner.x0, planner.x0 + planner.nx * plan.size, planner.y0, planner.y0 + planner.ny * plan.size))
    for b in planner.boxes:
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        q = np.array([(a * b.half[0], d * b.half[1]) for a, d in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
        ax.plot(b.center[0] + c * q[:, 0] - s * q[:, 1], b.center[1] + s * q[:, 0] + c * q[:, 1], color="0.35", lw=0.8)
    for i, s in enumerate(plan.spots):
        r = np.array(s.route)
        ax.plot(r[:, 0], r[:, 1], "-", color="0.5", lw=0.8)
        ax.arrow(s.base[0], s.base[1], 0.15 * math.cos(s.base[2]), 0.15 * math.sin(s.base[2]), head_width=0.05, color="tab:red")
        ax.text(s.base[0], s.base[1], str(i + 1), fontsize=8)
    ax.set_title(f"{plan.summary()}", fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)
