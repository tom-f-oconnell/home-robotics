"""Routes through a furnished room that AhaRobot's real base can drive: straight along its
heading (either way) and turns on the spot, never sideways.

    robot.navigator = Navigator()        # from then on drive_to and plan_down use it

Every pose used is checked with the robot's full collision shapes, arms as they are and
whatever it carries included, against everything in the scene (AhaRobotSim.near_things), so
loose things on the floor are gone round too. The search covers a lattice of base poses once
(everywhere the base can get to from where it is); after that a route to any goal is a look-up,
until something moves.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .robot import CLEARANCE

CELL = 0.10  # m
TIGHT = 3.0  # a stretch with next to no room costs this many times more than a roomy one
TOUCH = 0.008  # m the final route keeps from everything, all along it
# 16 headings whose straight moves end exactly on the lattice
MOVES = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1), (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)]
HEAD = [math.atan2(b, a) for a, b in MOVES]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Navigator:
    def __init__(self, turn_cost: float = 0.3, reverse_cost: float = 1.2, bounds=None, origin=(0.0, 0.0), door=None):
        """bounds (x0, x1, y0, y1): the part of the world worth searching (a room and just outside its door).
        origin: a place the lattice goes through, best the middle of a narrow doorway.
        door (x, y, yaw): the middle of the way in, and the way into the room. Seen from outside, a room whose door is too narrow for the
        arms as they are counts as reached all the same if the robot fits with them folded (AhaRobotSim.folded): drive_to folds them."""
        self.origin = tuple(map(float, origin))
        self.turn_cost, self.reverse_cost, self.bounds = turn_cost, reverse_cost, bounds or (-6, 6, -6, 6)
        self.last, self._now = {}, None
        self.door, self.inner = door, None  # inner: the survey with the arms folded, where that is the one to go by
        self.touch = TOUCH
        self.room = None  # m: prefer ways and places that keep this far from everything, for a robot that isn't sure where it stands

    # -------------------------------------------------------------- the search
    def _cost(self, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        back = math.cos(a[2]) * dx + math.sin(a[2]) * dy < 0
        far = math.hypot(dx, dy) * (self.reverse_cost if back else 1.0) + self.turn_cost * abs(_wrap(b[2] - a[2]))
        return far if self.room is None else far + TIGHT * (far + 0.03) * self._narrow.get(self._key(a) + self._key(b), 0.0)

    @staticmethod
    def _key(p):
        return round(p[0], 2), round(p[1], 2), round(_wrap(p[2]), 2)

    def tight(self, p) -> float:
        """How little room there is round the robot at a pose the search has looked at: 0 with `room` to spare, 1 at CLEARANCE or less."""
        return 0.0 if self.room is None else min(1.0, max(0.0, (self.room - self._near.get(self._key(p), self.room)) / (self.room - CLEARANCE)))

    def _ok(self, p):
        k = self._key(p)
        if k not in self._seen:
            r = self._r
            good = not (r.keep_out is not None and r.keep_out(*p)) or (self._tight and math.hypot(p[0] - self._s[0], p[1] - self._s[1]) < 0.3)
            good = good and (getattr(r, "no_go", None) is None or r.no_go(*p) is None)  # a zone is never left "a little"
            if good:
                near = r.near_things(p, self._carried, self.room or CLEARANCE)
                self._near[k] = min(near.values(), default=self.room or CLEARANCE)
                for q, dist in near.items():
                    if dist < min(CLEARANCE, self._start_near.get(q, 1.0) - 0.005):
                        good = False
                        names = [r.m.geom(i).name or r.m.body(r.m.geom_bodyid[i]).name for i in q]
                        self.last["blocked"] = names
                        what = tuple(r.m.body(r.m.geom_bodyid[i]).name for i in q)
                        self.last.setdefault("by", {})[what] = self.last.get("by", {}).get(what, 0) + 1
                        break
            self._seen[k] = good
        return self._seen[k]

    def _leg(self, a, b, step=0.06):
        """Whether one leg (a turn, or a straight drive) is clear, its end included."""
        dyaw = _wrap(b[2] - a[2])
        n = int(max(math.hypot(b[0] - a[0], b[1] - a[1]) / step, abs(dyaw) / 0.13, 1))
        order = [1.0, *np.linspace(0, 1, n + 1)[1:-1]]  # the end first: it's the likeliest to fail
        way = [(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * dyaw) for t in order]
        if not all(map(self._ok, way)):
            return False
        if self.room is not None:
            self._narrow[self._key(a) + self._key(b)] = max(map(self.tight, way))
        return True

    def _legs(self, p, q):
        """Turn, drive straight, turn; the two ways of facing the drive, the shorter turns first."""
        d = math.hypot(q[0] - p[0], q[1] - p[1])
        if d < 0.005:
            return [[q]]
        h = math.atan2(q[1] - p[1], q[0] - p[0])
        ways = [[(p[0], p[1], hh), (q[0], q[1], hh), q] for hh in (h, h + math.pi)]
        return sorted(ways, key=lambda w: self._way_cost(p, w))

    def _way_cost(self, p, way):
        c = 0.0
        for q in way:
            c, p = c + self._cost(p, q), q
        return c

    def _clear(self, p, way):
        for q in way:
            if not self._leg(p, q):
                return False
            p = q
        return True

    def _pose(self, n):
        return self.origin[0] + n[0] * CELL, self.origin[1] + n[1] * CELL, HEAD[n[2]]

    def survey(self, robot, carried=()):
        """Everywhere the base can get to from here (kept until something moves)."""
        now = (round(float(robot.d.time), 4), tuple(carried))
        if now == self._now:
            return
        self._now, self._r, self._carried, self._seen, self.last = now, robot, carried, {}, {}
        self._near, self._narrow = {}, {}
        s = self._s = tuple(map(float, robot.base_pose()))
        self._start_near = robot.near_things(s, carried)
        # A robot that has just corrected where it thinks it stands may find itself a little too near something: let it out again
        self._tight = robot.keep_out is not None and bool(robot.keep_out(*s))
        self._cut = set()  # moves that a closer look ruled out
        self._search()
        self.inner = None
        if self.door is not None:
            x, y, yaw = self.door
            inside = [(x + d * math.cos(yaw), y + d * math.sin(yaw)) for d in (0.7, 0.9)]
            out = (s[0] - x) * math.cos(yaw) + (s[1] - y) * math.sin(yaw) < 0
            if out and not any(math.isfinite(self.lower_bound(*p, yaw)) for p in inside) and "link_" in str(self.last.get("by")):
                with robot.folded(carried) as fold:
                    if fold:
                        fold.navigator.survey(robot, fold.carried)
                        self.inner = fold.navigator

    def _search(self):
        s = self._s
        self.dist, self.parent, heap = {}, {}, []
        # onto the lattice: from here, or first straight back or forward out of a tight place
        outs, c_, s_ = [()], math.cos(s[2]), math.sin(s[2])
        for sign in (-1, 1):
            for d in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8):
                q = (s[0] + sign * d * c_, s[1] + sign * d * s_, s[2])
                if not self._leg(s, q):
                    break
                outs.append((q,))
        for out in outs:
            if len(heap) > 30:
                break
            o = out[-1] if out else s
            i0, j0 = round((o[0] - self.origin[0]) / CELL), round((o[1] - self.origin[1]) / CELL)
            for i in range(i0 - 2, i0 + 3):
                for j in range(j0 - 2, j0 + 3):
                    for h in range(16):
                        p = self._pose((i, j, h))
                        for way in self._legs(o, p):
                            if self._clear(o, way):
                                if (None, (i, j, h)) in self._cut:
                                    continue
                                way = [*out, *way]
                                heapq.heappush(heap, (self._way_cost(s, way), len(heap), (i, j, h), way))
                                break
        count = len(heap)
        x0, x1, y0, y1 = self.bounds
        while heap:
            c, _, n, frm = heapq.heappop(heap)
            if n in self.dist:
                continue
            self.dist[n], self.parent[n] = c, frm
            p = self._pose(n)
            i, j, h = n
            a, b = MOVES[h]
            for m in ((i + a, j + b, h), (i - a, j - b, h), (i, j, (h + 1) % 16), (i, j, (h - 1) % 16)):
                if m in self.dist or (n, m) in self._cut:
                    continue
                q = self._pose(m)
                if x0 <= q[0] <= x1 and y0 <= q[1] <= y1 and self._leg(p, q, step=0.12):
                    count += 1
                    heapq.heappush(heap, (c + self._cost(p, q), count, m, n))
        by = {}
        for (i, j, h), c in self.dist.items():
            by.setdefault((i, j), []).append((c, h))
        self._by = by

    def count(self, robot, carried=()) -> int:
        """How many lattice poses the base can get to from here: a few hundred at least, or it is boxed in."""
        self.survey(robot, carried)
        return len(self.dist)

    def nodes(self):
        """The lattice poses the last survey reached: (keys, poses (n, 3), how far each is to drive)."""
        if self.inner is not None:
            return self.inner.nodes()
        keys = list(self.dist)
        return keys, np.array([self._pose(n) for n in keys]).reshape(-1, 3), np.array([self.dist[n] for n in keys])

    def still_reached(self, blocked) -> set:
        """Which of the lattice poses the base could still get to if it could not stand in
        `blocked` (a set of keys): for asking what would be cut off before putting something down."""
        if self.inner is not None:
            return self.inner.still_reached(blocked)
        todo = [n for n, frm in self.parent.items() if isinstance(frm, list) and n not in blocked]
        got = set(todo)
        while todo:
            i, j, h = todo.pop()
            a, b = MOVES[h]
            for n in ((i + a, j + b, h), (i - a, j - b, h), (i, j, (h + 1) % 16), (i, j, (h - 1) % 16)):
                if n in self.dist and n not in got and n not in blocked:
                    got.add(n)
                    todo.append(n)
        return got

    def lower_bound(self, x, y, yaw):
        """About how far it is to drive to a place; infinite if no lattice pose near it was reached."""
        if self.inner is not None:
            return self.inner.lower_bound(x, y, yaw)
        i, j, best = math.floor((x - self.origin[0]) / CELL), math.floor((y - self.origin[1]) / CELL), math.inf
        for a in (i, i + 1):
            for b in (j, j + 1):
                for c, h in self._by.get((a, b), ()):
                    dh = abs(_wrap(HEAD[h] - yaw))
                    if dh < 0.45:
                        best = min(best, c + 0.3 * dh)
        return best

    def _brushes(self, p, way) -> bool:
        """A closer look at a stretch of the way: whether anything comes nearer than TOUCH
        between the poses the search checked (a corner swings 8 cm from one to the next)."""
        for q in way:
            dyaw = _wrap(q[2] - p[2])
            n = int(max(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.02, abs(dyaw) / 0.03, 1))
            for t in np.linspace(0, 1, n + 1)[1:]:
                k = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * dyaw)
                if k not in self._fine:
                    near = self._r.near_things(k, self._carried)
                    self._fine[k] = any(d < min(self.touch, self._start_near.get(g, 1.0) - 0.004) for g, d in near.items())
                if self._fine[k]:
                    return True
            p = q
        return False

    def __call__(self, robot, goal, carried=()):
        """Waypoints [(x, y, yaw), ...], each leg a turn on the spot or a straight drive along
        the heading; None if there is no way (self.last says why)."""
        self.survey(robot, carried)
        self._fine, bad = {}, set()
        for _ in range(12):
            cut = len(self._cut) + len(bad)
            way = self._route(goal, bad)
            if way is not None or len(self._cut) + len(bad) == cut:
                return way
            if self._cut:
                self._search()
        self.last["why"] = "every way found passes too close to something"
        return None

    def _route(self, goal, bad):
        """The cheapest way to the goal; None if there is none, or if a closer look ruled this
        one out: then what was wrong with it is added to self._cut or `bad` and it is worth
        asking again."""
        goal, s = tuple(map(float, goal)), self._s
        if math.hypot(goal[0] - s[0], goal[1] - s[1]) < 1e-4 and abs(_wrap(goal[2] - s[2])) < 1e-4:
            return []
        if not self._ok(goal):
            self.last["why"] = "goal is not free"
            return None
        best = None
        for way in self._legs(s, goal):
            if self._clear(s, way) and not self._brushes(s, way):
                best = (self._way_cost(s, way), None, way)
                break
        i0, j0, cands = round((goal[0] - self.origin[0]) / CELL), round((goal[1] - self.origin[1]) / CELL), []
        for i in range(i0 - 4, i0 + 5):
            for j in range(j0 - 4, j0 + 5):
                for c, h in self._by.get((i, j), ()):
                    p = self._pose((i, j, h))
                    way = self._legs(p, goal)[0]
                    cands.append((c + self._way_cost(p, way), (i, j, h), way))
        cands.sort(key=lambda v: v[0])
        for c, n, way in cands[:400]:
            if best is not None and c >= best[0]:
                break
            if n not in bad and self._clear(self._pose(n), way):
                if self._brushes(self._pose(n), way):
                    bad.add(n)
                    continue
                best = (c, n, way)
                break
        if best is None:
            self.last["why"] = f"no way there ({len(self.dist)} places reached)"
            return None
        _, n, way = best
        pts = [tuple(q) for q in way]
        while n is not None:
            frm = self.parent[n]
            pts.insert(0, self._pose(n))
            if isinstance(frm, list):
                if self._brushes(s, frm):
                    self._cut.add((None, n))
                    return None
            elif self._brushes(self._pose(frm), [self._pose(n)]):
                self._cut |= {(frm, n), (n, frm)}
                return None
            if isinstance(frm, list):
                pts = [tuple(q) for q in frm] + pts
                break
            n = frm
        return _merge(s, pts)


def _merge(s, pts):
    """Join consecutive legs of the same kind; drop those that go nowhere."""
    out, cur, kind_prev = [], s, None
    for q in pts:
        d, a = math.hypot(q[0] - cur[0], q[1] - cur[1]), _wrap(q[2] - cur[2])
        if d < 1e-3 and abs(a) < 1e-3:
            continue
        kind = ("turn", a > 0) if d < 1e-3 else ("go", math.cos(cur[2]) * (q[0] - cur[0]) + math.sin(cur[2]) * (q[1] - cur[1]) > 0)
        frm = (out[-2] if len(out) > 1 else s)[2]
        if out and kind == kind_prev and (kind[0] == "go" or abs(_wrap(out[-1][2] - frm)) + abs(a) < 2.8):
            out[-1] = q
        else:
            out.append(q)
        kind_prev, cur = kind, q
    return out
