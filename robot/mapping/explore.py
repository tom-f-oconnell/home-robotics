"""The robot finds its way round a home it has never seen, and draws a map of it.

    e = Explorer(base, Slam("home.db"))
    e.run()                          # looks round, drives to where the known floor ends, and so on until nothing is left
    e.map.state(), e.poses, e.shots  # the floor map, where each picture was taken, and the pictures

`base` is the robot: sim/houses/sim_base.py in simulation. It needs
    base.odom            the wheels' (x, y, yaw)
    base.body            (x0, x1, half width) of its outline, m
    base.turn(angle), base.ahead(distance) -> None, or "bumped"
    base.look(pan, tilt) -> (rgb, depth, f, (pos, R) of the camera in the robot's frame)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from floor_map import CELL, FREE, TAKEN, UNKNOWN, FloorMap, view
from route import HEAD, STEP, Routes
from slam import compose, inverse, wrap

PAN = math.radians(52)  # between the pictures of one look round: they overlap by about 15 degrees


@dataclass
class Shot:
    id: int
    rgb: np.ndarray
    depth: np.ndarray  # mm
    f: float
    cam: tuple
    odom: np.ndarray


class Explorer:
    def __init__(self, base, slam, log=print, keep=True, known: "Explorer | None" = None):
        self.b, self.slam, self.log, self.keep = base, slam, log, keep
        self.map = FloorMap()
        self.shots, self.poses, self.links = {}, {}, []
        self.fix, self.at_fix = np.zeros(3), np.array(base.odom, float)
        self.driven = self.turned = self.total = 0.0
        self.given_up = []  # (x, y) ends of the known floor that looking at didn't settle
        self.goals = []
        self.bumps = 0
        if known is not None:  # go on with a finished map
            self.map, self.poses = known.map, known.poses

    # ------------------------------------------------------------------------ where am I
    @property
    def pose(self):
        return compose(self.fix, compose(inverse(self.at_fix), self.b.odom))

    def see(self, pan=0.0, tilt=0.0, add=True):
        """A picture, and what it says about where the robot is and what the floor is like."""
        rgb, depth, f, cam = self.b.look(pan, tilt)
        odom = np.array(self.b.odom, float)
        x = self.slam.add(rgb, depth, f, cam, odom, (0.004 + 0.015 * self.driven, 0.004 + 0.015 * self.turned + 0.01 * self.driven))
        self.driven = self.turned = 0.0
        self.fix, self.at_fix = x.pose, odom
        if x.seen and x.id - x.seen > 12:
            self.links.append((x.id, x.seen))
        if add:
            if self.keep:
                self.shots[x.id] = Shot(x.id, rgb, np.clip(depth * 1000, 0, 65535).astype(np.uint16), f, cam, odom)
            self.map.add(x.id, view(depth, f, cam, self.b.body))
        return x

    def redraw(self):
        new = self.slam.poses()
        if new:
            self.poses |= new
        return self.map.draw(self.poses)

    # ---------------------------------------------------------------------------- moving
    def turn(self, a):
        """In bits, each with a picture: otherwise the next one may share nothing with the last."""
        n = max(1, math.ceil(abs(a) / 0.65))
        for k in range(n):
            r = self.b.turn(a / n)
            self.turned += abs(a / n)
            if r:
                return self._bumped(a / n, 0)
            if n > 1 and k < n - 1:
                self.see()
        return None

    def ahead(self, s):
        r = self.b.ahead(s)
        self.driven += abs(s)
        self.total += abs(s)
        return self._bumped(0, s) if r else None

    def _bumped(self, a, s):
        """It ran into something the map doesn't have: note it just outside the robot on that side, and back off."""
        self.bumps += 1
        x0, x1, w = self.b.body
        p = self.pose
        if s:
            xs = x1 + 0.05 if s > 0 else x0 - 0.05
            spots = [(xs, y) for y in np.linspace(-w, w, 5)]
        else:  # the corners that were swinging outwards
            spots = [(x0, -math.copysign(w + 0.05, a)), (x1, math.copysign(w + 0.05, a))]
        self.map.felt += [tuple(compose(p, (*q, 0))[:2]) for q in spots]
        self.b.ahead(-math.copysign(0.08, s)) if s else self.b.turn(-math.copysign(0.10, a))
        self.log(f"  bumped at {np.round(p, 2)}")
        return "bumped"

    def go(self, pick, label="", most=40):
        """Drive to pick(routes) -> node, looking and planning again every half metre."""
        for _ in range(most):
            st = self.redraw()
            r = None
            for grow in (0.05, 0.02):
                r = Routes(st, self.map, self.pose, self.b.body, grow)
                k = pick(r) if r.s0 is not None else None
                if k is not None and np.isfinite(r.dist[k]):
                    break
            else:
                self.last = "boxed in" if r.s0 is None else "no way there"
                return False
            way = r.way(k)
            goal = way[-1]
            p = self.pose
            way = way[1:] if len(way) > 1 and math.hypot(*(way[0] - p)[:2]) < 0.12 else way
            # one turn, then one straight stretch of up to 0.6 m
            i = 0
            while i + 1 < len(way) and math.hypot(*(way[i] - p)[:2]) < 0.06:
                i += 1
            if math.hypot(*(way[i] - p)[:2]) < 0.06:  # only a turn is left
                a = wrap(way[i][2] - p[2])
                if abs(a) > 0.05 and self.turn(a):
                    continue
                return True
            h, j = math.atan2(way[i][1] - p[1], way[i][0] - p[0]), i
            while j + 1 < len(way) and math.hypot(*(way[j + 1] - p)[:2]) <= 0.62 and \
                    abs(wrap(math.atan2(way[j + 1][1] - p[1], way[j + 1][0] - p[0]) - h)) < 0.06:
                j += 1
            d = way[j] - p
            h = math.atan2(d[1], d[0])
            back = abs(wrap(h - p[2])) > math.pi / 2 and abs(wrap(h - way[j][2])) > math.pi / 2
            a = wrap(h + (math.pi if back else 0) - p[2])
            if abs(a) > 0.02 and self.turn(a):
                continue
            s = math.hypot(d[0], d[1]) * (-1 if back else 1)
            hit = self.ahead(s)
            self.see()
            if not hit and math.hypot(*(goal - self.pose)[:2]) < 0.08 and abs(wrap(goal[2] - self.pose[2])) < 0.1:
                return True
        self.last = "took too long"
        return False

    def look_round(self, pans=(-PAN, 0.0, PAN), tilt=0.0):
        for a in pans:
            self.see(a, tilt)

    # ------------------------------------------------------------------------- exploring
    def edges(self, st):
        """Places where bare floor meets what hasn't been seen: [(x, y, how wide, cells)], widest first."""
        import cv2

        free, unk = st == FREE, st == UNKNOWN
        edge = free & cv2.dilate(unk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # a pinhole isn't an end of the floor: the unknown has to go on behind it
        deep = cv2.boxFilter(unk.astype(np.float32), -1, (7, 7), normalize=True) > 0.3
        edge &= deep
        nu, lu, su, _ = cv2.connectedComponentsWithStats(unk.astype(np.uint8), connectivity=4)
        small = np.isin(lu, np.flatnonzero(su[:, 4] * CELL**2 < 0.25)) & unk  # a shadow behind a table leg isn't worth a trip
        edge &= cv2.dilate((unk & ~small).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        n, lab = cv2.connectedComponents(edge.astype(np.uint8), connectivity=8)
        out = []
        for i in range(1, n):
            iy, ix = np.nonzero(lab == i)
            if len(iy) < 6:
                continue
            # cut long ones into pieces of under 1.2 m
            pts = np.c_[self.map.centre(ix, iy)]
            k = max(1, round(len(iy) * CELL / 1.2))
            c = pts[np.linspace(0, len(pts) - 1, k).astype(int)]
            for _ in range(6):
                near = np.linalg.norm(pts[:, None] - c[None], axis=2).argmin(1)
                c = np.array([pts[near == q].mean(0) if (near == q).any() else c[q] for q in range(k)])
            for q in range(k):
                mine = pts[near == q]
                if len(mine) >= 6:
                    mid = mine[np.linalg.norm(mine - mine.mean(0), axis=1).argmin()]
                    if not any(math.hypot(mid[0] - g[0], mid[1] - g[1]) < 0.35 for g in self.given_up):
                        out.append((*mid, len(mine) * CELL, mine))
        return sorted(out, key=lambda e: -e[2])

    def _clear_line(self, st, a, b):
        n = max(2, int(np.hypot(*(b - a)) / (CELL / 2)))
        i = self.map.cell(a + (b - a) * np.linspace(0, 1, n)[:, None])
        v = st[i[:, 1], i[:, 0]]
        return not (v[:-4] == TAKEN).any()

    def next_goal(self, st, r: Routes):
        """The reachable pose from which an end of the known floor can be looked at, for the least driving per width of it."""
        best = None
        e = self.edges(st)
        if not e or r.s0 is None:
            return None
        xs, ys = r.f.centre(np.arange(r.N) * STEP, np.arange(r.N) * STEP)
        for x, y, wide, _ in e:
            d = np.hypot(xs[None] - x, ys[:, None] - y)
            to = np.arctan2(y - ys[:, None], x - xs[None])
            near = (d > 0.75) & (d < 2.2)
            for h in range(16):
                c = np.where(near & (np.abs(wrap(HEAD[h] - to)) < 0.45), r.dist3[h], np.inf) + 0.3 * np.abs(d - 1.2)
                for k in np.argsort(c, axis=None)[:3]:
                    j, i = np.unravel_index(k, c.shape)
                    if not np.isfinite(c[j, i]):
                        break
                    if self._clear_line(st, np.array([xs[i], ys[j]]), np.array([x, y])):
                        score = c[j, i] - 3.0 * min(wide, 1.2)
                        if best is None or score < best[0]:
                            best = (score, (x, y), np.ravel_multi_index((h, j, i), r.dist3.shape))
                        break
        return best and best[1:]

    def run(self, most_goals=60, most_pictures=260, stop=None):
        self.map.clear.append((0.0, 0.0, 0.72))  # somebody put it down with room to turn round
        t0 = time.time()
        self.look_round((-PAN, 0.0, PAN))
        for side in (1, 1, 1):
            self.turn(side * math.pi / 2)
            self.look_round((-PAN / 2, PAN / 2))
        for g in range(most_goals):
            if len(self.map.views) > most_pictures or (stop and stop()):
                break
            st = self.redraw()
            goal = None
            for grow in (0.05, 0.02):
                r = Routes(st, self.map, self.pose, self.b.body, grow)
                goal = goal or self.next_goal(st, r)
            if goal is None:
                self.log(f"  nothing left to look at ({len(self.edges(st))} ends out of reach)" if r.s0 is not None else "  boxed in")
                break
            (x, y), k = goal
            want = r.pose(k)
            n0 = (st != UNKNOWN).sum()
            ok = self.go(lambda q: q.node(want), "edge")
            d = np.array([x, y]) - self.pose[:2]
            a = wrap(math.atan2(d[1], d[0]) - self.pose[2])
            if ok or math.hypot(*d) < 2.5:
                a = float(np.clip(a, -0.6, 0.6))
                self.look_round((a - PAN * 0.9, a, a + PAN * 0.9) if ok else (a,))
            st = self.redraw()
            i = self.map.cell((x, y))
            around = st[i[1] - 3: i[1] + 4, i[0] - 3: i[0] + 4]
            gain = (st != UNKNOWN).sum() - n0
            self.goals.append((x, y, ok, int(gain)))
            if gain < 30 or not ok or (around == UNKNOWN).mean() > 0.25:
                self.given_up.append((x, y))
            self.log(f"  {g:2d} ({x:5.1f}, {y:5.1f}) {'ok ' if ok else self.last} +{gain * CELL**2:.1f} m2, {len(self.map.views)} pictures, "
                     f"{self.total:.0f} m, {time.time() - t0:.0f} s")
        return self.redraw()
