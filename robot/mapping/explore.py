"""The robot finds its way round a home it has never seen, and draws a map of it.

    e = Explorer(base, Slam("home.db"))
    e.run()                          # looks round, drives to where the known floor ends, and so on until nothing is left
    e.map.state(), e.poses, e.shots  # the floor map, where each picture was taken, and the pictures

`base` is the robot: sim/houses/sim_base.py in simulation. It needs
    base.odom            the wheels' (x, y, yaw)
    base.body            (x0, x1, half width) of its outline, m
    base.turn(angle), base.ahead(distance) -> None, or where it bumped into something: (front 1 or back -1, left 1, middle 0 or right -1)
    base.set_aside(...)  only if it can move loose things out of its way, see clear_way.py
    base.look(pan, tilt) -> (rgb, depth, f, (pos, R) of the camera in the robot's frame)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from clear_way import ClearWay, just_seen, loose_things
from floor_map import CELL, FREE, TAKEN, TOP, UNKNOWN, FloorMap, points, put_right, squareness, stereo_offset, view
from route import HEAD, STEP, Routes
from slam import compose, inverse, wrap

SIDE = 2.4  # m: from how close furniture should have been looked at
UP = -0.45  # head tilt for what stands on counters: at 0 the camera looks at the floor in front
WORTH = 1.0  # m2 of floor, or from WIDE_END m of an end of the known floor: for less it doesn't clear anything away
WIDE_END = 0.8
SPECKS = 40  # cells of bare floor within 0.75 x 0.75 m: noise behind a real wall gives fewer
FAR = 3.0  # m: what was only seen from further off than this may not be what it looks like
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
        self.squint = 0.0  # floor_map.stereo_offset
        self.off = self.off0 = np.zeros(3)  # the map's frame turned so that the walls run along its axes: then the base fits through narrower gaps
        self.fix, self.at_fix = np.zeros(3), self.odom
        self.driven = self.turned = self.total = 0.0
        self.given_up = []  # (x, y, until how many pictures) ends of the known floor that looking at didn't settle
        self.goals = []
        self.bumps = self.second_tries = 0
        self.looked_up = []  # (x, y, heading)
        self.straight, self.shift = {}, np.zeros(3)  # the poses after `straighten`, and what it did to the last one: later ones move along
        self.see_from = None
        self.hit_at = []  # every place where it bumped into something
        self.hit_turning = []  # (x, y, yaw, side) where a turn on the spot ran into something
        self.aside = None
        if hasattr(base, "set_aside"):
            self.aside = ClearWay(self)
        if known is not None:  # go on with a finished map
            self.map, self.poses = known.map, known.poses

    # ------------------------------------------------------------------------ where am I
    @property
    def odom(self):
        return compose(self.off, self.b.odom)

    def square_up(self):
        """Before the first picture goes on the map."""
        looks = [self.b.look(a, 0.0) for a in (-PAN, 0.0, PAN)]
        c = [stereo_offset(*q[1:]) for q in looks]
        c = [x for x in c if x is not None]
        self.squint = float(np.median(c)) if c else 0.0
        clouds = []
        for _, depth, f, cam in looks:
            depth = put_right(depth, self.squint)
            p, _ = points(depth, f, cam, step=4)
            clouds.append(p[(p[:, 2] > 0.3) & (p[:, 2] < TOP) & (np.hypot(p[:, 0], p[:, 1]) > 0.7)][:, :2])
        self.off = self.off0 = np.array([0.0, 0.0, -squareness(clouds)])
        self.fix, self.at_fix = self.odom, self.odom

    @property
    def pose(self):
        return compose(self.fix, compose(inverse(self.at_fix), self.odom))

    def see(self, pan=0.0, tilt=0.0, add=True):
        """A picture, and what it says about where the robot is and what the floor is like."""
        rgb, depth, f, cam = self.b.look(pan, tilt)
        depth = put_right(depth, self.squint)
        odom = self.odom
        now = view(depth, f, cam, self.b.body, rgb=rgb)
        self.slam.check = lambda new, old: self._fit(now, compose(self.shift, new)) > self._fit(now, compose(self.shift, old)) - 0.03
        x = self.slam.add(rgb, depth, f, cam, odom, (0.004 + 0.015 * self.driven, 0.004 + 0.015 * self.turned + 0.01 * self.driven))
        self.driven = self.turned = 0.0
        self.fix, self.at_fix = compose(self.shift, x.pose), odom
        if x.seen and x.id - x.seen > 12:
            self.links.append((x.id, x.seen))
        if add:
            if self.keep:
                self.shots[x.id] = Shot(x.id, rgb, np.clip(depth * 1000, 0, 65535).astype(np.uint16), f, cam, odom)
            self.map.add(x.id, now)
        return x

    def _fit(self, v, pose):
        """How well the walls and furniture in view v lie on those of the map if it was seen from `pose`: 0..1."""
        xy = v.xy[(v.stuff > 0) & (v.top > 0.25)]
        if len(xy) < 15 or not self.map.stuff.any():
            return 0.0
        c, s = math.cos(pose[2]), math.sin(pose[2])
        m = self.map
        i = m.cell(np.c_[pose[0] + c * xy[:, 0] - s * xy[:, 1], pose[1] + s * xy[:, 0] + c * xy[:, 1]])
        there, bare = m.stuff[i[:, 1], i[:, 0]], m.bare[i[:, 1], i[:, 0]]
        known = there + bare > 0.3
        return float((there[known] > 0.4 * (there + bare)[known]).mean()) if known.sum() > 15 else 0.0

    def find_again(self, pans=(-1.4, -0.7, 0.0, 0.7, 1.4)):
        """After much moving about without pictures, such as carrying something off: lay what it sees round about over the walls and furniture
        of the map, and take that for where it is. Wheels alone have been 3 degrees out, which bends all that is mapped from then on."""
        import cv2

        m, pts = self.map, []
        for a in pans:
            rgb, depth, f, cam = self.b.look(a, 0.0)
            v = view(put_right(depth, self.squint), f, cam, self.b.body)
            k = (v.stuff > 0) & (v.top > 0.4) & (np.hypot(*v.xy.T) < 3.5)
            pts.append(np.c_[v.xy[k], v.stuff[k]])
        pts = np.concatenate(pts)
        tall = (m.stuff > 0.4) & (m.stuff > 0.3 * (m.stuff + m.bare)) & (m.top > 0.4)
        if len(pts) < 150 or not tall.any():
            return
        w = pts[:, 2] / pts[:, 2].sum()
        # a wall is two or three cells thick on the map: its ridge counts most, or anywhere within it would be as good
        ridge = cv2.GaussianBlur(np.where(tall, np.minimum(m.stuff, 8.0) / 8, 0).astype(np.float32), (0, 0), 1.2)
        D = np.minimum(cv2.distanceTransform((~tall).astype(np.uint8), cv2.DIST_L2, 5) * CELL, 0.25).astype(np.float32)
        D = D + 0.05 * (1 - np.minimum(ridge / 0.6, 1)).astype(np.float32)

        def miss(q):
            c, s = math.cos(q[2]), math.sin(q[2])
            x, y = q[0] + c * pts[:, 0] - s * pts[:, 1], q[1] + s * pts[:, 0] + c * pts[:, 1]
            return float(cv2.remap(D, ((x - m.x0) / CELL - 0.5).astype(np.float32)[None], ((y - m.y0) / CELL - 0.5).astype(np.float32)[None], cv2.INTER_LINEAR)[0] @ w) 

        p = best = self.pose
        low = first = miss(p)
        for xy, turn in ((0.05, 0.035), (0.02, 0.012), (0.007, 0.004)):
            mid = best
            for i in range(-3, 4):
                for j in range(-3, 4):
                    for k in range(-3, 4):
                        q = mid + [i * xy, j * xy, k * turn]
                        d = miss(q)
                        if d < low:
                            low, best = d, q
        if low < 0.09 and low < first - 0.002:
            self.off = compose(compose(self.at_fix, compose(inverse(self.fix), best)), inverse(self.b.odom))
        d = compose(inverse(p), best)
        self.log(f"  found itself again by the walls: {100 * math.hypot(d[0], d[1]):.0f} cm and {math.degrees(d[2]):.1f} deg from where it thought, misfit {100 * low:.1f}")

    def redraw(self):
        new = self.slam.poses()
        if new:
            self.poses |= {k: self.straight[k] if k in self.straight else compose(self.shift, p) for k, p in new.items()}
        return self.map.draw(self.poses)

    def pictures(self):
        """{number: Shot} of all pictures so far, for `straighten`."""
        return self.shots

    def straighten(self):
        """Before going on with a large map: a bend blurs doorways until they look too narrow (tighten.py)."""
        from tighten import tighten  # which uses this file

        self.redraw()
        new, n = tighten(self.pictures(), self.poses)
        self.log(f"  straightened by {n} pairs of pictures" if n else "  the map is straight")
        if not n:
            return
        last = max(new)
        move = compose(new[last], inverse(self.poses[last]))
        at = np.array([self.poses[k] for k in new])
        ids = list(new)
        for i, q in enumerate(self.looked_up):  # along with the nearest picture
            k = ids[int(np.hypot(*(at[:, :2] - q[:2]).T).argmin())]
            self.looked_up[i] = tuple(compose(new[k], compose(inverse(self.poses[k]), q)))
        self.map.felt.clear(), self.goals.clear()
        self.straight, self.shift = new, compose(move, self.shift)
        self.fix, self.at_fix = compose(move, self.pose), self.odom
        self.poses = dict(new)

    # ---------------------------------------------------------------------------- moving
    def turn(self, a):
        """In bits, each with a picture: otherwise the next one may share nothing with the last."""
        n = max(1, math.ceil(abs(a) / 0.65))
        for k in range(n):
            r = self.b.turn(a / n)
            self.turned += abs(a / n)
            if r:
                return self._bumped(a / n, 0, r)
            if n > 1 and k < n - 1:
                self.see()
        return None

    def ahead(self, s):
        r = self.b.ahead(s)
        self.driven += abs(s)
        self.total += abs(s)
        return self._bumped(0, s, r) if r else None

    def _bumped(self, a, s, where):
        """It ran into something the map doesn't have: note it just outside the robot where its bumper felt it, and back off. Noting its whole
        front closed gaps that it had only clipped one side of."""
        self.bumps += 1
        x0, x1, w = self.b.body
        p = self.pose
        if s:
            xs = x1 + 0.05 if s > 0 else x0 - 0.05
            spots = [(xs, y) for y in (np.linspace(-w / 3, w / 3, 3) if where[1] == 0 else where[1] * np.linspace(0.6 * w, w, 2))]
        else:  # the corner that was swinging outwards
            spots = [(x1, math.copysign(w + 0.05, a)) if where[0] > 0 else (x0, -math.copysign(w + 0.05, a))]
        self.map.felt += [(*compose(p, (*q, 0))[:2], len(self.map.views)) for q in spots]
        self.hit_at.append(np.mean([compose(p, (*q, 0))[:2] for q in spots], 0))
        if not s:
            self.hit_turning.append((*p, math.copysign(1, a)))
        self.b.ahead(-math.copysign(0.08, s)) if s else self.b.turn(-math.copysign(0.10, a))
        self.log(f"  bumped at {np.round(p, 2)}")
        return "bumped"

    def _fits(self, st, p, a, s, grow=0.015):
        """Whether the base stays on bare floor while it turns by a at p and then drives s. What it stands on now is no obstacle."""
        x0, x1, w = self.b.body
        u, v = np.meshgrid(np.arange(x0 - grow, x1 + grow + 0.02, 0.03), np.arange(-w - grow, w + grow + 0.02, 0.03))
        q = np.c_[u.ravel(), v.ravel()]
        way = [(p[0], p[1], p[2] + a * t) for t in np.linspace(0, 1, 2 + int(abs(a) / 0.08))]
        h = p[2] + a
        way += [(p[0] + math.cos(h) * s * t, p[1] + math.sin(h) * s * t, h) for t in np.linspace(0, 1, 2 + int(abs(s) / 0.04))]
        cells = [self.map.cell(np.c_[x + math.cos(t) * q[:, 0] - math.sin(t) * q[:, 1], y + math.sin(t) * q[:, 0] + math.cos(t) * q[:, 1]]) for x, y, t in way]
        bad = st != FREE
        bad[cells[0][:, 1], cells[0][:, 0]] = False
        i = np.concatenate(cells)
        return not bad[i[:, 1], i[:, 0]].any()

    def _leg(self, p, q):
        """Turn and drive that bring it from p to the place of the pose q, backwards if that is what the plan does."""
        d = q - p
        h = math.atan2(d[1], d[0])
        back = abs(wrap(h - p[2])) > math.pi / 2 and abs(wrap(h - q[2])) > math.pi / 2
        return wrap(h + (math.pi if back else 0) - p[2]), math.hypot(d[0], d[1]) * (-1 if back else 1)

    def _on_to(self, st, p, way):
        # with a hand's breadth to spare if it can: its tail has clipped a doorway and a dishwasher on turning, where there was room enough
        return next((q for grow in (0.05, 0.015) for q in (self._leg(p, w) for w in way[::-1]) if self._fits(st, p, *q, grow)), None)

    def _shuffle(self, st, p, way, tried):
        """A small move to where the way on fits, and not one it has made from here before: it used to go to and fro until time was up."""
        here = [m for q, m in tried if math.hypot(*(q - p)[:2]) < 0.15]
        if len(here) > 1:
            return None
        moves = [(a, s) for a in np.arange(-0.6, 0.61, 0.1) for s in (0.0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3)]
        for a, s in sorted(moves, key=lambda m: abs(m[0]) + 2 * abs(m[1])):
            if abs(a) + abs(s) > 0.05 and not any(abs(a - b) < 0.05 and abs(s - t) < 0.05 for b, t in here) and \
                    self._fits(st, p, a, s, 0.0) and self._on_to(st, compose(compose(p, (0, 0, a)), (s, 0, 0)), way):
                tried.append((p.copy(), (a, s)))
                return a, s
        return None

    def _hits(self, p, a):
        """Whether it has twice run into something by this turn on this spot, on this trip or an earlier one."""
        return abs(a) > 0.05 and sum(q[3] * a > 0 and math.hypot(q[0] - p[0], q[1] - p[1]) < 0.12 and abs(wrap(q[2] - p[2])) < 0.3 for q in self.hit_turning) > 1

    def _retreat(self, st, p, tried):
        """A drive of 20 cm or more that fits and that it hasn't made from here."""
        here = [m for q, m in tried if math.hypot(*(q - p)[:2]) < 0.15]
        for s in (-0.3, 0.3, -0.2, 0.2):
            for a in (0.0, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0):
                if (a, s) not in here and not self._hits(p, a) and self._fits(st, p, a, s, 0.0):
                    tried.append((p.copy(), (a, s)))
                    return a, s
        return None

    def _get_free(self, st, pick):
        p, tried = self.pose, []
        moves = [(a, s) for a in np.arange(-3.0, 3.1, 0.2) for s in (0.0, -0.15, 0.15, -0.3, 0.3, 0.45)]
        for a, s in sorted(moves, key=lambda m: abs(m[0]) + 2 * abs(m[1])):
            q = compose(compose(p, (0, 0, a)), (s, 0, 0))
            if any(math.hypot(*(q - t)[:2]) < 0.12 and abs(wrap(q[2] - t[2])) < 0.5 for t in tried) or not self._fits(st, p, a, s, 0.0):
                continue
            tried.append(q)
            r = Routes(st, self.map, q, self.b.body, 0.02)
            k = pick(r) if r.s0 is not None else None
            if k is not None and np.isfinite(r.dist[k]):
                return a, s
            if len(tried) > 12:
                break
        return None

    def go(self, pick, label="", most=40):
        """Drive to pick(routes) -> node, looking and planning again every half metre. most: steps, on top of what the length of the way takes."""
        freed, tried, hits = False, [], []
        steps, far, tighter, been = 0, 0, 0, []
        while steps < most + far:
            steps += 1
            p = self.pose
            been.append(p)
            if sum(math.hypot(*(q - p)[:2]) < 0.1 and abs(wrap(q[2] - p[2])) < 0.15 for q in been) > 6:
                self.last = "to and fro"  # two plans that undo each other, each time it looks (house 89: 100 pictures on one spot)
                return False
            st = self.redraw()
            r = None
            plain, st = st, just_seen(self.map, st, self.poses)
            # first well clear of everything, then with a cell more round all that is loose: its place is a few cm off, and a sock's edge is
            # thin. The last only if it stands closer to something than it should
            loose = self.wider(st) if tighter < 2 else None
            for n, (grow, st) in enumerate(((0.10, loose), (0.05, loose), (0.05, st), (0.02, st), (0.05, plain), (0.02, plain), (-0.02, plain))):
                if n < tighter or grow < 0 and r.s0 is not None:
                    continue
                r = Routes(st, self.map, self.pose, self.b.body, grow)
                k = pick(r) if r.s0 is not None else None
                if k is not None and np.isfinite(r.dist[k]):
                    break
                tighter = max(tighter, min(n + 1, 2))  # for the rest of this trip: or it turns round for the long way each time that the short one looks too narrow
            else:
                self.last = "boxed in" if r.s0 is None else "no way there"
                # perhaps only from just here: shuffle to where there is a way, once
                move = None if freed else self._get_free(st, pick)
                freed = True
                if move is None:
                    return False
                if not (abs(move[0]) > 0.02 and self.turn(move[0])):
                    self.ahead(move[1])
                self.see()
                continue
            way = r.way(k)
            goal = way[-1]
            far = far or int(sum(math.hypot(*(b - a)[:2]) for a, b in zip(way, way[1:])) / 0.2)  # across a house and back in again 40 steps are soon gone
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
            # the plan is made on a grid of places and headings; the move that is made must fit as well, from where it really stands
            leg = self._on_to(st, p, way[i: j + 1]) or self._shuffle(st, p, way[i: j + 1], tried)
            here = [q for q in hits if math.hypot(*(q - p)[:2]) < 0.15]
            if len(here) > 1:  # marks by its own outline don't keep it from trying the same again
                leg = self._retreat(st, p, tried) if len(here) < 5 else None
                if leg is None:
                    self.last = "stuck"
                    return False
            if leg is None:  # it should just about go
                leg = self._leg(p, way[j])
                if any(math.hypot(*(q - p)[:2]) < 0.15 for q in hits):  # but it bumped into something here before: away from this spot
                    leg = self._retreat(st, p, tried)
                    if leg is None:
                        self.last = "stuck"
                        return False
            if self._hits(p, leg[0]):
                leg = self._retreat(st, p, tried)
                if leg is None:
                    self.last = "stuck"
                    return False
            a, s = leg
            if abs(a) > 0.02 and self.turn(a):
                hits.append(p.copy())
                self._have_it_out(way[i:])
                continue
            hit = self.ahead(s)
            if hit:
                hits.append(p.copy())
                self._have_it_out(way[i:])
            self.see()
            if not hit and math.hypot(*(goal - self.pose)[:2]) < 0.08 and abs(wrap(goal[2] - self.pose[2])) < 0.1:
                return True
        self.last = "took too long"
        return False

    def wider(self, st):
        """The map with one cell more round every loose thing."""
        import cv2

        loose = np.zeros(st.shape, np.uint8)
        for t in loose_things(self.map, st):
            loose[t.cells] = 1
        st = st.copy()
        st[(cv2.dilate(loose, np.ones((3, 3), np.uint8)) > 0) & (st == FREE)] = TAKEN
        return st

    def _have_it_out(self, way):
        """The second time that it bumps into the same unseen thing: carry it off, if it is loose."""
        at = self.hit_at[-1]
        if self.aside and sum(math.hypot(*(at - q)) < 0.3 for q in self.hit_at) > 1:
            self.aside.felt(at, way)

    def look_round(self, pans=(-PAN, 0.0, PAN), tilt=0.0):
        for a in pans:
            self.see(a, tilt)
        for a in pans[::-1]:  # once from each place, for finding things later
            p, h = self.pose, wrap(self.pose[2] + a)
            if all(math.hypot(p[0] - x, p[1] - y) > 0.8 or abs(wrap(h - t)) > 0.8 for x, y, t in self.looked_up):
                self.see(a, UP)
                self.looked_up.append((p[0], p[1], h))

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
        return self._pieces(edge)

    def far_walls(self, st):
        """Stretches of what looks like wall, like edges(), that may be an open doorway: only seen from afar, where depth is rough, and with a
        scatter of bare floor going on behind it. From 4 m the doorway of house 100 looked like that."""
        import cv2

        _, lab = cv2.connectedComponents((st == FREE).astype(np.uint8), connectivity=4)
        main = lab == np.bincount(lab[st == FREE]).argmax() if (st == FREE).any() else st == FREE
        beyond = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 5) * CELL
        specks = ((self.map.bare > 0.25) & ~main & (beyond > 0.4) & (beyond < 1.3)).astype(np.float32)
        many = cv2.boxFilter(specks, -1, (15, 15), normalize=False) >= SPECKS
        wall = (st == TAKEN) & (self.map.near > FAR) & (cv2.dilate(main.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        return [q for q in self._pieces(cv2.morphologyEx((wall & (cv2.dilate(many.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0)
                if q[2] >= 0.4]

    def _pieces(self, edge):
        import cv2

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
                    if not any(math.hypot(mid[0] - g[0], mid[1] - g[1]) < 0.35 for g in self.given_up if len(self.map.views) < g[2]):
                        out.append((*mid, len(mine) * CELL, mine))
        return sorted(out, key=lambda e: -e[2])

    def _clear_line(self, hides, a, b):
        n = max(2, int(np.hypot(*(b - a)) / (CELL / 2)))
        i = self.map.cell(a + (b - a) * np.linspace(0, 1, n)[:, None])
        return not hides[i[:, 1], i[:, 0]][:-4].any()

    def next_goal(self, st, r: Routes, least=0.0, edges=None):
        """The reachable pose from which an end of the known floor can be looked at, for the least driving per width of it."""
        import cv2

        best = None
        # the head sees over a low thing: a teddy bear in a doorway doesn't hide the floor behind it
        tall = cv2.dilate(((st == TAKEN) & ~self.map.is_low()).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        hides = (st == TAKEN) & tall
        e = [q for q in (self.edges(st) if edges is None else edges) if q[2] >= least]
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
                    if self._clear_line(hides, np.array([xs[i], ys[j]]), np.array([x, y])):
                        score = c[j, i] - 3.0 * min(wide, 1.2)
                        if best is None or score < best[0]:
                            best = (score, (x, y), np.ravel_multi_index((h, j, i), r.dist3.shape))
                        break
        return best and best[1:]

    def _unseen_sides(self, st):
        """Spots on the edge of furniture and walls that no upward look has shown from close by: (n, 2)."""
        import cv2

        edge = (st == TAKEN) & (self.map.top > 0.3) & (cv2.dilate((st == FREE).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        iy, ix = np.nonzero(edge)
        if not len(iy):
            return np.zeros((0, 2))
        _, first = np.unique((iy // 4) * 10000 + ix // 4, return_index=True)  # one every 20 cm
        t = np.c_[self.map.centre(ix[first], iy[first])]
        for x, y, h in self.looked_up:
            d = t - (x, y)
            near = (np.hypot(*d.T) < SIDE) & (np.abs(wrap(np.arctan2(d[:, 1], d[:, 0]) - h)) < 0.5)
            near[near] = self._in_sight(st, np.array([x, y]), t[near])
            t = t[~near]
        return t

    def _in_sight(self, st, p, t):
        """Which of the spots t nothing stands in front of, seen from p (low things can be seen over)."""
        u = np.linspace(0, 1, 40)[None, :, None]
        i = self.map.cell(p + (t[:, None] - p) * u)
        tall = (st == TAKEN) & (self.map.top > 1.1)
        far = np.hypot(*(t - p).T)[:, None] * (1 - u[..., 0]) > 0.2
        return ~(tall[i[..., 1], i[..., 0]] & far).any(1)

    def inspect(self, most=8, most_pictures=360):
        """Once the floor is known: go round and look at everything that stands there from close by, for finding things."""
        for g in range(most):
            st = self.redraw()
            t = self._unseen_sides(st)
            r = Routes(st, self.map, self.pose, self.b.body, 0.05)
            if len(t) < 4 or r.s0 is None or len(self.map.views) > most_pictures:
                break
            far = r.dist3.min(0)
            j, i = np.nonzero(np.isfinite(far))
            k = np.arange(0, len(j), max(1, len(j) // 250))
            j, i = j[k], i[k]
            at = np.c_[r.f.centre(i * STEP, j * STEP)]
            best = None
            for n in np.argsort(far[j, i]):
                d = np.hypot(*(t - at[n]).T)
                near = (d > 0.6) & (d < SIDE - 0.2)
                if near.sum() < 10 or best and near.sum() - 5.0 * far[j[n], i[n]] < best[0]:
                    continue
                near[near] = self._in_sight(st, at[n], t[near])
                score = near.sum() - 5.0 * far[j[n], i[n]]
                if near.sum() >= 10 and (best is None or score > best[0]):
                    best = (score, n, t[near])
            if best is None:
                break
            _, n, mine = best
            to = mine.mean(0) - at[n]
            h = int((r.dist3[:, j[n], i[n]] + 2.0 * np.abs(wrap(HEAD - math.atan2(to[1], to[0])))).argmin())  # it can look 90 degrees aside, not behind
            want = r.pose(np.ravel_multi_index((h, j[n], i[n]), r.dist3.shape))
            ok = self.go(lambda q: q.node(want), "inspect")
            p = self.pose
            left = wrap(np.arctan2(mine[:, 1] - p[1], mine[:, 0] - p[0]) - p[2])
            looks = 0
            for turned in range(2):
                while (np.abs(left) < 1.57).any() and looks < 5:
                    c = [(np.abs(wrap(left - a)) < 0.45).sum() for a in np.arange(-1.5, 1.51, 0.15)]
                    a = -1.5 + 0.15 * int(np.argmax(c))
                    if not max(c):
                        break
                    self.see(a, UP)
                    looks += 1
                    self.looked_up.append((*self.pose[:2], wrap(self.pose[2] + a)))
                    left = left[np.abs(wrap(left - a)) >= 0.45]
                if not len(left) or turned or not self._fits(st, self.pose, math.pi / 2 * np.sign(np.median(left)), 0.0):
                    break
                self.turn(math.pi / 2 * float(np.sign(np.median(left))))
                left = wrap(left + p[2] - self.pose[2])
            self.log(f"  look {g:2d} at {np.round(p[:2], 1)} {'ok' if ok else self.last}, {looks} pictures of {len(mine)} spots, {len(t)} were left; {len(self.map.views)} pictures, {self.total:.0f} m")
            if not ok or not looks:  # don't ask for the same again
                self.looked_up += [(*want[:2], a) for a in np.arange(-3, 3.1, 0.8)]

    def carefully(self, do):
        """Once all rooms are open there is no need to take faint marks for bare floor. Only what can't be done without that is then done the
        bold way."""
        bold, self.map.bold = self.map.bold, False
        try:
            self.redraw()
            ok = do()
        finally:
            self.map.bold = bold
        if not ok and bold:
            self.redraw()
            ok = do()
        return ok

    def back_to_start(self):
        """The same look round as at the start. Otherwise a large map's first corner may hang on its rest by one short stretch of wheel turns."""
        if math.hypot(*self.pose[:2]) < 1.0 or len(self.map.views) < 100:
            return
        ok = self.carefully(lambda: self.go(lambda q: q.node(np.zeros(3)), "start"))
        if math.hypot(*self.pose[:2]) < 1.5:
            for n in range(4):
                if n and self.turn(math.pi / 2):
                    break
                for a in (-PAN / 2, PAN / 2):
                    self.see(a)
        self.log(f"  back at the start: {'ok' if ok else self.last}, {len(self.map.views)} pictures, {self.total:.0f} m")

    def run(self, most_goals=60, most_pictures=360, stop=None):
        self.map.clear.append((0.0, 0.0, 0.72))  # somebody put it down with room to turn round
        t0 = time.time()
        self.square_up()
        self.look_round((-PAN, 0.0, PAN))
        for side in (1, 1, 1):
            self.turn(side * math.pi / 2)
            self.look_round((-PAN / 2, PAN / 2))
        self.explore(most_goals, most_pictures, stop, t0)
        self.carefully(lambda: self.inspect(most_pictures=most_pictures))
        self.back_to_start()
        # It may have given up a doorway that looked too narrow on a bent map
        if len(self.map.views) > 100:
            self.straighten()
        n, self.given_up = len(self.goals), []
        if self.map.bold:  # carefully again, and boldly only if there is no other way on
            self.map.bold, self.second_tries = False, 1
        self.explore(most_goals, most_pictures + 140, stop, t0, least=0.8)
        if len(self.goals) > n:
            self.carefully(lambda: self.inspect(most_pictures=most_pictures + 140))
        bold, self.map.bold = self.map.bold, False
        st = self.redraw()
        self.map.bold = bold
        return st

    def _beyond(self, least):
        """For ClearWay: an end of the known floor to look at on a map with the loose things gone, or else a piece of floor of
        WORTH or more that it could then stand on and can't now."""
        def pick(st, r):
            now = Routes(self.redraw(), self.map, self.pose, self.b.body, r.grow)
            self.see_from = None
            g = self.next_goal(st, r, max(least, WIDE_END))
            if g or now.s0 is None:
                return g and g[1]
            import cv2

            if now.N != r.N:  # the map has grown in between: nothing to compare with
                return None
            old = np.isfinite(now.dist3).any(0)
            new = np.isfinite(r.dist3) & (cv2.distanceTransform((~old).astype(np.uint8), cv2.DIST_L2, 5) * STEP * CELL > 0.35)  # not just a bit beside
            _, lab, box, _ = cv2.connectedComponentsWithStats(new.any(0).astype(np.uint8), connectivity=8)
            one = 1 + int(box[1:, 4].argmax()) if len(box) > 1 else 0
            if not one or box[one, 4] * (STEP * CELL) ** 2 < WORTH:
                return None
            k = int(np.argmax(np.where(new & (lab == one), r.dist3, -1)))
            self.see_from = r.pose(k)
            return k
        return pick

    def _clear_way(self, least) -> bool:
        """Have something loose out of the way, if that opens up more floor. True if it is worth planning again."""
        n = len(self.aside.log)
        if not self.aside.open(self._beyond(least)):
            return False
        if self.see_from is not None and any(q.get("moved") for q in self.aside.log[n:]):
            want = self.see_from
            self.go(lambda q: q.node(want), "beyond")
            self.look_round()
        return True

    def explore(self, most_goals, most_pictures, stop, t0, least=0.0):
        """To one end of the known floor after the other, until none is left that it can get to."""
        for g in range(most_goals):
            if len(self.map.views) > most_pictures or (stop and stop()):
                break
            st = self.redraw()
            goal = None
            for grow in (0.05, 0.02, -0.02):  # the last only if it stands closer to something than it should: its place is a few cm off
                if grow < 0 and r.s0 is not None:
                    continue
                r = Routes(st, self.map, self.pose, self.b.body, grow)
                goal = goal or self.next_goal(st, r, least)
            if goal is None and self.second_tries and self.aside and self._clear_way(least):
                continue
            if goal is None and r.s0 is not None:
                goal = self.next_goal(st, r, edges=self.far_walls(st))
            if goal is None and self.second_tries < 3:
                # before it stops: what it bumped into counts as passable again, and it may try again where it couldn't get to
                self.second_tries += 1
                self.map.felt.clear()
                # rather over a fork than not into a room; mostly it is the strip under a door anyway
                self.map.bold = self.second_tries > 1
                self.given_up = [q for q in self.given_up if q[2] == math.inf]
                continue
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
            been = sum(math.hypot(x - q[0], y - q[1]) < 0.5 for q in self.goals)
            if gain < 30 or not ok or (around == UNKNOWN).mean() > 0.25 or been > 2:
                # one it couldn't get to may be worth a second try once it has seen more
                again = not ok and not any(math.hypot(x - q[0], y - q[1]) < 0.35 for q in self.given_up)
                self.given_up.append((x, y, len(self.map.views) + 15 if again else math.inf))
            self.log(f"  {g:2d} ({x:5.1f}, {y:5.1f}) {'ok ' if ok else self.last} +{gain * CELL**2:.1f} m2, {len(self.map.views)} pictures, "
                     f"{self.total:.0f} m, {time.time() - t0:.0f} s")
