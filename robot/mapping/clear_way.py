"""Loose things that shut the robot out of a part of the home: which one it is, and moving it aside.

    way = ClearWay(explorer)
    way.open(pick)        # pick(state, routes) -> node to get to, or None. True if something in the way was dealt with: plan again

What is low, small and stands by itself on the map may be a loose thing. If there would be a way with all of those gone, the first one
that this way runs into is the one to move. The robot drives up to it, looks again, and only if it is still there asks its base to
pick it up and set it down on bare floor beside the way:
    base.set_aside((x, y), floor cells it may cover (n, 2), the best middles for it (k, 2)) -> dict(moved=bool, to=(x, y), outline=points (n, 2) on it there, size=m, why=...), all in the robot's frame as it stands then
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from floor_map import CELL, FREE, TAKEN
from route import HEAD, STEP, Routes
from slam import compose, inverse, wrap

WIDE = 1.1  # m: wider things are furniture to it, as are those higher than floor_map.TALL


@dataclass
class Loose:
    mid: np.ndarray
    cells: tuple  # (iy, ix)
    size: float  # m, across


def loose_things(fm, st):
    low = (st == TAKEN) & fm.is_low()
    n, lab, box, _ = cv2.connectedComponentsWithStats((st == TAKEN).astype(np.uint8), connectivity=8)
    for i in range(1, n):  # a thing by itself may have a stray high point: one bad bit of depth in any of the pictures
        x, y, w, h, a = box[i]
        if max(w, h) * CELL <= WIDE:
            here = lab[y: y + h, x: x + w] == i
            if low[y: y + h, x: x + w][here].mean() > 0.6:
                low[y: y + h, x: x + w] |= here
    n, lab, box, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = box[i]
        if max(w, h) * CELL > WIDE:
            continue
        iy, ix = np.nonzero(lab[y: y + h, x: x + w] == i)
        iy, ix = iy + y, ix + x
        out.append(Loose(np.array([v.mean() for v in fm.centre(ix, iy)]), (iy, ix), math.hypot(w, h) * CELL))
    return out


def just_seen(fm, st, poses, last=10, near=1.8, least=2):
    """`st` with the small low things near the robot where the last few pictures show them. After a long drive the map may be bent: a sock that it
    had seen from elsewhere was marked 23 cm beside its place, and the many old pictures outvoted the new ones that had it right."""
    from floor_map import FloorMap

    late = [k for k in sorted(poses) if k in fm.views][-last:]
    if not late:
        return st
    new = FloorMap(fm.n * CELL)
    new.views = {k: fm.views[k] for k in late}
    seen = new.draw({k: poses[k] for k in late})
    here, out = poses[late[-1]], st.copy()
    for t in loose_things(new, seen):
        if len(t.cells[0]) >= least and math.hypot(*(t.mid - here[:2])) < near:
            out[t.cells] = np.where(st[t.cells] == FREE, TAKEN, st[t.cells])
    return out


def places(floor, outline, near, most=40, margin=0.04, cell=CELL, good=None):
    """good: points (k, 2) near which it does no harm; anywhere else only if it fits at none of them. Where a thing fits on the floor cells `floor` (n, 2): [(x, y, turn)], nearest to `near` first. outline: points (m, 2) on it,
    from its middle, as it is held now; turn is from there."""
    lo = floor.min(0) - 1.2
    shape = np.ceil((floor.max(0) + 1.2 - lo) / (cell / 2)).astype(int)[::-1]  # on a finer grid: the cells may lie askew
    ok = np.zeros(shape, np.uint8)
    i = np.floor((floor - lo) / (cell / 2)).astype(int)
    ok[i[:, 1], i[:, 0]] = 1
    ok = cv2.morphologyEx(ok, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    r = int(np.ceil((np.abs(outline).max() * 1.5 + margin) / (cell / 2)))
    out = []
    for turn in np.arange(8) * math.pi / 4:
        c, s = math.cos(turn), math.sin(turn)
        q = np.round(outline @ np.array([[c, s], [-s, c]]) / (cell / 2)).astype(int) + r
        k = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        k[q[:, 1], q[:, 0]] = 1
        k = cv2.dilate(k, np.ones((2 * round(margin / (cell / 2)) + 1,) * 2, np.uint8))
        bad = cv2.filter2D((ok == 0).astype(np.float32), -1, k.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
        iy, ix = np.nonzero((bad < 0.5) & (ok > 0))
        p = np.c_[ix + 0.5, iy + 0.5] * cell / 2 + lo
        for x, y in p[(ix % 6 == 0) & (iy % 6 == 0)]:
            out.append((float(x), float(y), float(turn)))
    out.sort(key=lambda g: math.hypot(g[0] - near[0], g[1] - near[1]))
    if good is not None and len(good):
        good = np.asarray(good)
        d = np.hypot(np.array([g[0] for g in out])[:, None] - good[:, 0], np.array([g[1] for g in out])[:, None] - good[:, 1]) if out else np.zeros((0, len(good)))
        mine = [[g for g, e, k in zip(out, d.min(1), d.argmin(1)) if k == i and e < 0.09] for i in range(len(good))]
        some = sum(map(bool, mine))
        if some:  # some at each: the nearest may all lie behind the doorway that it can't get through with the thing in its hand
            n = math.ceil(most / some)
            return sorted((g for m in mine for g in m[:: max(1, len(m) // n)][:n]), key=lambda g: math.hypot(g[0] - near[0], g[1] - near[1]))[:most + some]
    return out[:: max(1, len(out) // (4 * most))][:most]


def swept(fm, way, body, grow=0.02):
    """The cells the base covers on a way, and for each the number of the first pose that does."""
    when = np.full((fm.n, fm.n), 10**6)
    u, v = np.meshgrid(np.arange(body[0] - grow, body[1] + grow + 0.02, 0.03), np.arange(-body[2] - grow, body[2] + grow + 0.02, 0.03))
    q = np.c_[u.ravel(), v.ravel()]
    for k, (x, y, t) in enumerate(way):
        i = fm.cell(np.c_[x + math.cos(t) * q[:, 0] - math.sin(t) * q[:, 1], y + math.sin(t) * q[:, 0] + math.cos(t) * q[:, 1]])
        np.minimum.at(when, (i[:, 1], i[:, 0]), k)
    return when


class ClearWay:
    def __init__(self, e, most=8):
        self.e, self.left = e, most
        self.no = []  # (x, y): where it didn't work
        self.tried = []  # (x, y of the thing, x, y of the robot): it gets a second try from elsewhere, as the arm may fit from there
        self.grow = 0.05  # the room to spare that it planned with
        self.log = []  # what was done, for the report

    def blocker(self, st, pick):
        """(the first loose thing in the way, the way), or None if clearing wouldn't help."""
        e = self.e
        things = [t for t in loose_things(e.map, st) if not any(math.hypot(*(t.mid - q)) < 0.3 for q in self.no)]
        if not things:
            return None
        gone = st.copy()
        for t in things:
            gone[t.cells] = FREE
        for grow in (0.05, 0.02):  # in a narrow home there may be no way with room to spare
            r = Routes(gone, e.map, e.pose, e.b.body, grow)
            k = pick(gone, r) if r.s0 is not None else None
            if k is not None and np.isfinite(r.dist[k]):
                break
        else:
            return None
        want, asked = r.pose(k), set()
        while True:
            way = r.way(k)
            when = swept(e.map, way, e.b.body, grow)
            hit = sorted((t for t in things if when[t.cells].min() < 10**6), key=lambda t: when[t.cells].min())
            t = next((t for t in hit if id(t) not in asked), None)
            if t is None:
                break
            asked.add(id(t))
            there = gone.copy()  # would it get there with this one left where it is?
            there[t.cells] = TAKEN
            r2 = Routes(there, e.map, e.pose, e.b.body, grow)
            k2 = r2.node(want) if r2.s0 is not None else None
            if k2 is not None and np.isfinite(r2.dist[k2]):
                gone, r, k = there, r2, k2
        hit = [t for t in hit if (gone[t.cells] == FREE).all()]
        self.grow = grow
        return (hit[0], way, when) if hit else None

    def _floor(self, st, t, when, reach=2.2):
        """Bare floor round about that the way doesn't need: the middles (n, 2) of its cells. It may be put down on these."""
        ok = (st == FREE) & (when == 10**6)
        ok[t.cells] = when[t.cells] == 10**6
        iy, ix = np.nonzero(ok)
        p = np.c_[self.e.map.centre(ix, iy)]
        return p[np.hypot(*(p - t.mid).T) < reach]

    def harmless(self, st, t, floor, when=None, enough=12, tries=40):
        """Points of `floor`, nearest first, where the thing would shut nothing off: not only the way it is about to go stays open, but
        every place that it can get to with the thing gone. Otherwise it is soon in the way again, perhaps behind the robot."""
        e, size = self.e, max(t.size, 0.2) / 2 + 0.1
        gone = st.copy()
        gone[t.cells] = FREE
        reach = lambda s: np.isfinite(Routes(s, e.map, e.pose, e.b.body, self.grow).dist3).any(0)  # noqa: E731
        before, part = reach(gone), Routes.part(gone, e.map)
        q = np.round(floor / 0.2).astype(int)
        _, i = np.unique(q, axis=0, return_index=True)
        c = floor[i]
        gx, gy = e.map.centre(*np.meshgrid(np.arange(e.map.n), np.arange(e.map.n)))
        free = cv2.distanceTransform((gone == FREE).astype(np.uint8), cv2.DIST_L2, 5) * CELL
        j = e.map.cell(c)
        c = c[free[j[:, 1], j[:, 0]] > min(t.size, 0.5) / 2]  # room for most things of this size; the hand finds out which way round
        c = c[np.hypot(*(c - e.pose[:2]).T) > 0.35]
        c = c[np.argsort(np.hypot(*(c - t.mid).T))]
        well = np.zeros(len(c), bool)
        if when is not None and len(c):  # a hand's width from where it will drive, if it can be: it ran over the edge of a towel laid beside the base
            off = cv2.distanceTransform((when == 10**6).astype(np.uint8), cv2.DIST_L2, 5) * CELL
            j = e.map.cell(c)
            well = off[j[:, 1], j[:, 0]] > t.size / 2 + 0.12
        out = []
        for c in (c[well], c[~well]):
            for p in c[:: max(1, len(c) // tries)]:
                near = np.hypot(gx - p[0], gy - p[1])
                there = gone.copy()
                there[(near < size) & (there == FREE)] = TAKEN
                after = reach(there)
                iy, ix = np.nonzero(before & ~after)
                x, y = part.centre(ix * STEP, iy * STEP)
                # beside the thing it can't stand, of course; only what lies further off counts
                if (np.hypot(x - p[0], y - p[1]) > size + 0.75).sum() * (STEP * CELL) ** 2 > 0.15:
                    continue
                out.append(p)
                if len(out) >= enough:
                    break
            if out:
                break
        return np.array(out).reshape(-1, 2)

    @staticmethod
    def _room_for_arms(t, r, k, half):
        """For nodes k: whether all is clear from the base to the thing, `half` to either side. Square to a doorway it is; slanting against its
        post there is no room left for the arms."""
        _, j, i = np.unravel_index(k, (16, r.N, r.N))
        x, y = r.f.centre(i * STEP, j * STEP)
        d, a = np.hypot(x - t.mid[0], y - t.mid[1]), np.arctan2(t.mid[1] - y, t.mid[0] - x)
        u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 1, 30), np.linspace(-half, half, 15)))
        u = 0.1 + u[None] * (d[:, None] - 0.1)
        px, py = x[:, None] + np.cos(a)[:, None] * u - np.sin(a)[:, None] * v, y[:, None] + np.sin(a)[:, None] * u + np.cos(a)[:, None] * v
        q = np.clip(r.f.cell(np.stack([px, py], -1)), 0, r.f.n - 1)
        return ~((r.state[q[..., 1], q[..., 0]] == TAKEN) & (np.hypot(px - t.mid[0], py - t.mid[1]) > t.size / 2 + 0.05)).any(1)

    def stand(self, t, r):
        """The node to pick it up from: near, facing it, and with room for the arms if there is any such place."""
        xs, ys = r.f.centre(np.arange(r.N) * STEP, np.arange(r.N) * STEP)
        d, to = np.hypot(xs[None] - t.mid[0], ys[:, None] - t.mid[1]), np.arctan2(t.mid[1] - ys[:, None], t.mid[0] - xs[None])
        c = np.stack([np.where((d > 0.8) & (d < 1.6) & (np.abs(wrap(HEAD[h] - to)) < 0.5), r.dist3[h], np.inf) for h in range(16)])
        for a in self.tried:
            if math.hypot(*(t.mid - a[:2])) < 0.3:
                c = np.where(np.hypot(xs[None] - a[2], ys[:, None] - a[3]) < 0.25, np.inf, c)
        k = np.flatnonzero(np.isfinite(c))
        k = k[np.argsort(c.flat[k])]
        for least, half in ((1.0, 0.38), (1.0, 0.30), (0.8, 0.38), (0.8, 0.30)):  # nearer than a metre it can hardly turn in front of a doorway
            far = k[d.ravel()[k % d.size] > least]
            clear = far[self._room_for_arms(t, r, far, half)] if len(far) else far
            if len(clear):
                return int(clear[0])
        return int(k[0]) if len(k) else None

    def open(self, pick) -> bool:
        e = self.e
        if self.left <= 0:
            return False
        st = e.redraw()
        got = self.blocker(st, pick)
        if got is None:
            return False
        t, way, _ = got
        want = way[-1]  # from close by another goal may be the nearest: then it would drive to and fro between two things that bar two ways
        self.left -= 1

        entry = {"at": t.mid.round(2).tolist(), "size_m": round(t.size, 2)}
        self.log.append(entry)
        if not e.go(lambda r: self.stand(t, r), "up to it") and math.hypot(*(t.mid - e.pose[:2])) > 1.8:
            return self._gave_up(t, entry, "can't get near it: " + e.last)
        d = t.mid - e.pose[:2]
        for tilt in (0.0, 0.25):
            e.see(float(np.clip(wrap(math.atan2(d[1], d[0]) - e.pose[2]), -1.5, 1.5)), tilt)
        st = e.redraw()
        got = self.blocker(st, lambda gone, r: r.node(want)) or self.blocker(st, pick)
        if got is None or math.hypot(*(got[0].mid - t.mid)) > 0.5:
            entry["result"] = "not in the way after a closer look"
            e.log(f"  something low at {t.mid.round(1)}: {entry['result']}")
            again = sum(q.get("result") == entry["result"] and math.hypot(q["at"][0] - t.mid[0], q["at"][1] - t.mid[1]) < 0.3 for q in self.log) > 1
            if got is None or again:  # nor is there a way without it: leave it
                self.no.append(t.mid)
            return True
        t, way, when = got
        return self._aside(st, t, when, entry)

    def felt(self, at, way) -> bool:
        """It keeps bumping into something at `at` that it can't see, on its `way`. True if that was carried off."""
        e = self.e
        if self.left <= 0 or any(math.hypot(*(at - q)) < 0.3 for q in self.no):
            return False
        self.left -= 1
        st = e.redraw()
        gx, gy = e.map.centre(*np.meshgrid(np.arange(e.map.n), np.arange(e.map.n)))
        t = Loose(np.asarray(at), np.nonzero(np.hypot(gx - at[0], gy - at[1]) < 0.08), 0.5)
        entry = {"at": np.round(at, 2).tolist(), "felt": True}
        self.log.append(entry)
        return self._aside(st, t, swept(e.map, way, e.b.body, 0.05), entry) and bool(entry.get("moved"))

    def _aside(self, st, t, when, entry):
        e = self.e
        floor = self._floor(st, t, when)
        if len(floor) < 20:
            return self._gave_up(t, entry, "no floor to put it on")
        stood, back = e.pose, inverse(e.pose)
        c, s = math.cos(back[2]), math.sin(back[2])
        here = lambda p: p @ np.array([[c, s], [-s, c]]) + back[:2]  # noqa: E731
        res = e.b.set_aside(compose(back, (*t.mid, 0))[:2], here(floor), here(self.harmless(st, t, floor, when)))
        e.driven, e.turned = e.driven + 1.5, e.turned + 1.5
        entry |= {k: v for k, v in res.items() if k not in ("to", "outline")}
        if res.get("moved"):
            p = compose(inverse(back), (*res["to"], 0))[:2]
            e.map.taken_away(e.poses, t.mid, max(t.size, res.get("size", 0)) / 2 + 0.12)
            for q in res.get("outline", [res["to"]]):
                e.map.laid.append((*compose(inverse(back), (*q, 0))[:2], 0.06))
            entry["to"] = np.round(p, 2).tolist()
        e.find_again()
        e.see()
        e.look_round()
        e.log(f"  something low in the way at {t.mid.round(1)}: {'put aside at ' + str(entry['to']) if res.get('moved') else 'left, ' + str(res.get('why'))}")
        if not res.get("moved"):
            if any(math.hypot(*(t.mid - a[:2])) < 0.3 for a in self.tried) or "nothing loose" in str(res.get("why")):
                self.no.append(t.mid)
            self.tried.append((*t.mid, *stood[:2]))
        return True

    def _gave_up(self, t, entry, why):
        entry["why"] = why
        self.no.append(t.mid)
        self.e.log(f"  something low in the way at {t.mid.round(1)}: left, {why}")
        return True
