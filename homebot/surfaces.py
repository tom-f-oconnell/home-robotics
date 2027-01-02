"""Which strokes of a duster or a cloth cover a flat top that has things standing on it.

Plain geometry, no simulator. Used for dusting and free for any chore that wipes a table, shelf
or counter.

    top = Top("shelf_2", center, half, yaw, ceiling=0.30, closed=("back", "left", "right"))
    things = [Thing("vase-1", (x, y), (hx, hy), yaw, height)]        # world, as the map has them
    cover = Cover(top, things)                                       # 1 cm cells
    for s in cover.strokes(tool, window=(x0, x1)): ...               # best first; nothing is ticked off yet
    cover.tick(s)                                                    # call it once the stroke was really done
    cover.share(), cover.blocked_by()                                # so far, and what stands in the way (m2)

A top's own frame: origin in its middle, x to the right as seen by someone standing in front of it, y away
from them. `yaw` turns that frame into the world. So its front edge is at y = -half[1].

The tool reaches over the top from the front. Its head lies on the top and rises towards the hand, so
further back it passes over low things. Lengths along the tool count from the middle of its head, back towards the hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


BACK = 0.010  # m more room to the back of a shelf: a tip pressed against it turns the tool in the hand


@dataclass
class Top:
    name: str
    center: tuple  # on the top's face, world
    half: tuple  # (along the front, front to back)
    yaw: float = 0.0
    ceiling: float | None = None  # free height up to the board above, None if open
    closed: tuple = ()  # sides with a wall or panel: "back", "left", "right"
    holes: tuple = ()  # cut-outs (a sink): ((x, y), (half x, half y)) in the top's own frame

    def local(self, p):
        d, c, s = np.asarray(p, float)[..., :2] - self.center[:2], math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)

    def world(self, p):
        p, c, s = np.asarray(p, float), math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([self.center[0] + c * p[..., 0] - s * p[..., 1], self.center[1] + s * p[..., 0] + c * p[..., 1]], -1)


@dataclass
class Thing:
    """Something standing on a top: its outline as a rectangle, and its height above the top.
    `low`: free height under it (a TV's screen above its foot); list such a thing as two Things with one name."""

    name: str
    xy: tuple
    half: tuple
    yaw: float = 0.0
    height: float = 9.0
    low: float = 0.0
    room: float = 0.0  # m to keep off it beyond what the tool keeps off everything (light things slide or tip at a brush)


@dataclass
class Tool:
    """The head's rectangle, and the parts that must not touch anything: (distance behind the
    head's middle, half width, height of its middle above the top, half thickness)."""

    half: tuple = (0.028, 0.085)  # half width and half length of what touches the top
    parts: tuple = ()
    soft: tuple = (0, 0.0)  # the first n parts are wrapped in something this thick that gives, but hangs down when the tool is lifted
    angles: tuple = tuple(np.radians([0, 20, -20, 40, -40]))  # which way it may point: 0 = straight in
    room: float = 0.006  # m kept between the parts and everything
    overhang: float = 0.02  # m the head's middle may pass an open edge
    front: float | None = None  # the same for the front edge, where a long head may lie half over it (default: overhang)


@dataclass
class Stroke:
    angle: float  # the tool points to (-sin, cos) of this in the top's frame
    a: tuple  # middle of the head at the start and the end, the top's frame
    b: tuple
    gain: float = 0.0  # m2 that nothing had covered yet
    mask: np.ndarray = field(default=None, repr=False)

    @property
    def length(self):
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])


def _gap(P, half):
    """Distance of points (..., 2) from a rectangle about the origin."""
    return np.hypot(*np.moveaxis(np.maximum(np.abs(P) - np.asarray(half), 0), -1, 0))


class Cover:
    def __init__(self, top: Top, things=(), size: float = 0.01, step: float = 0.02):
        self.top, self.things, self.size, self.step = top, list(things), size, step
        hx, hy = top.half
        self.nx, self.ny = max(1, round(2 * hx / size)), max(1, round(2 * hy / size))
        gx, gy = np.meshgrid((np.arange(self.nx) + 0.5) * 2 * hx / self.nx - hx, (np.arange(self.ny) + 0.5) * 2 * hy / self.ny - hy, indexing="ij")
        self.cells = np.stack([gx.ravel(), gy.ravel()], -1)
        self.area = 4 * hx * hy / len(self.cells)
        self.under = np.full(len(self.cells), -1)  # which thing stands on a cell
        self._at = [(top.local(t.xy), t.yaw - top.yaw, t) for t in self.things]
        for k, (c, yaw, t) in enumerate(self._at):
            if t.low <= 0.005:
                self.under[np.all(np.abs(self._into(self.cells, c, yaw)) <= t.half, 1)] = k
        self.free = self.under < 0
        for c, h in top.holes:
            self.free &= ~np.all(np.abs(self.cells - c) <= h, 1)
        self.done = np.zeros(len(self.cells), bool)
        self._ok = {}

    @staticmethod
    def _into(P, c, yaw):
        d, cs, sn = P - c, math.cos(yaw), math.sin(yaw)
        return np.stack([cs * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + cs * d[..., 1]], -1)

    # ------------------------------------------------------------ where the tool fits
    def fits(self, tool: Tool, angle: float, P, lift: float = 0.0) -> np.ndarray:
        """For positions P (n, 2) of the head's middle: whether none of the tool's parts meets a thing, a side
        panel or the board above. lift: how much higher than when it wipes."""
        P, top = np.asarray(P, float), self.top
        ok = np.ones(len(P), bool)
        back = np.array([math.sin(angle), -math.cos(angle)])
        hx, hy = top.half
        for n, (s, r, h, t) in enumerate(tool.parts):
            q, h = P + s * back, h + lift
            if lift > 0 and n < tool.soft[0]:
                t = tool.soft[1]
            over = q[:, 1] > -hy - 0.01  # this part is over the top, or in the compartment
            if top.ceiling is not None and h + t > top.ceiling - tool.room:
                ok &= ~(q[:, 1] > -hy - r - 0.02)
            if "left" in top.closed:
                ok &= ~(over & (q[:, 0] - r < -hx + tool.room))
            if "right" in top.closed:
                ok &= ~(over & (q[:, 0] + r > hx - tool.room))
            if "back" in top.closed:
                ok &= q[:, 1] + r < hy - tool.room - BACK * (top.ceiling is not None)
            for c, yaw, th in self._at:
                if h - t < th.height + tool.room and h + t > th.low - tool.room:
                    ok &= _gap(self._into(q, c, yaw), th.half) > r + tool.room + th.room
        return ok

    def _grid(self, tool, angle):
        """Positions of the head's middle on a grid, and where it fits."""
        key = (id(tool), round(angle, 4))
        if key not in self._ok:
            hx, hy = self.top.half
            ex = 0.0 if "left" in self.top.closed else tool.overhang
            xs = np.arange(-hx - ex, hx + ex + 1e-6, self.step)
            ys = np.arange(-hy - (tool.overhang if tool.front is None else tool.front), hy + (0.0 if "back" in self.top.closed else tool.overhang) + 1e-6, self.step)
            G = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)
            ok = self.fits(tool, angle, G.reshape(-1, 2)).reshape(G.shape[:2])
            if self.top.ceiling is not None:  # it can only come in along its own line, a little raised
                ok &= self._way_in(tool, angle, G.reshape(-1, 2)).reshape(ok.shape)
            self._ok[key] = xs, ys, ok
        return self._ok[key]

    RAISED = 0.045  # m the head is above the top while it goes in and out

    def _way_in(self, tool, angle, P):
        back = np.array([math.sin(angle), -math.cos(angle)])
        ok = np.ones(len(P), bool)
        for s in np.arange(0, 2 * self.top.half[1] / math.cos(angle) + 0.1, 0.03):
            q = P + s * back
            inside = q[:, 1] > -self.top.half[1] - 0.10
            ok &= self.fits(tool, angle, q, self.RAISED) | ~inside
        return ok

    def swept(self, tool, angle, a, b) -> np.ndarray:
        """Cells the head passes over between a and b."""
        cs, sn = math.cos(angle), math.sin(angle)
        R = np.array([[cs, sn], [-sn, cs]])  # into the head's frame: across, along
        u, d = (self.cells - a) @ R.T, R @ (np.subtract(b, a))
        lo, hi = np.zeros(len(u)), np.ones(len(u))
        for k in (0, 1):
            h = tool.half[k]
            if abs(d[k]) < 1e-9:
                lo = np.where(np.abs(u[:, k]) < h, lo, 2.0)
            else:
                t = np.stack([(u[:, k] - h) / d[k], (u[:, k] + h) / d[k]])
                lo, hi = np.maximum(lo, t.min(0)), np.minimum(hi, t.max(0))
        return (lo <= hi) & self.free

    # ------------------------------------------------------------ strokes
    def strokes(self, tool: Tool, window=None, skip=None, reach=None, lift_cost: float = 0.004, least: float = 0.0006, only=None):
        """Strokes, best first, as a generator: after each one say what became of it by send(True) (done or as good as) or
        send(False) (can't be done: try others). window: (x0, x1) the head's middle has to stay in, the top's frame.
        reach(angle, points) -> mask of positions the hand could hold, for ruling out most at once.
        least: m2 of new surface a stroke has to bring. only: cells that matter."""
        left = self.free & ~self.done
        if only is not None:
            left = left & only
        cands = []
        for ang in tool.angles:
            xs, ys, ok = self._grid(tool, ang)
            if window is not None:
                ok = ok & ((xs >= window[0] - 1e-6) & (xs <= window[1] + 1e-6))[:, None]
            if reach is not None:
                G = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)
                ok = ok & reach(ang, G.reshape(-1, 2)).reshape(ok.shape)
            for j in range(len(ys)):  # from side to side
                cands += [(ang, (xs[i0], ys[j]), (xs[i1], ys[j])) for i0, i1 in _runs(ok[:, j])]
            for i in range(len(xs)):  # in and out
                cands += [(ang, (xs[i], ys[j1]), (xs[i], ys[j0])) for j0, j1 in _runs(ok[i])]
        if not cands:
            return
        masks = np.array([self.swept(tool, *c) for c in cands])
        cost = np.array([0.02 * math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1]) for c in cands]) + lift_cost
        alive = np.ones(len(cands), bool)
        while True:
            gain = (masks & left).sum(1) * self.area
            score = np.where(alive & (gain >= least), gain / cost, 0.0)
            k = int(score.argmax())
            if score[k] <= 0:
                return
            ang, a, b = cands[k]
            a, b = self._trim(tool, ang, a, b, left)
            went = yield Stroke(float(ang), a, b, float(gain[k]), self.swept(tool, ang, a, b))
            alive[k] = False
            if went or went is None:
                left = left & ~masks[k]

    def _trim(self, tool, ang, a, b, left):
        """Leave out the ends of a stroke that bring nothing new."""
        a, b = np.array(a, float), np.array(b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            return tuple(a), tuple(b)
        u = (b - a) / L
        need = self.swept(tool, ang, a, b) & left
        lo, hi = 0.0, L
        while hi - lo > self.step and not (need & ~self.swept(tool, ang, a + u * (lo + self.step), a + u * hi)).any():
            lo += self.step
        while hi - lo > self.step and not (need & ~self.swept(tool, ang, a + u * lo, a + u * (hi - self.step))).any():
            hi -= self.step
        return tuple(map(float, a + u * lo)), tuple(map(float, a + u * hi))

    # ------------------------------------------------------------ from one stroke to the next
    def ways(self, tool: Tool, lift: float, reach=None) -> "Ways":
        """Where the head can go between strokes, raised by `lift`, without going over anything tall."""
        return Ways(self, tool, lift, reach)

    # ------------------------------------------------------------ the tally
    def tick(self, stroke: Stroke):
        self.done |= stroke.mask

    def press(self, outline, done=None) -> np.ndarray:
        """Tick off what lies under a pad that presses right now: its outline as a convex polygon, world (n, 2 or 3).
        Call it every few mm of a stroke, and only while the pad presses. Returns those cells."""
        P = self.top.local(np.asarray(outline, float)[:, :2])
        box = np.flatnonzero(np.all((self.cells >= P.min(0)) & (self.cells <= P.max(0)), 1))
        Q, E = self.cells[box], np.roll(P, -1, 0) - P
        side = E[:, 0] * (Q[:, None, 1] - P[:, 1]) - E[:, 1] * (Q[:, None, 0] - P[:, 0])
        hit = box[np.all(side >= 0, 1) | np.all(side <= 0, 1)]
        hit = hit[self.free[hit]]
        (self.done if done is None else done)[hit] = True
        return hit

    def share(self, done=None, all_of_it: bool = False) -> float:
        """Share of the free surface that is done; all_of_it: of the whole top, things included."""
        done = self.done if done is None else done
        n = len(self.free) if all_of_it else max(int(self.free.sum()), 1)
        return float((done & (self.free | all_of_it)).sum() / n)

    def blocked_by(self, done=None) -> dict:
        """{thing: m2}: what it stands on, and the cells left undone that are nearest to it (within 12 cm)."""
        done = self.done if done is None else done
        out = {t.name: 0.0 for t in self.things}
        for k, t in enumerate(self.things):
            out[t.name] += float((self.under == k).sum() * self.area)
        rest = np.flatnonzero(self.free & ~done)
        if len(rest) and self._at:
            G = np.stack([_gap(self._into(self.cells[rest], c, yaw), t.half) for c, yaw, t in self._at])
            k = G.argmin(0)
            for i, t in enumerate(self.things):
                out[t.name] += float(((k == i) & (G.min(0) < 0.12)).sum() * self.area)
        return {k: round(v, 4) for k, v in out.items() if v > 0}


class Ways:
    """Routes for the raised head among the things on a top: sideways, in and out, diagonally, and turning on the spot."""

    TURN = 0.20  # m of travel that a radian of turning counts as

    def __init__(self, cover, tool, lift, reach=None, step=0.02):
        import scipy.sparse as sp

        top, hx, hy = cover.top, *cover.top.half
        self.angles = sorted(tool.angles)
        front = tool.overhang if tool.front is None else tool.front
        self.xs, self.ys = np.arange(-hx - tool.overhang, hx + tool.overhang + 1e-6, step), np.arange(-hy - front, hy + tool.overhang + 1e-6, step)
        G = np.stack(np.meshgrid(self.xs, self.ys, indexing="ij"), -1).reshape(-1, 2)
        self.n = (len(self.angles), len(self.xs), len(self.ys))
        ok = np.array([cover.fits(tool, a, G, lift) & (reach(a, G) if reach is not None else True) for a in self.angles]).reshape(self.n)
        self.ok, idx = ok, np.arange(ok.size).reshape(self.n)
        rows, cols, w = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = idx[:, : self.n[1] - di, max(0, -dj): self.n[2] - max(0, dj)]
            b = idx[:, di:, max(0, dj): self.n[2] - max(0, -dj)]
            m = ok.ravel()[a] & ok.ravel()[b]
            rows.append(a[m]), cols.append(b[m]), w.append(np.full(m.sum(), step * math.hypot(di, dj)))
        for k in range(self.n[0] - 1):  # half way round it must fit too
            turn = self.angles[k + 1] - self.angles[k]
            m = ok[k] & ok[k + 1] & cover.fits(tool, self.angles[k] + turn / 2, G, lift).reshape(self.n[1:])
            rows.append(idx[k][m]), cols.append(idx[k + 1][m]), w.append(np.full(m.sum(), self.TURN * turn))
        self.graph = sp.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(ok.size, ok.size))

    def node(self, angle, p):
        """The nearest free place (within 3 cm), or None."""
        k = int(np.argmin(np.abs(np.array(self.angles) - angle)))
        d = np.hypot(self.xs[:, None] - p[0], self.ys[None] - p[1]) + 9 * ~self.ok[k]
        j = int(d.argmin())
        return k * d.size + j if d.ravel()[j] < 0.03 else None

    def start(self, angle, p):
        """Work out the ways from here. Then far() and way()."""
        from scipy.sparse.csgraph import dijkstra

        a = self.node(angle, p)
        self.dist, self.pred = (None, None) if a is None else dijkstra(self.graph, directed=False, indices=a, return_predecessors=True)

    def far(self, angle, p) -> float:
        b = self.node(angle, p) if self.dist is not None else None
        return float("inf") if b is None else float(self.dist[b])

    def way(self, angle, p):
        """[(angle, (x, y))] to there, corners only, or None."""
        b = self.node(angle, p) if self.dist is not None else None
        if b is None or not np.isfinite(self.dist[b]):
            return None
        path = [b]
        while self.pred[path[-1]] >= 0:
            path.append(int(self.pred[path[-1]]))
        K = np.array(np.unravel_index(path[::-1], self.n)).T
        keep = [0] + [i for i in range(1, len(K) - 1) if (K[i + 1] - K[i] != K[i] - K[i - 1]).any()] + [len(K) - 1]
        return [(float(self.angles[k]), (float(self.xs[i]), float(self.ys[j]))) for k, i, j in K[keep]]

    def edge(self, angle, p):
        """The way in to p from the nearest place at the front edge, or None."""
        self.start(angle, p)
        if self.dist is None:
            return None
        front = np.zeros(self.n, bool)
        front[:, :, 0] = True
        k = np.flatnonzero(front.ravel() & np.isfinite(self.dist))
        if not len(k):
            return None
        a, i, j = np.unravel_index(k[np.argmin(self.dist[k])], self.n)
        return self.way(float(self.angles[a]), (float(self.xs[i]), float(self.ys[j])))[::-1]


def _runs(ok):
    """(first, last) of every stretch of True."""
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))
