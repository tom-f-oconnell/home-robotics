"""Ways over a floor map for a base that drives ahead and turns on the spot, as homebot/nav.py does on a known scene.

The base is its rectangle at 16 headings. It drives forwards only, because the camera can't look back, except for a
short way back out of a dead end."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from floor_map import CELL, FREE

MOVES = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1), (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)]
HEAD = np.array([math.atan2(b, a) for a, b in MOVES])
STEP = 2  # map cells per lattice step


def _mask(body, yaw, grow):
    """The base's outline on the map's cells, as an odd-sized kernel around the point it turns about."""
    r = int(np.ceil((max(abs(body[0]), abs(body[1]), body[2]) + grow) * 1.5 / CELL))
    y, x = np.mgrid[-r: r + 1, -r: r + 1] * CELL
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = c * x + s * y, -s * x + c * y
    return ((u > body[0] - grow) & (u < body[1] + grow) & (np.abs(v) < body[2] + grow)).astype(np.float32)


class Part:
    """A square cut out of a floor map."""

    def __init__(self, f, ix, iy, n):
        self.x0, self.y0, self.n, self.at = f.x0 + ix * CELL, f.y0 + iy * CELL, n, (ix, iy)

    def cut(self, a):
        return a[self.at[1]: self.at[1] + self.n, self.at[0]: self.at[0] + self.n]

    def cell(self, p):
        return np.floor((np.asarray(p)[..., :2] - [self.x0, self.y0]) / CELL).astype(int)

    def centre(self, ix, iy):
        return self.x0 + (np.asarray(ix) + 0.5) * CELL, self.y0 + (np.asarray(iy) + 0.5) * CELL


class Routes:
    def __init__(self, state, fmap, start, body, grow=0.05, back=True):
        """state: FloorMap.state(); start: (x, y, yaw); body: (x0, x1, half width) of the base, m."""
        fmap = self.part(state, fmap)
        self.state = state = fmap.cut(state)
        self.f, self.body, self.start, self.grow = fmap, body, np.asarray(start, float), grow
        bad = (state != FREE).astype(np.float32)
        # the robot stands where it stands: what it covers now can't be taken
        c, s = math.cos(start[2]), math.sin(start[2])
        gx, gy = fmap.centre(*np.meshgrid(np.arange(fmap.n), np.arange(fmap.n)))
        u, v = c * (gx - start[0]) + s * (gy - start[1]), -s * (gx - start[0]) + c * (gy - start[1])
        bad[(u > body[0] - grow) & (u < body[1] + grow) & (np.abs(v) < body[2] + grow)] = 0
        wide = cv2.distanceTransform((bad == 0).astype(np.uint8), cv2.DIST_L2, 5) * CELL
        N = self.N = fmap.n // STEP
        self.ok = np.zeros((16, N, N), bool)
        room = np.zeros((16, N, N), np.float32)
        for h in range(16):
            k = _mask(body, HEAD[h], grow)
            hit = cv2.filter2D(bad, -1, k, borderType=cv2.BORDER_CONSTANT, anchor=(-1, -1))  # correlation: the kernel isn't flipped
            self.ok[h] = (hit < 0.5)[::STEP, ::STEP][:N, :N]
            c, s = math.cos(HEAD[h]), math.sin(HEAD[h])
            mid = np.round(np.array([s, c]) * body[0] / 2 / CELL).astype(int)  # clearance at the base's middle
            room[h] = np.roll(wide, (-mid[0], -mid[1]), (0, 1))[::STEP, ::STEP][:N, :N]
        idx = np.arange(16 * N * N).reshape(16, N, N)
        rows, cols, cost = [], [], []
        tight = 1 + 2.5 * np.clip(0.50 - room, 0, None)  # rather round a narrow place than through it
        for h in range(16):
            a, b = MOVES[h]
            for sign, k in ((1, 1.0), (-1, 4.0)) if back else ((1, 1.0),):
                A, B = self._shift(self.ok[h], sign * a, sign * b)
                T = self._shift(tight[h], sign * a, sign * b)[0]
                I, J = self._shift(idx[h], sign * a, sign * b)
                e = A & B
                rows.append(I[e]), cols.append(J[e]), cost.append(np.full(e.sum(), math.hypot(a, b) * STEP * CELL * k) * T[e])
            for g in ((h + 1) % 16, (h - 1) % 16):
                e = self.ok[h] & self.ok[g]
                rows.append(idx[h][e]), cols.append(idx[g][e]), cost.append(np.full(e.sum(), 0.35 * abs((HEAD[g] - HEAD[h] + math.pi) % (2 * math.pi) - math.pi)))
        n = 16 * N * N
        self.g = coo_matrix((np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsr()
        s0 = self.node(start)
        self.s0 = s0
        self.dist, self.prev = dijkstra(self.g, indices=s0, return_predecessors=True) if s0 is not None else (np.full(n, np.inf), np.full(n, -1))
        self.dist3 = self.dist.reshape(16, N, N)

    @staticmethod
    def part(state, fmap):
        """Only the part of the map that has anything on it: the search grows with its area."""
        iy, ix = np.nonzero(state)
        pad = int(1.2 / CELL)
        x0, y0 = ((max(0, v.min() - pad) // STEP) * STEP for v in (ix, iy))
        return Part(fmap, x0, y0, min(fmap.n - max(x0, y0), max(ix.max() - x0, iy.max() - y0) + pad))

    def _shift(self, A, a, b):
        """A at the near and the far end of a move by (a, b) lattice steps."""
        N = self.N
        ys, xs = slice(max(0, -b), N - max(0, b)), slice(max(0, -a), N - max(0, a))
        yt, xt = slice(max(0, b), N - max(0, -b)), slice(max(0, a), N - max(0, -a))
        return A[ys, xs], A[yt, xt]

    def pose(self, k):
        h, j, i = np.unravel_index(k, (16, self.N, self.N))
        x, y = self.f.centre(i * STEP, j * STEP)
        return np.array([x, y, HEAD[h]])

    def node(self, p):
        """The free lattice pose nearest to p, within a hand's width."""
        h0 = int(np.argmin(np.abs((HEAD - p[2] + math.pi) % (2 * math.pi) - math.pi)))
        i0, j0 = (self.f.cell(p[:2]) / STEP).round().astype(int)
        best = None
        for dh in (0, 1, -1):
            for di in (-1, 0, 1, 2, -2):
                for dj in (-1, 0, 1, 2, -2):
                    h, i, j = (h0 + dh) % 16, i0 + di, j0 + dj
                    if 0 <= i < self.N and 0 <= j < self.N and self.ok[h, j, i]:
                        k = np.ravel_multi_index((h, j, i), (16, self.N, self.N))
                        q = self.pose(k)
                        c = math.hypot(*(q - p)[:2]) + 0.25 * abs((q[2] - p[2] + math.pi) % (2 * math.pi) - math.pi)
                        if best is None or c < best[0]:
                            best = (c, k)
        return best and best[1]

    def way(self, k) -> list:
        """Poses from the start to node k; turns and straight drives in turn."""
        if not np.isfinite(self.dist[k]):
            return None
        ks = [k]
        while ks[-1] != self.s0:
            ks.append(self.prev[ks[-1]])
        return [self.pose(a) for a in ks[::-1]]
