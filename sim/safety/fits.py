"""Where the base still gets through: doors, halls and narrow kitchens, for the base with and without its cover and rear axle.

Seen from above, with the real base's moves only: straight ahead or back, and turning on the spot round the middle of the
front wheels. Arms folded inside the outline. Widths are the smallest that work with MARGIN to spare on each side.

    python sim/safety/fits.py      # under a minute
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
import variants as v  # noqa: E402

CELL, MARGIN = 0.02, 0.02  # m
SWEEP = 0.0975  # a caster's


def casters(x, y, r=SWEEP):
    return [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, math.pi, 9)]


# left half, front to back; casters turned any way, which is wider than while driving straight (55 cm)
BARE = [(0.069, 0.276), *casters(-0.4625, 0.2125), (-0.583, 0.276)]
AXLE = [(0.069, 0.276), *casters(-0.5714, 0.1765), (-0.583, 0.276)]
SHAPES = {"bare, stock casters": BARE, "bare, rear axle": AXLE, "cover, stock casters": list(v.COVER_OUTLINE),
          "cover, rear axle": list(v.COVER_OUTLINE_AXLE)}
DIRS = sorted({(a // math.gcd(a, b), b // math.gcd(a, b)) for a in range(-3, 4) for b in range(-3, 4) if a or b}, key=lambda p: math.atan2(p[1], p[0]))


def hull(half):
    from scipy.spatial import ConvexHull

    p = np.array([(x, s * y) for x, y in half for s in (1, -1)])
    return p[ConvexHull(p).vertices]


def mask(poly, yaw):
    """Cells the outline (grown by MARGIN) covers around the turning point."""
    c, s = math.cos(yaw), math.sin(yaw)
    p = poly @ np.array([[c, s], [-s, c]])
    n = int(1.0 / CELL)
    g = np.arange(-n, n + 1) * CELL
    X, Y = np.meshgrid(g, g, indexing="ij")
    inside = np.ones_like(X, bool)
    for a, b in zip(p, np.roll(p, -1, 0)):
        e = (b - a) / np.hypot(*(b - a))
        inside &= (e[0] * (Y - a[1]) - e[1] * (X - a[0])) > -MARGIN
    return inside


class Base:
    def __init__(self, half):
        self.poly = hull(half)
        self.yaws = [math.atan2(b, a) for a, b in DIRS]
        self.between = []
        for k, y in enumerate(self.yaws):  # the headings passed on the way to the next one
            nxt = self.yaws[(k + 1) % len(DIRS)] + (2 * math.pi if k + 1 == len(DIRS) else 0)
            self.between.append([mask(self.poly, t) for t in np.arange(y, nxt, math.radians(3))])

    def gets(self, wall, start, goal):
        """wall: boolean map. start, goal: functions (X, Y, yaw) -> cells that count."""
        from scipy.signal import fftconvolve

        near = lambda m: fftconvolve(wall, m[::-1, ::-1], mode="same") > 0.5  # noqa: E731
        hit = [[near(m) for m in ms] for ms in self.between]
        free = [~h[0] for h in hit]
        n, size = wall.size, wall.shape
        idx = np.arange(n).reshape(size)
        rows, cols = [], []
        for k, (a, b) in enumerate(DIRS):
            turn = free[k] & free[(k + 1) % len(DIRS)] & ~np.any(hit[k], 0)
            rows.append(k * n + idx[turn])
            cols.append((k + 1) % len(DIRS) * n + idx[turn])
            src = idx[max(0, -a):size[0] - max(0, a), max(0, -b):size[1] - max(0, b)]
            dst = idx[max(0, a):size[0] + min(0, a), max(0, b):size[1] + min(0, b)]
            f = free[k].ravel()
            ok = f[src] & f[dst]
            rows.append(k * n + src[ok])
            cols.append(k * n + dst[ok])
        r, c = np.concatenate(rows), np.concatenate(cols)
        _, lab = connected_components(coo_matrix((np.ones(len(r), bool), (r, c)), shape=(n * len(DIRS),) * 2), directed=False)
        X, Y = np.meshgrid(np.arange(size[0]) * CELL, np.arange(size[1]) * CELL, indexing="ij")
        here = lambda f: {int(x) for k, y in enumerate(self.yaws) for x in np.unique(lab[k * n:(k + 1) * n].reshape(size)[free[k] & f(X, Y, y)])}  # noqa: E731
        return bool(here(start) & here(goal))


def same(yaw, to):
    return abs((yaw - to + math.pi) % (2 * math.pi) - math.pi) < 1e-6


def door_off_hall(hall, door):
    """A hall along x, and a 12 cm thick wall on its upper side with a door into a big room. Starts along the hall."""
    w = np.zeros((int(3.2 / CELL), int((0.1 + hall + 0.12 + 1.9) / CELL)), bool)
    y = lambda m: int(round((0.1 + m) / CELL))  # noqa: E731
    w[:, :y(0)] = True
    w[:, y(hall):y(hall + 0.12)] = True
    a = int(round((1.6 - door / 2) / CELL))
    w[a:a + int(round(door / CELL)), y(hall):y(hall + 0.12)] = False
    start = lambda X, Y, yaw: (X < 0.9) & (Y < 0.1 + hall) & (same(yaw, 0) or same(yaw, math.pi))  # noqa: E731
    goal = lambda X, Y, yaw: Y > 0.1 + hall + 0.12 + 1.0  # noqa: E731
    return w, start, goal


def aisle(width):
    """Between two rows of cupboards: from driving along it to facing one of them."""
    w = np.zeros((int(3.0 / CELL), int((0.2 + width) / CELL)), bool)
    w[:, :int(0.1 / CELL)] = True
    w[:, int(round((0.1 + width) / CELL)):] = True
    start = lambda X, Y, yaw: (X > 1.0) & (X < 2.0) & same(yaw, 0)  # noqa: E731
    goal = lambda X, Y, yaw: (X > 1.0) & (X < 2.0) & same(yaw, math.pi / 2)  # noqa: E731
    return w, start, goal


def smallest(base, make, lo, hi):
    if not base.gets(*make(hi)):
        return None
    while hi - lo > CELL * 1.01:
        mid = lo + round((hi - lo) / 2 / CELL) * CELL
        lo, hi = (lo, mid) if base.gets(*make(mid)) else (mid, hi)
    return hi


def main(shapes=None):
    print(f"{'cm':24}{'length':>8}{'width':>7}{'circle':>8}{'door,':>9}{'door off a hall of':>28}{'aisle to':>11}")
    print(f"{'':39}{'':8}{'straight':>9}" + "".join(f"{h:>9}" for h in (91, 107, 122)) + f"{'face it':>12}")
    for name, half in (shapes or SHAPES).items():
        b = Base(half)
        lo, hi = b.poly.min(0), b.poly.max(0)
        wide = hi[1] - lo[1]
        row = [smallest(b, lambda d, h=h: door_off_hall(h, d), 0.50, 1.30) for h in (0.92, 1.08, 1.22)]
        row.append(smallest(b, aisle, 0.60, 1.80))
        print(f"{name:24}{100 * (hi[0] - lo[0]):8.0f}{100 * wide:7.0f}{200 * np.hypot(*b.poly.T).max():8.0f}{100 * (wide + 2 * MARGIN):9.0f}"
              + "".join(f"{100 * r:9.0f}" if r else "     none" for r in row[:3]) + f"{100 * row[3]:12.0f}", flush=True)


if __name__ == "__main__":
    main()
