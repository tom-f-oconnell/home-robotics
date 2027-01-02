"""Lays a new map of the home on the old one, so that rooms, zones and things keep their places. A new mapping run has an origin of its own.

    q = match(old, new)          # Grids. (x, y, turn) that takes the new map's places to the old one's, or None if the two don't clearly fit
    g = moved(new, q, old)       # the new map in the old one's frame

Walls are what is compared, since furniture moves. If nothing fits clearly, or two ways fit about as well, the answer is None: then the robot mustn't drive
until the person has looked at the zones, because a stair zone in the wrong place is worse than none.
"""

from __future__ import annotations

import numpy as np

from .maps import FLOOR, UNSEEN, WALL, Grid

NEAR = 0.075  # m: a wall this close to the old one counts as the same
ENOUGH = 0.75  # of the walls
CLEARLY = 0.05  # better than the next best way to lay it, one that is really different, and that one leaves out at least twice as much


def _points(g: Grid, what):
    iy, ix = np.nonzero(g.a == what)
    return np.c_[g.x0 + (ix + 0.5) * g.cell, g.y0 + (iy + 0.5) * g.cell]


def _turn(p, a):
    c, s = np.cos(a), np.sin(a)
    return p @ np.array([[c, s], [-s, c]])


def _raster(p, lo, n, cell, weight=1.0):
    a = np.zeros((n, n), np.float32)
    k = np.floor((p - lo) / cell).astype(int)
    k = k[((k >= 0) & (k < n)).all(1)]
    a[k[:, 1], k[:, 0]] = weight
    return a


def fit(near_old, near_new, old, new, q):
    """Share of the walls of either map that lie on the other's, counting only where both have been seen: (share, m2 of common floor)."""
    from scipy.ndimage import map_coordinates

    def look(field, g, p):
        return map_coordinates(field, [(p[:, 1] - g.y0) / g.cell - 0.5, (p[:, 0] - g.x0) / g.cell - 0.5], order=0, mode="constant", cval=-1)

    x, y, a = q
    there = _turn(new["walls"], a) + [x, y]
    back = _turn(old["walls"] - [x, y], -a)
    d1, d2 = look(near_old, old["grid"], there), look(near_new, new["grid"], back)
    s1, s2 = d1[d1 >= 0] <= NEAR, d2[d2 >= 0] <= NEAR
    floor = _turn(new["floor"], a) + [x, y]
    common = (look((old["grid"].a == FLOOR).astype(float), old["grid"], floor) > 0.5).mean() if len(floor) else 0.0
    return (min(s1.mean(), s2.mean()) if len(s1) > 20 and len(s2) > 20 else 0.0), common


def match(old: Grid, new: Grid, coarse=0.10):
    from scipy.ndimage import distance_transform_edt

    a, b = ({"grid": g, "walls": _points(g, WALL), "floor": _points(g, FLOOR)} for g in (old, new))
    if min(len(a["walls"]), len(b["walls"])) < 40:
        return None
    near = [np.where(distance_transform_edt(g.a == UNSEEN) * g.cell > 0.5, -1, distance_transform_edt(g.a != WALL) * g.cell) for g in (old, new)]
    size = max(np.ptp(a["walls"], 0).max(), np.ptp(b["walls"], 0).max()) + 1.0
    n = int(2 ** np.ceil(np.log2(2 * 1.45 * size / coarse)))
    lo = a["walls"].mean(0) - n * coarse / 2
    F = np.zeros((n, n), np.float32)
    F += _raster(a["walls"], lo, n, coarse)
    from scipy.ndimage import gaussian_filter

    F = gaussian_filter(F, 0.8)
    F -= 0.25 * _raster(a["floor"], lo, n, coarse)  # a wall across open floor speaks against it
    FF = np.conj(np.fft.rfft2(F))
    mid, tries = b["walls"].mean(0), []
    for t in np.radians(np.arange(0, 360, 2.0)):
        p = _turn(b["walls"] - mid, t) + lo + n * coarse / 2
        c = np.fft.irfft2(np.conj(np.fft.rfft2(_raster(p, lo, n, coarse)) * FF), s=(n, n))
        for _ in range(2):
            j, i = np.unravel_index(c.argmax(), c.shape)
            tries.append((float(c[j, i]), (i if i < n / 2 else i - n) * coarse, (j if j < n / 2 else j - n) * coarse, t))
            c[max(0, j - 5): j + 6, max(0, i - 5): i + 6] = -1e9
    tries.sort(reverse=True)
    found = []
    for _, dx, dy, t in tries[:24]:
        q = np.array([*(a["walls"].mean(0) + [dx, dy] - _turn(mid[None], t)[0]), t])
        q, s = _closer(a, b, near, q)
        found.append((s, q))
    found.sort(key=lambda f: -f[0])
    s, q = found[0]
    other = max((f[0] for f in found if np.hypot(*(_at(f[1], mid) - _at(q, mid))) > 0.4 or abs((f[1][2] - q[2] + np.pi) % (2 * np.pi) - np.pi) > 0.2), default=0.0)
    _, common = fit(near[0], near[1], a, b, q)
    if s < ENOUGH or s - other < CLEARLY or 1 - other < 2 * (1 - s) or common < 0.4:
        return None
    return float(q[0]), float(q[1]), float((q[2] + np.pi) % (2 * np.pi) - np.pi)


def _at(q, p):
    return _turn(np.asarray(p)[None], q[2])[0] + q[:2]


def _closer(a, b, near, q):
    """Small steps to where the walls fit best."""
    from scipy.ndimage import map_coordinates

    P, g, mid = b["walls"][:: max(1, len(b["walls"]) // 1500)], a["grid"], b["walls"].mean(0)
    D = np.minimum(np.where(near[0] < 0, 0.3, near[0]), 0.3)

    def cost(c, t):
        p = _turn(P - mid, t) + c
        return map_coordinates(D, [(p[:, 1] - g.y0) / g.cell - 0.5, (p[:, 0] - g.x0) / g.cell - 0.5], order=1, mode="constant", cval=0.3).mean()

    c, t = _at(q, mid), q[2]
    best, step, turn = cost(c, t), 0.08, np.radians(1.2)
    while step > 0.004:
        better = False
        for dx, dy, dt in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            v = cost(c + [dx * step, dy * step], t + dt * turn)
            if v < best - 1e-6:
                c, t, best, better = c + [dx * step, dy * step], t + dt * turn, v, True
        if not better:
            step, turn = step / 2, turn / 2
    q = np.array([*(c - _turn(mid[None], t)[0]), t])
    return q, fit(near[0], near[1], a, b, q)[0]


def moved(new: Grid, q, old: Grid | None = None) -> Grid:
    """The new map in the old one's frame, on squares that line up with the old one's."""
    x, y, t = q
    h, w = new.a.shape
    box = _turn(np.array([[0, 0], [w, 0], [0, h], [w, h]], float) * new.cell + [new.x0, new.y0], t) + [x, y]
    lo, hi = box.min(0), box.max(0)
    if old is not None:
        lo = np.array([old.x0, old.y0]) + np.floor((lo - [old.x0, old.y0]) / new.cell) * new.cell
    nw, nh = np.ceil((hi - lo) / new.cell).astype(int)
    g = Grid(float(lo[0]), float(lo[1]), np.zeros((nh, nw), np.uint8), new.cell)
    gx, gy = g.centres()
    p = _turn(np.c_[gx.ravel(), gy.ravel()] - [x, y], -t)
    k = np.floor((p - [new.x0, new.y0]) / new.cell).astype(int)
    ok = ((k >= 0) & (k < [w, h])).all(1)
    out = np.zeros(len(k), np.uint8)
    out[ok] = new.a[k[ok, 1], k[ok, 0]]
    g.a = out.reshape(nh, nw)
    return g
