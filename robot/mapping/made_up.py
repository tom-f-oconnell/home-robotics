"""Made-up floor plans with known rooms, to test what works on maps: rooms of a house off a hallway or off each other, with doors, wide openings, furniture and
a mapping robot's typical errors.

    free, walls, true, doors = plan(seed)      # grids of 5 cm, rows are y; true: 0 or the room's number

Simpler than real homes: all walls are square to each other. Downloaded furnished houses are in sim/houses.
"""

from __future__ import annotations

import numpy as np

CELL = 0.05


def _parts(rng, x0, y0, x1, y1, out):
    """Cuts a rectangle into rooms of sensible sizes."""
    w, h = x1 - x0, y1 - y0
    if w * h < 12 or (w * h < 22 and rng.random() < 0.6) or max(w, h) < 3.6:
        out.append((x0, y0, x1, y1))
        return
    small = rng.random() < 0.35  # a bathroom or closet beside a larger room
    f = rng.uniform(0.3, 0.38) if small else rng.uniform(0.42, 0.58)
    if w > h:
        c = x0 + np.clip(f * w, 1.5, w - 1.5)
        _parts(rng, x0, y0, c, y1, out), _parts(rng, c, y0, x1, y1, out)
    else:
        c = y0 + np.clip(f * h, 1.5, h - 1.5)
        _parts(rng, x0, y0, x1, c, out), _parts(rng, x0, c, x1, y1, out)


def plan(seed, noise=True):
    rng = np.random.default_rng(seed)
    W, H = rng.uniform(7.5, 13), rng.uniform(6.5, 10)
    rects = []
    if rng.random() < 0.7:  # a hallway across the house
        d, y = rng.uniform(0.95, 1.5), rng.uniform(0.38, 0.55) * H
        rects.append((0, y, W, y + d))
        _parts(rng, 0, 0, W, y, rects), _parts(rng, 0, y + d, W, H, rects)
    else:
        _parts(rng, 0, 0, W, H, rects)
    pad, t = 1.0, 0.06
    n = lambda v: int(round((v + pad) / CELL))  # noqa: E731
    true = np.zeros((n(H + pad), n(W + pad)), int)
    for k, (a, b, c, d) in enumerate(rects):
        true[n(b + t):n(d - t), n(a + t):n(c - t)] = k + 1
    walls, doors, joined = true == 0, [], list(range(len(rects)))
    gaps = np.zeros_like(walls)

    def top(i):
        while joined[i] != i:
            i = joined[i]
        return i

    pairs = [(i, j) for i in range(len(rects)) for j in range(i)]
    linked = list(range(len(rects)))

    def link(i):
        while linked[i] != i:
            i = linked[i]
        return i

    for i, j in sorted(pairs, key=lambda p: (p[1] != 0 or rects[0][2] < W - 0.01, rng.random())):
        if link(i) == link(j) and rng.random() > 0.12:
            continue
        a, b = rects[i], rects[j]
        for ax in (0, 1):
            o = 1 - ax
            lo, hi = max(a[o], b[o]) + 0.15, min(a[o + 2], b[o + 2]) - 0.15
            line = next((v for v in (a[ax], a[ax + 2]) if min(abs(v - b[ax]), abs(v - b[ax + 2])) < 1e-6), None)
            if line is None or hi - lo < 0.9:
                continue
            kind = rng.random()
            wide = rng.uniform(0.74, 0.9) if kind < 0.8 or hi - lo < 2.2 else rng.uniform(1.6, min(hi - lo, 3.0))
            at = rng.uniform(lo, hi - wide)
            s = [slice(n(at), n(at + wide)), slice(n(line - t) - 1, n(line + t) + 1)]
            s = tuple(s if ax == 0 else s[::-1])
            gaps[s] = True
            linked[link(i)] = link(j)
            if wide > 1.5:
                joined[top(i)] = top(j)
            else:
                doors.append((line, at, at + wide, ax))
            break
    walls &= ~gaps
    for k in range(len(rects)):
        true[true == k + 1] = top(k) + 1
    free = true > 0
    free |= gaps
    for a, b, c, d in rects:  # furniture along the walls, some of it up to the ceiling
        for _ in range(int((c - a) * (d - b) / 3.5)):
            l, q = rng.uniform(0.5, 2.0), rng.uniform(0.35, 0.95)
            l, q = (l, q) if rng.random() < 0.5 else (q, l)
            if c - a < l + 1.2 or d - b < q + 1.2:
                continue
            x = rng.choice([a + t, c - t - l]) if rng.random() < 0.5 else rng.uniform(a + t, c - t - l)
            y = rng.choice([b + t, d - t - q]) if rng.random() < 0.8 else rng.uniform(b + t, d - t - q)
            s = (slice(n(y), n(y + q)), slice(n(x), n(x + l)))
            if gaps[max(0, s[0].start - 14):s[0].stop + 14, max(0, s[1].start - 14):s[1].stop + 14].any():
                continue
            free[s] = False
            if rng.random() < 0.15:
                walls[s] = True
    if noise:
        from scipy import ndimage as nd

        edge = nd.binary_dilation(walls) & ~walls
        walls |= edge & (rng.random(walls.shape) < 0.12)  # walls come out rough
        walls |= rng.random(walls.shape) < 0.0008  # a stray reading now and then
        free &= ~walls & (rng.random(walls.shape) > 0.003)
    lab = np.zeros_like(true)
    for k, v in enumerate(np.unique(true[true > 0])):
        lab[true == v] = k + 1
    return free, walls & ~free, lab * free, doors


def score(of, true, enough=0.8):
    """(rooms found right, true rooms): right if the two share this much of their common area."""
    ok = 0
    for k in np.unique(true[true > 0]):
        t = true == k
        q = np.bincount(of[t])
        q[0] = 0
        j = int(q.argmax())
        ok += j > 0 and (t & (of == j)).sum() / (t | ((of == j) & (true > 0))).sum() >= enough
    return ok, len(np.unique(true[true > 0]))
