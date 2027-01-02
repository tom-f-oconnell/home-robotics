"""Splits a floor map into rooms at its doorways.

    of = split(free, walls)      # bool grids, rows are y: each free cell's room, 1, 2, ..., largest first, and 0 elsewhere

A doorway is where the walls come closer together than GAP, and clearly closer than in the rooms on both sides. Rooms grow from their widest places
outwards, and where two meet, the width there decides: they are one room if it is wider than GAP, or nearly as wide as the narrower of the two. So a
long narrow hallway stays in one piece, though it is hardly wider than a door. Only walls count (and other things up to the ceiling), so that tables and
sofas don't make rooms. An opening wider than GAP stays open: the person draws that line in the app.
"""

from __future__ import annotations

import numpy as np

CELL = 0.05  # m
GAP = 1.25  # m: wider openings don't part rooms
ALIKE = 0.75  # an opening this much of the narrower room's width isn't a doorway
SMALLEST = 1.0  # m2: less than this, with what stands in it, goes to the room it opens to most widely

POST = 0.05  # m2: smaller than this and standing alone, it is no wall


def split(free, walls, cell=CELL, gap=GAP, alike=ALIKE, smallest=SMALLEST):
    from scipy import ndimage as nd

    free, walls = np.asarray(free, bool), np.asarray(walls, bool)
    if not free.any():
        return np.zeros(free.shape, int)
    lab, n = nd.label(walls, np.ones((3, 3)))  # a stray reading in the middle of a room isn't a wall, nor is a post or a floor lamp
    small = np.bincount(lab.ravel(), minlength=n + 1) * cell**2 < POST
    small[0] = False
    walls = walls & ~small[lab]
    h, w = free.shape
    wide = nd.distance_transform_edt(np.pad(~walls, 1, constant_values=True))[1:-1, 1:-1] * cell
    # what furniture stands on belongs to the room, but not what lies beyond the floor's edge
    room = (free | nd.binary_closing(np.pad(free, 20), iterations=12)[20:-20, 20:-20] | nd.binary_fill_holes(free | walls)) & ~walls
    near = nd.label(room)[0]
    room &= np.isin(near, np.unique(near[free]))
    wide = np.where(room, np.minimum(wide, 3.0), 0)
    flat = wide.ravel()
    order = np.argsort(-flat, kind="stable")[: int(room.sum())]
    of = np.full(h * w + 1, -1)  # the last one is outside
    root, peak, size, meet = [], [], [], {}

    def top(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for k in order.tolist():
        y, x = divmod(k, w)
        by = {top(of[n]) for n in (k - w if y else -1, k + w if y < h - 1 else -1, k - 1 if x else -1, k + 1 if x < w - 1 else -1) if of[n] >= 0}
        here = flat[k]
        if not by:
            of[k] = len(root)
            root.append(len(root)), peak.append(here), size.append(0)
            by = {of[k]}
        best = max(by, key=lambda i: peak[i])
        for i in by - {best}:
            a, b = min(i, best), max(i, best)
            if 2 * here > gap or here > alike * min(peak[i], peak[best]):
                j = best if peak[best] >= peak[i] else i
                i, best = (i if j == best else best), j
                root[i] = best
                size[best] += size[i]
            else:
                meet[a, b] = max(meet.get((a, b), 0), here)
        of[k] = best
        size[best] += 1
    # what is too small for a room goes where it opens most widely
    while True:
        tops = [i for i in range(len(root)) if root[i] == i]
        open_ = {}
        for (a, b), s in meet.items():
            a, b = top(a), top(b)
            if a != b:
                open_[a, b] = open_[b, a] = max(open_.get((a, b), 0), s)
        small = [i for i in tops if size[i] * cell**2 < smallest and any(a == i for a, _ in open_)]
        if not small:
            break
        i = min(small, key=lambda i: size[i])
        j = max((b for a, b in open_ if a == i), key=lambda b: open_[i, b])
        root[i] = j
        size[j] += size[i]
    out = np.array([top(i) if i >= 0 else -1 for i in of[:-1]]).reshape(h, w)
    out[~free] = -1
    ids, n = np.unique(out[out >= 0], return_counts=True)
    new = np.zeros(len(root) + 1, int)
    new[ids[np.argsort(-n, kind="stable")]] = np.arange(1, len(ids) + 1)
    return np.where(out >= 0, new[out], 0)
