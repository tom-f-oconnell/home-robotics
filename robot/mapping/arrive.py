"""From the map to a chore: stand before a thing, then work out exactly where it stands and which way it faces.

    explorer.go(lambda r: before(r, middle, half))          # drive to where it faces the thing, close up
    got = line_up(explorer, shape, middle)                   # shape.Shape: the thing's known shape
    got.pose, got.sure                                       # (x, y, yaw) of the thing in the robot's frame

A chore should only start if it is `sure`. Seen from behind or from the side, front and back of a box look alike; the robot then drives
round to where it takes the front to be, and if that is wrong to the other side.
"""

from __future__ import annotations

import math

import numpy as np
from floor_map import put_right, stereo_offset
from route import HEAD, STEP
from shape import Fit
from slam import compose, inverse, wrap


def before(r, middle, half, gap=(0.30, 1.0), side=None, off_by=None, tall=None):
    """The reachable place nearest by from which the robot faces the thing, close up. side: only within 40 degrees of this direction from it.
    off_by: rather this far off than close up, m. tall: cells of r's map (bool) that can't be looked over: only where none is in between."""
    c, half = np.asarray(middle[:2], float), np.asarray(half[:2], float)
    xs, ys = r.f.centre(np.arange(r.N) * STEP, np.arange(r.N) * STEP)
    X, Y = np.meshgrid(xs, ys)
    off = np.hypot(np.maximum(np.abs(X - c[0]) - half[0], 0), np.maximum(np.abs(Y - c[1]) - half[1], 0))
    there = np.ones(X.shape, bool) if side is None else np.cos(np.arctan2(Y - c[1], X - c[0]) - side) > math.cos(0.7)
    if tall is not None:
        u = np.linspace(0, 1, 50)[:, None, None]
        px, py = X + (c[0] - X) * u, Y + (c[1] - Y) * u
        q = np.clip(r.f.cell(np.stack([px, py], -1)), 0, r.f.n - 1)
        there &= ~(tall[q[..., 1], q[..., 0]] & (np.hypot(px - c[0], py - c[1]) > half.max() + 0.2)).any(0)
    best = None
    for h in range(16):
        turn = np.abs(wrap(np.arctan2(c[1] - Y, c[0] - X) - HEAD[h]))
        ok = (off > gap[0]) & (off < gap[1]) & (turn < 0.45) & np.isfinite(r.dist3[h]) & there
        cost = np.where(ok, r.dist3[h] + 2.0 * (off if off_by is None else 2 * np.abs(off - off_by)) + 3.0 * turn, np.inf)
        k = int(cost.argmin())
        if np.isfinite(cost.flat[k]) and (best is None or cost.flat[k] < best[0]):
            best = (cost.flat[k], np.ravel_multi_index((h, *np.unravel_index(k, cost.shape)), r.dist3.shape))
    return best and best[1]


def looks(b, pose, middle, squint=None):
    """Two pictures with the thing in them, one lower than the other: [(depth, f, cam, pose, rgb)]."""
    d = compose(inverse(pose), (*middle[:2], 0))
    out, off = [], [] if squint is None else [squint]
    for tilt in (-0.25, 0.1):
        rgb, depth, f, cam = b.look(float(np.clip(-math.atan2(d[1], d[0]), -1.5, 1.5)), tilt)
        c = stereo_offset(depth, f, cam)
        off += [c] if c is not None else []
        out.append((depth, f, cam, np.array(pose, float), rgb))
    return [(put_right(z, float(np.median(off)) if off else 0.0), *rest) for z, *rest in out]


def line_up(e, shape, middle, tries=3) -> Fit:
    """e: an Explorer that stands before the thing. The Fit's pose is in the robot's frame."""
    middle, half = np.asarray(middle[:2], float), np.abs([shape.lo[:2], shape.hi[:2]]).max(0)
    been, last = [], None
    for _ in range(tries):
        fit = shape.fit(looks(e.b, e.pose, middle), middle)
        here = Fit(compose(inverse(e.pose), fit.pose), fit.score, fit.rival, fit.sure)
        if last is None or fit.sure or fit.score > last.score:
            last = here
        if fit.sure or shape.front is None:
            return here
        if fit.score > 0.5:
            middle = fit.pose[:2]
        front = fit.pose[2] + math.atan2(shape.front[1], shape.front[0])
        for side in (front, front + math.pi):
            if any(abs(wrap(side - s)) < 0.8 for s in been):
                continue
            been.append(side)  # from further off: close up, the head looks down past the front
            if e.go(lambda r, side=side: before(r, middle, half, (0.55, 1.3), side), "its front", most=40):
                break
        else:
            break
    last.sure = False
    return last
