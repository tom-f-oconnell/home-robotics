"""Find a flat or low thing of known shape on a known surface, by a few lines of its outline.

    fit = slide(frames, rectangle(0.48, 0.46), pos, R, reach=0.08, turn=np.radians(15))
    if fit.share > 0.5: place it at fit.pos, turned to fit.yaw

Landmarks.find_thing draws a thing from its full shape in the map, and needs to know where it is to about 3 cm. This one takes
outlines written down by hand (a can's rim, a mat's four sides), so it also works for things too flat or too round to have
folds in a depth picture, and it searches further. Height and tilt are taken as believed.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_R = str(Path(__file__).resolve().parents[1] / "robot")
sys.path[:0] = [_R] if _R not in sys.path else []


def circle(r, z=0.0, n=120):
    """(points, directions) of a level circle round the item's origin."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)], np.c_[-np.sin(a), np.cos(a), 0 * a]


def path(*corners, n=100, closed=True):
    """(points, directions) along straight lines from corner to corner, about n points in all."""
    c = np.asarray(corners, float)
    ends = np.roll(c, -1, 0) if closed else c[1:]
    c = c if closed else c[:-1]
    L = np.linalg.norm(ends - c, axis=1)
    P, D = [], []
    for a, b, k in zip(c, ends, np.maximum(3, np.round(n * L / L.sum()).astype(int))):
        P.append(a + (np.arange(k)[:, None] + 0.5) / k * (b - a))
        D.append(np.tile((b - a) / np.linalg.norm(b - a), (k, 1)))
    return np.concatenate(P), np.concatenate(D)


def rectangle(lx, ly, z=0.0, x=0.0, y=0.0, n=100):
    return path(*[(x + sx * lx / 2, y + sy * ly / 2, z) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], n=n)


def together(*lines):
    return tuple(np.concatenate(q) for q in zip(*lines))


def turned(R, yaw):
    """A level-standing thing's rotation with this yaw. R only says which way is up for it: z."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


@dataclass
class Fit:
    pos: np.ndarray
    yaw: float
    share: float  # of the outline that lies within 2 px of a like edge
    second: float  # the same for the best place at least `apart` from there


def slide(frames, lines, pos, R, reach=0.03, turn=0.0, step=None, judge=None, apart=0.012, most=400) -> Fit | None:
    """Slide and turn `lines` (points, directions in the item's frame) about `pos` until they lie on edges in the pictures.
    reach: m, either way. turn: rad, either way; 0 for round things. judge(pos) -> number to add to a place's share
    (the right colour, say; -inf rules it out). None if the outline is out of the pictures."""
    from scipy.optimize import least_squares

    from vision.leaning import _View

    P, D = lines
    thin = max(1, len(P) // most)
    P, D = P[::thin], D[::thin]
    p0, yaw0 = np.asarray(pos, float), math.atan2(R[1][0], R[0][0])
    size = float(np.hypot(P[:, 0], P[:, 1]).max())
    views, scale = [], []
    for f in frames:
        box = p0 + np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (P[:, 2].min(), P[:, 2].max())]) * [size + reach + .01, size + reach + .01, 1]
        if (((box - f.pos) @ f.R)[:, 2] < 0.03).any():
            continue
        uv = f.project(box)
        lo, hi = uv.min(0) - 20, uv.max(0) + 20
        h, w = f.rgb.shape[:2]
        if min(hi[0], w) - max(lo[0], 0) < 40 or min(hi[1], h) - max(lo[1], 0) < 40:
            continue
        views.append(_View(f, (*lo, *hi)))
        scale.append(f.f / float(np.linalg.norm(p0 - f.pos)))
    if not views:
        return None
    px = max(scale)
    step = step or float(np.clip(6.0 / px, 0.002, 0.012))

    def off(q, k=1):
        c, s = math.cos(q[2]), math.sin(q[2])
        Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        return np.concatenate([v.off(p0 + [q[0], q[1], 0] + P[::k] @ Z.T, D[::k] @ Z.T) for v in views])

    good = lambda q, s, k=1: float(np.exp(-(off(q, k) / s) ** 2).mean())  # noqa: E731
    n = int(np.ceil(reach / step))
    g = np.arange(-n, n + 1) * step
    da = min(step / max(size, 0.02) * 1.4, 0.2)
    ways = yaw0 + (np.arange(-int(np.ceil(turn / da)), int(np.ceil(turn / da)) + 1) * da if turn else np.zeros(1))
    wide = max(4.0, 0.7 * step * px)
    tries = sorted(((good((x, y, a), wide, max(1, len(P) // 60)), x, y, a) for x in g for y in g for a in ways if np.hypot(x, y) < reach + step), reverse=True)
    picked = []
    for _, x, y, a in tries:
        q = np.array([x, y, a])
        if all(np.hypot(*(q - o)[:2]) > 1.2 * step or abs(q[2] - o[2]) > 1.2 * da for o in picked):
            picked.append(q)
        if len(picked) == 10:
            break
    ends = []
    for q in picked:
        for s in (wide, 3.0, 1.5):
            if turn:
                q = least_squares(lambda u: np.sqrt(1 - np.exp(-(off(u) / s) ** 2)), q, x_scale=[1e-3, 1e-3, 1e-3 / max(size, 0.02)], max_nfev=15).x
            else:
                q = np.r_[least_squares(lambda u: np.sqrt(1 - np.exp(-(off((*u, q[2])) / s) ** 2)), q[:2], x_scale=1e-3, max_nfev=15).x, q[2]]
        if np.hypot(q[0], q[1]) < 1.5 * reach:
            share = float((off(q) < 2).mean())
            ends.append((share + (judge(p0 + [q[0], q[1], 0]) if judge else 0.0), share, q))
    ends = [e for e in ends if np.isfinite(e[0])]
    if not ends:
        return None
    ends.sort(key=lambda e: -e[0])
    _, share, q = ends[0]
    second = max((e[1] for e in ends[1:] if np.hypot(*(e[2] - q)[:2]) > apart), default=0.0)
    return Fit(p0 + [q[0], q[1], 0], float(q[2]), share, second)


class OutlineFinder:
    """A finder for ctx.world.finders: finder(frames, item, (pos, R)) -> (pos, R) or None."""

    def __init__(self, lines, reach=0.08, turn=0.0, least=0.45, clear=0.06, judge=None):
        """judge(frames, pos, item) -> number, see slide. clear: by how much the best place has to beat any other."""
        self.lines, self.reach, self.turn, self.least, self.clear, self.judge, self.last = lines, reach, turn, least, clear, judge, None

    def __call__(self, frames, item, guess):
        j = (lambda p: self.judge(frames, p, item)) if self.judge else None
        f = self.last = slide(frames, self.lines, *guess, reach=self.reach, turn=self.turn, judge=j)
        if f is None or f.share < self.least or (j is None and f.share < f.second + self.clear):
            return None
        return f.pos, turned(guess[1], f.yaw) if self.turn else np.asarray(guess[1], float)
