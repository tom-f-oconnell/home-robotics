"""Find a pull-tab can, which way its tab points and which food it is, in pictures from a wrist camera above it.

    finder = CanFinder("3oz", {"cat_food": (0.75, 0.35, 0.30), "cat_food_2": (0.30, 0.45, 0.70)})
    ctx.world.finders["cat_food"] = finder          # see homebot/eyes.py

The robot knows the can's size and the shape of its lid and tab. It draws their edges where it thinks the can is and slides and
turns them until they fall on edges in the picture: first the round rim, which gives the place, then the tab, in every direction,
which gives the turn. A can taken for the wrong food is turned down by the colour of its side. On real cans that
would be a picture of the label; colours are a stand-in.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import food_can
import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[2] / "robot"),) if p not in sys.path]

UP = np.array([0.0, 0.0, 1.0])


def _circle(r, z, n=120):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)], np.c_[-np.sin(a), np.cos(a), 0 * a]


def _line(a, b, step=0.0007):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.linalg.norm(b - a) / step))
    return a + (np.arange(n)[:, None] + 0.5) / n * (b - a), np.tile((b - a) / np.linalg.norm(b - a), (n, 1))


def _join(parts):
    return tuple(np.concatenate(q) for q in zip(*parts))


def rim_lines(size):
    s = food_can.SIZES[size]
    return _join([_circle(s["r"], s["h"]), _circle(s["r"] - food_can.RIM - food_can.WALL, s["h"])])


def tab_lines(size):
    """The closed tab from above, in the can's frame."""
    s = food_can.SIZES[size]
    ri = s["r"] - food_can.RIM - food_can.WALL
    x0, L = -ri + food_can.RIVET, s["tab"]
    z = s["h"] - food_can.SUNK + food_can.TAB_GAP + food_can.TAB_T
    out = [_line((x0, sy * y, z), (x0 + L, sy * y, z)) for sy in (-1, 1) for y in (0.0101, 0.0075)]
    out += [_line((x0 + L + dx, -0.0085, z), (x0 + L + dx, 0.0085, z)) for dx in (-0.0014, 0.0014)]
    return _join(out)


@dataclass
class Seen:
    pos: np.ndarray
    yaw: float
    rim: float  # share of the rim's edges that show in the picture within 2 px
    tab: float  # the same for the tab
    second: float  # the tab's share in the best quite different direction
    food: str | None


class CanFinder:
    def __init__(self, size, colours, tab=True, reach=0.02, least=(0.45, 0.45)):
        """colours: item -> what its side looks like (r, g, b, 0 to 1). tab=False: the can is open, its turn stays as believed."""
        self.size, self.colours, self.tab, self.reach, self.least = size, colours, tab, reach, least
        self.rim, self.lid = rim_lines(size), tab_lines(size)
        self.last = None

    def __call__(self, frames, item, guess):
        s = self.find(frames, guess)
        self.last = s
        if s is None or s.rim < self.least[0] or (s.food is not None and s.food != item):
            return None
        if self.tab and (s.tab < self.least[1] or s.tab < s.second + 0.08):
            return None
        c, n = math.cos(s.yaw), math.sin(s.yaw)
        return s.pos, np.array([[c, -n, 0], [n, c, 0], [0, 0, 1.0]])

    def find(self, frames, guess) -> Seen | None:
        from scipy.optimize import least_squares

        from vision.leaning import _View

        p0, R0 = np.asarray(guess[0], float), np.asarray(guess[1], float)
        r, h = food_can.SIZES[self.size]["r"], food_can.SIZES[self.size]["h"]
        views = []
        for f in frames:
            uv = f.project(p0 + np.array([[x, y, h] for x in (-1, 1) for y in (-1, 1)]) * [r + self.reach + .01, r + self.reach + .01, 1])
            views.append(_View(f, (*(uv.min(0) - 20), *(uv.max(0) + 20))))

        def off(lines, q, thin=1):
            P, D = lines[0][::thin], lines[1][::thin]
            c, s = math.cos(q[2]), math.sin(q[2])
            Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            return np.concatenate([v.off(p0 + [q[0], q[1], 0] + P @ Z.T, D @ Z.T) for v in views])

        def good(lines, q, s, thin=1):
            return float(np.exp(-(off(lines, q, thin) / s) ** 2).mean())

        # the place, by the rim alone: it is round
        g = np.arange(-self.reach, self.reach + 1e-9, 0.002)
        tries = sorted(((good(self.rim, (x, y, 0), 6.0, 4), x, y) for x in g for y in g), reverse=True)[:6]
        best = (-1.0, None)
        for _, x, y in tries:
            q = np.array([x, y])
            for s in (6.0, 3.0, 1.5):
                q = least_squares(lambda u: np.sqrt(1 - np.exp(-(off(self.rim, (*u, 0.0), 2) / s) ** 2)), q, x_scale=1e-3, diff_step=None, max_nfev=15).x
            k = good(self.rim, (*q, 0.0), 2.0)
            if k > best[0]:
                best = (k, q)
        rim, xy = best
        share = lambda lines, q: float((off(lines, q) < 2).mean())  # noqa: E731
        yaw0 = math.atan2(R0[1, 0], R0[0, 0])
        food = self.which(frames, p0 + [*xy, 0])
        if not self.tab:
            return Seen(p0 + [*xy, 0], yaw0, share(self.rim, (*xy, 0)), 0.0, 0.0, food)
        # its turn, by the tab: every direction
        ways = np.radians(np.arange(0, 360, 3))
        k = np.array([good(self.lid, (*xy, a), 3.0, 2) for a in ways])
        ends = []
        for i in np.argsort(-k):
            if all(abs(np.angle(np.exp(1j * (ways[i] - ways[j])))) > np.radians(8) for j in ends):
                ends.append(i)
            if len(ends) == 6:
                break
        both = _join([self.rim, self.lid])
        fits = []
        for i in ends:
            q = np.array([*xy, ways[i]])
            for s in (3.0, 1.5):
                q = least_squares(lambda u: np.sqrt(1 - np.exp(-(off(both, u) / s) ** 2)), q, x_scale=[1e-3, 1e-3, 0.03], max_nfev=15).x
            fits.append((share(self.lid, q), share(self.rim, q), q))
        fits.sort(key=lambda f: -f[0])
        tab, rim_, q = fits[0]
        second = max((f[0] for f in fits[1:] if abs(np.angle(np.exp(1j * (f[2][2] - q[2])))) > np.radians(12)), default=0.0)
        return Seen(p0 + [q[0], q[1], 0], float(q[2]), rim_, tab, second, food)

    def which(self, frames, pos):
        """The food, by the colour of the can's side where it faces the camera. None if it can't be told."""
        if not self.colours:
            return None
        r, h = food_can.SIZES[self.size]["r"] - food_can.RIM, food_can.SIZES[self.size]["h"]
        got = []
        for f in frames:
            way = math.atan2(*(f.pos - pos)[[1, 0]])
            P = pos + np.array([[r * math.cos(way + a), r * math.sin(way + a), z] for a in np.linspace(-0.6, 0.6, 13) for z in np.linspace(0.3 * h, 0.8 * h, 5)])
            uv = np.round(f.project(P)).astype(int)
            H, W = f.rgb.shape[:2]
            ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
            got.append(f.rgb[uv[ok, 1], uv[ok, 0]])
        px = np.concatenate(got).astype(float)
        if len(px) < 20:
            return None
        hue = lambda c: np.asarray(c, float) / max(1e-6, float(np.sum(c)))  # noqa: E731  without how bright it is
        mid = hue(np.median(px, axis=0))
        far = sorted((float(np.linalg.norm(hue(c) - mid)), n) for n, c in self.colours.items())
        return far[0][1] if far[0][0] < 0.12 and (len(far) < 2 or far[1][0] > 1.5 * far[0][0]) else None
