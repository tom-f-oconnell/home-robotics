"""Find a pull-tab can, which way its tab points and which food it is, in pictures from a wrist camera above it.

    finder = CanFinder("3oz", {"cat_food": (0.75, 0.35, 0.30), "cat_food_2": (0.30, 0.45, 0.70)})
    ctx.world.finders["cat_food"] = finder          # see homebot/eyes.py

The robot knows the can's size and the shape of its lid and tab. It draws their edges where it thinks the can is and slides and
turns them until they fall on edges in the picture: first the round rim, which gives the place, then the tab, which gives the turn. A can taken for the wrong food is turned down by the colour of its side. On real cans that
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


def _join(parts):
    return tuple(np.concatenate(q) for q in zip(*parts))


def rim_lines(size):
    s = food_can.SIZES[size]
    return _join([_circle(s["r"], s["h"]), _circle(s["r"] - food_can.RIM - food_can.WALL, s["h"])])


FINE = 0.0002  # m per pixel of the lid, as if seen from straight above


class _Lid:
    """The closed lid from straight above, for finding which way the tab points."""

    def __init__(self, size):
        import cv2

        d = food_can.SIZES[size]
        self.ri = ri = d["r"] - food_can.RIM - food_can.WALL
        self.z = d["h"] - food_can.SUNK + food_can.TAB_GAP + food_can.TAB_T
        g = np.arange(-int(ri / FINE), int(ri / FINE) + 1) * FINE
        self.X, self.Y = np.meshgrid(g, g)
        self.on = np.hypot(self.X, self.Y) < ri - 0.0015
        self.x, self.y = self.X[self.on] / FINE, self.Y[self.on] / FINE
        x0, L = -ri + food_can.RIVET, d["tab"]
        self.drawn = []
        for a in np.radians(np.arange(360)):
            x, y = math.cos(a) * self.X + math.sin(a) * self.Y, -math.sin(a) * self.X + math.cos(a) * self.Y
            tab = ((abs(abs(y) - 0.0088) < 0.0013) & (x > x0) & (x < x0 + L)) | ((abs(x - x0 - L) < 0.0014) & (abs(y) < 0.010)) | ((abs(x - x0 - 0.003) < 0.0032) & (abs(y) < 0.0085))
            self.drawn.append(self._even(cv2.GaussianBlur(tab.astype(np.float32), (0, 0), 2)))

    def _even(self, im):
        v = im[self.on] - im[self.on].mean()
        return v / max(1e-9, float(np.linalg.norm(v)))

    def turn(self, frame, pos):
        """(yaw, how well the tab drawn there fits, and the best fit at least 20 degrees from there), or None if the lid isn't all in the picture.
        The tab is mostly long straight bars, so first the directions are found in which the most edge lies in lines, then which of the
        four ways round fits the tab."""
        import cv2

        uv = frame.project(pos + np.c_[self.X.ravel(), self.Y.ravel(), np.full(self.X.size, self.z)]).astype(np.float32).reshape(*self.X.shape, 2)
        h, w = frame.rgb.shape[:2]
        if ((uv[self.on] < 1) | (uv[self.on] > (w - 2, h - 2))).any(1).mean() > 0.05:
            return None
        im = cv2.remap(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        im = cv2.GaussianBlur(im, (0, 0), 1.0)
        e = np.hypot(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
        low, high = np.percentile(e[self.on], (60, 92))  # reflections are smooth, and one bright edge must not count for all
        e = np.where(self.on, np.clip(e, low, max(high, low + 1)) - low, 0)
        ways = np.arange(0, 90, 0.5)
        lined = []
        for a in np.radians(ways):
            k = 0.0
            for q in (math.cos(a) * self.x + math.sin(a) * self.y, -math.sin(a) * self.x + math.cos(a) * self.y):
                i = np.round(q / 1.5).astype(int) + 200
                k += float((np.bincount(i, e[self.on], 400) ** 2 / np.maximum(np.bincount(i, minlength=400), 20)).sum())
            lined.append(k)
        lined = np.array(lined)
        top = []
        for i in np.argsort(-lined):
            if all(abs((ways[i] - ways[j] + 45) % 90 - 45) > 8 for j in top):
                top.append(i)
            if len(top) == 4:
                break
        v = self._even(cv2.GaussianBlur(e, (0, 0), 2))
        fits = [(float(v @ self.drawn[int(round(ways[i] + 90 * k)) % 360]), float(ways[i] + 90 * k)) for i in top for k in range(4)]
        fit, yaw = max(fits[:4])  # the clearest lines, unless others fit much better
        if max(fits)[0] > fit + 0.1:
            fit, yaw = max(fits)
        return math.radians(yaw), fit, max(f for f, a in fits if abs((a - yaw + 180) % 360 - 180) > 20)


@dataclass
class Seen:
    pos: np.ndarray
    yaw: float
    rim: float  # share of the rim's edges that show in the picture within 2 px
    tab: float  # how well the tab fits there, -1 to 1
    second: float  # the same for the best quite different direction
    food: str | None


class CanFinder:
    def __init__(self, size, colours, tab=True, reach=0.02, least=(0.40, 0.25)):
        """colours: item -> what its side looks like (r, g, b, 0 to 1). tab=False: the can is open, its turn stays as believed."""
        self.size, self.colours, self.tab, self.reach, self.least = size, colours, tab, reach, least
        self.rim, self.lid = rim_lines(size), _Lid(size) if tab else None
        self.last = None

    def __call__(self, frames, item, guess):
        s = self.find(frames, guess)
        self.last = s
        if s is None or s.rim < self.least[0] or (s.food is not None and s.food != item):
            return None
        if self.tab and (s.tab < self.least[1] or s.tab < s.second + 0.10):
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
        got = [t for t in (self.lid.turn(f, p0 + [*xy, 0]) for f in frames) if t]
        yaw, tab, second = max(got, key=lambda t: t[1]) if got else (yaw0, 0.0, 0.0)
        return Seen(p0 + [*xy, 0], yaw, share(self.rim, (*xy, 0)), tab, second, food)

    def which(self, frames, pos):
        """The food, by the colour of the can's side where it faces the camera. None if it can't be told."""
        if not self.colours:
            return None
        r, h = food_can.SIZES[self.size]["r"] - food_can.RIM, food_can.SIZES[self.size]["h"]
        got = []
        for f in frames:
            way = math.atan2(*(f.pos - pos)[[1, 0]])
            P = pos + np.array([[r * math.cos(way + a), r * math.sin(way + a), z] for a in np.linspace(-0.6, 0.6, 13) for z in np.linspace(0.3 * h, 0.8 * h, 5)])
            out = (P - pos) * [1, 1, 0] / r
            to = f.pos - P
            P = P[(out * to).sum(1) > 0.12 * np.linalg.norm(to, axis=1)]  # not at a glancing angle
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
