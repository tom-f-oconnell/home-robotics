"""Round household things in a picture, and how full they are.

`find_round` finds a thing that is round about its upright axis (bowl, cup, decanter, jar) and stands on a surface of known
height, from the edges its known profile must show. It needs no depth, so clear and shiny things work, and unlike
Landmarks.find_thing it doesn't ask for the turn about the axis, which doesn't show.

`water_level` reads how high the water stands in a round container of known place: the water meets the wall in a level circle, and the
far side of that circle shows as a line between the far rim and the floor of the container.

A profile is a list of (height, radius) from the bottom up, in metres, outside. Places are for the middle of the bottom.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

TURN = np.linspace(0, 2 * np.pi, 96, endpoint=False)


@dataclass
class Round:
    pos: np.ndarray  # middle of the bottom, in the room
    score: float  # how well the edges fit, 0 to 1
    second: float  # the best score at least a third of its width away
    sure: bool


@dataclass
class Level:
    height: float  # m above the container's bottom
    score: float  # grey levels across the line
    sure: bool


def _slopes(frame, lo, hi, blur):
    """Brightness slopes per colour (x and y) in a part of the picture, and where that part starts."""
    h, w = frame.rgb.shape[:2]
    x0, y0 = (int(np.clip(v, 0, n - 2)) for v, n in zip(lo, (w, h)))
    x1, y1 = (int(np.clip(v + 1, a + 2, n)) for v, a, n in zip(hi, (x0, y0), (w, h)))
    g = cv2.GaussianBlur(frame.rgb[y0:y1, x0:x1].astype(np.float32), (0, 0), blur)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8, np.array([x0, y0])


def _at(img, uv):
    """Values of an image (h, w, c) at points (..., 2), and which of them lie in it."""
    h, w = img.shape[:2]
    u, v = uv[..., 0], uv[..., 1]
    ok = (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
    flat = cv2.remap(img, u.astype(np.float32).reshape(-1, 1), v.astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return flat.reshape(*u.shape, -1), ok


def _ring(pos, z, r, axis=None):
    """Circle round the axis at height z: (96, 3)."""
    R = np.eye(3) if axis is None else axis
    return np.asarray(pos) + (np.c_[r * np.cos(TURN), r * np.sin(TURN), np.full(len(TURN), z)]) @ R.T


def _along(uv, step=2.0):
    """Points every `step` px along a closed line of pixels (n, 2), and the direction across it."""
    nxt = np.roll(uv, -1, 0)
    L = np.hypot(*(nxt - uv).T)
    s = np.r_[0, np.cumsum(L)]
    n = int(np.clip(s[-1] / step, 24, 220))
    t = np.arange(n) * s[-1] / n
    c = np.vstack([uv, uv[:1]])
    p = np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return p, np.c_[-d[:, 1], d[:, 0]]


def edges(frame, pos, profile, wall=0.003):
    """Where the thing's edges should show if it stands at pos: a list of (points, across), its outline first, then its rim inside."""
    rings = [frame.project(_ring(pos, z, r)) for z, r in profile]
    hull = cv2.convexHull(np.concatenate(rings).astype(np.float32))[:, 0]
    out = [_along(hull)]
    z, r = profile[-1]
    out.append(_along(frame.project(_ring(pos, z, r - wall))))
    return out


def _fit(slopes, sets, floor):
    """0 to 1: how much of the lines has an edge running along it. `floor`: a slope (grey levels a px) that counts as half an edge."""
    gx, gy, o = slopes
    tot = []
    for p, n in sets:
        a, ok = _at(gx, p - o)
        b, _ = _at(gy, p - o)
        across = np.abs(a * n[:, :1] + b * n[:, 1:]).max(1)
        size = np.sqrt((a * a + b * b)).max(1)
        s = across / (size + floor) * ok
        tot.append(s.mean())
    return float(np.mean(tot))


def find_round(frame, profile, guess, z, reach=0.10, wall=0.003, floor=1.5, avoid=()) -> Round | None:
    """The round thing of this profile nearest to where it should be: guess (x, y), on a surface at height z, at most `reach` off.
    avoid: other (x, y) that are taken. None if its place isn't in the picture."""
    guess = np.asarray(guess, float)[:2]
    wide = max(r for _, r in profile)
    at = lambda q: np.r_[q, z]
    allp = np.concatenate([_ring(at(guess + d), h, r + 0.01) for h, r in profile for d in reach * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])])
    uv = frame.project(allp)
    h, w = frame.rgb.shape[:2]
    mid = frame.project([at(guess)])[0]
    if ((at(guess) - frame.pos) @ frame.R)[2] < 0.1 or not (0 < mid[0] < w and 0 < mid[1] < h):
        return None
    mm = float(frame.f / np.linalg.norm(at(guess) - frame.pos)) / 1000  # px per mm
    lo, hi = uv.min(0) - 8, uv.max(0) + 8
    coarse, fine = _slopes(frame, lo, hi, max(1.2, 3.0 * mm)), _slopes(frame, lo, hi, 1.0)
    step = 0.005
    k = int(np.ceil(reach / step))
    grid = [guess + step * np.array([i, j]) for i in range(-k, k + 1) for j in range(-k, k + 1) if i * i + j * j <= k * k]
    if len(avoid):
        grid = [q for q in grid if min(np.hypot(*(q - np.asarray(a)[:2])) for a in avoid) > 1.2 * wide]
    score = np.array([_fit(coarse, edges(frame, at(q), profile, wall), floor) for q in grid])
    order, tops = np.argsort(-score), []
    for i in order:
        if all(np.hypot(*(grid[i] - t)) > 0.7 * wide for t in tops):
            tops.append(grid[i])
        if len(tops) == 4:
            break
    ends = []
    for q in tops:
        best = _fit(fine, edges(frame, at(q), profile, wall), floor)
        for s in (0.004, 0.002, 0.001, 0.0005):
            moved = True
            while moved:
                moved = False
                for d in ((s, 0), (-s, 0), (0, s), (0, -s), (s, s), (s, -s), (-s, s), (-s, -s)):
                    c = _fit(fine, edges(frame, at(q + np.array(d)), profile, wall), floor)
                    if c > best + 1e-4:
                        q, best, moved = q + np.array(d), c, True
        ends.append((best, q))
    ends.sort(key=lambda e: -e[0])
    best, q = ends[0]
    second = max((s for s, p in ends[1:] if np.hypot(*(p - q)) > 0.6 * wide), default=0.0)
    return Round(at(q), best, second, bool(best > 0.65 and best > 1.12 * second and np.hypot(*(q - guess)) < reach + 0.01))


def steps_up(frame, pos, inside, floor, top, axis=None, hidden=None, gap=0.002) -> tuple:
    """How high the water stands in a round container whose bottom is at pos. inside: its inner radius, or (height, radius) steps.
    floor, top: heights to look between, the container's own floor and rim. axis: its rotation, if it leans or is held.
    hidden: f(points) -> bool array, True where something known is in the way.

    Every height is tried: the colour just above the water's circle on the wall is compared with that just below it, all along the
    part of the circle that shows. Returns (heights, size of the step at each, in grey levels)."""
    steps = [(floor, inside)] if np.isscalar(inside) else list(inside)
    rad = lambda z: [r for h, r in steps if h <= z + 1e-9][-1] if z >= steps[0][0] else steps[0][1]
    zs = np.arange(floor - 0.008, top + 0.004, 0.0005)  # a little beyond, for when the picture sits a pixel off
    img = cv2.GaussianBlur(frame.rgb.astype(np.float32), (0, 0), 0.7)
    R = np.eye(3) if axis is None else axis
    rim = frame.project(_ring(pos, top, rad(top), R))
    hull = cv2.convexHull(rim.astype(np.float32))
    val = np.zeros(len(zs))
    eye = R.T @ (frame.pos - np.asarray(pos))
    for i, z in enumerate(zs):
        P, r = _ring(pos, z, rad(z), R), rad(z)
        # seen through the mouth, on the far wall
        uv = frame.project(P)
        see = np.array([cv2.pointPolygonTest(hull, (float(a), float(b)), True) for a, b in uv]) > 1.0
        far = (np.c_[np.cos(TURN), np.sin(TURN)] @ eye[:2]) < 0
        ok = far & (see | (z > top - 0.006))
        if hidden is not None and ok.any():
            ok[ok] = ~hidden(P[ok])
        if ok.sum() < 8:
            continue
        up, ok1 = _at(img, frame.project(_ring(pos, z + gap, r, R))[ok])
        dn, ok2 = _at(img, frame.project(_ring(pos, z - gap, r, R))[ok])
        d = (up - dn)[ok1 & ok2]
        val[i] = np.linalg.norm(np.median(d, 0)) if len(d) > 6 else 0.0
    return zs, val


def water_level(frame, pos, inside, floor, top, axis=None, hidden=None) -> Level | None:
    """How high the water stands in a round container: the topmost clear line on its far wall, measured from the rim as it shows in the
    same picture, so that a pixel's error in the container's place drops out. An empty one gives about its floor. None if the wall is hidden."""
    zs, v = steps_up(frame, pos, inside, floor, top, axis, hidden)
    peaks = [j for j in range(1, len(v) - 1) if v[j] >= v[j - 1] and v[j] > v[j + 1]]
    inner = top + 0.0015  # lines above this are the rim's outer edge against what lies behind, often much the strongest
    most = max((v[j] for j in peaks if zs[j] < inner), default=0.0)
    if most < 4:
        return None
    k = [j for j in peaks if zs[j] < inner and v[j] > 0.3 * most]
    rim = [j for j in peaks if top - 0.007 < zs[j] < inner and v[j] > 4]
    edge = float(zs[rim[-1]]) if rim else top - 0.0025
    low = [j for j in k if zs[j] < edge - 0.0045]
    if not low:
        return None
    best = max(v[j] for j in low)
    j = [j for j in low if v[j] > 0.6 * best][-1]
    return Level(float(np.clip(zs[j] + top - edge, floor, top)), float(v[j]), bool(rim and best > 8))


def rise(before, frame, pos, axis, inside, low, high, hidden=None, gap=0.003):
    """How high the water has risen in a clear container, by what has changed since the picture `before`, taken from the same place
    with the container held still. Returns (heights, step across the water's circle at each): whatever doesn't change, such as the
    container's own rings and the hand, drops out. inside: inner radius as (height, radius) steps from the bottom up."""
    rad = lambda z: [r for h, r in inside if h <= z + 1e-9][-1]
    d = cv2.GaussianBlur(frame.rgb.astype(np.float32), (0, 0), 1.0) - cv2.GaussianBlur(before.rgb.astype(np.float32), (0, 0), 1.0)
    zs = np.arange(low, high, 0.001)
    val = np.zeros(len(zs))
    for i, z in enumerate(zs):
        r = rad(z)
        P = _ring(pos, z, r, axis)
        ok = np.ones(len(P), bool) if hidden is None else ~hidden(P)
        if ok.sum() < 10:
            continue
        up, a = _at(d, frame.project(_ring(pos, z + gap, rad(z + gap), axis))[ok])
        dn, b = _at(d, frame.project(_ring(pos, z - gap, rad(z - gap), axis))[ok])
        s = (up - dn)[a & b]
        if len(s) > 9:
            val[i] = np.linalg.norm(np.median(s, 0)) + 0.5 * np.median(np.linalg.norm(s, axis=1))
    return zs, val


def find_flat(frame, corners, thick, guess, reach=0.05, turn=np.radians(10), floor=1.5):
    """A flat thing of known outline lying level, such as the foot of a machine on a counter. corners: (n, 2) in its own frame;
    thick: its height; guess: (x, y, yaw, z of its underside). Goes by its outline, the upper edge behind and the lower one in front. Returns (x, y, yaw, score, second best score elsewhere) or None."""
    x0, y0, a0, z = guess
    c = np.asarray(corners, float)

    def sets(q):
        C, S = np.cos(q[2]), np.sin(q[2])
        at = c @ np.array([[C, S], [-S, C]]) + q[:2]
        both = np.r_[np.c_[at, np.full(len(c), z)], np.c_[at, np.full(len(c), z + thick)]]
        return [_along(cv2.convexHull(frame.project(both).astype(np.float32))[:, 0])]

    far = np.abs(c).max() * 1.5 + reach
    uv = frame.project(np.array([[x0 + i * far, y0 + j * far, z] for i in (-1, 1) for j in (-1, 1)]))
    h, w = frame.rgb.shape[:2]
    if uv.min() < -200 or uv[:, 0].max() > w + 200 or uv[:, 1].max() > h + 200:
        return None
    rough, fine = _slopes(frame, uv.min(0), uv.max(0), 3.0), _slopes(frame, uv.min(0), uv.max(0), 1.0)
    k = int(np.ceil(reach / 0.006))
    grid = [(x0 + 0.006 * i, y0 + 0.006 * j, a0 + t) for i in range(-k, k + 1) for j in range(-k, k + 1) for t in np.linspace(-turn, turn, 9)]
    got = sorted(((_fit(rough, sets(q), floor), q) for q in grid), reverse=True)
    tops = []
    for _, q in got:
        if all(np.hypot(q[0] - t[0], q[1] - t[1]) > 0.015 for t in tops):
            tops.append(q)
        if len(tops) == 4:
            break
    ends = []
    for q in tops:
        q, best = np.array(q), _fit(fine, sets(q), floor)
        for s in (0.003, 0.0015, 0.0007):
            moved = True
            while moved:
                moved = False
                for d in np.vstack([np.eye(3), -np.eye(3)]) * [s, s, s * 8]:
                    v = _fit(fine, sets(q + d), floor)
                    if v > best + 1e-4:
                        q, best, moved = q + d, v, True
        ends.append((best, *q))
    ends.sort(reverse=True)
    best = ends[0]
    second = max((e[0] for e in ends[1:] if np.hypot(e[1] - best[1], e[2] - best[2]) > 0.006), default=0.0)
    return (*best[1:], best[0], second)
