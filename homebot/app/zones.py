"""Where the robot mustn't go: zones that the person draws on the map, and drops that the cameras find.

    z = Zones.open(folder)                       # zones.json
    z.add([[x, y], ...], "keep_out", "Front door")      # two points: a line that works like a wall; more: an outline
    z.add(outline, "drop", by="robot")           # holds at once; only the person can take it away
    no = z.guard(outline_of_the_base)            # no(x, y, yaw) -> the zone that the base would be too near to, or None

Three kinds. "drop" is for stairs: the whole robot stays 30 cm away. "keep_out": 10 cm. "keep_dry": the robot may drive there, but doesn't mop.

Not what keeps the robot from falling: open stairs need drop sensors, and a gate or a shut door until those are tested (docs/safety.md).
"""

from __future__ import annotations

import math
import secrets
from pathlib import Path

import numpy as np

MARGIN = {"drop": 0.30, "keep_out": 0.10}  # m round the base's outline
KINDS = ("drop", "keep_out", "keep_dry")
NAMES = {"drop": "Stairs", "keep_out": "Keep out", "keep_dry": "Keep dry"}
FINE = 0.02  # m: squares in which the distance to a zone is kept


class Zones:
    def __init__(self, folder=None, zones=()):
        self.folder, self.list = Path(folder) if folder else None, [dict(z) for z in zones]

    @classmethod
    def open(cls, folder):
        from .files import read

        return cls(folder, read(Path(folder) / "zones.json", []))

    def save(self):
        from .files import write

        if self.folder:
            write(self.folder / "zones.json", self.list)

    def __getitem__(self, id):
        for z in self.list:
            if z["id"] == id:
                return z
        raise ValueError("That zone is gone")

    def _shape(self, shape):
        p = np.asarray(shape, float)
        if p.ndim != 2 or p.shape[1] != 2 or not 2 <= len(p) <= 400 or not np.isfinite(p).all() or np.abs(p).max() > 200:
            raise ValueError("Draw a line or an outline on the map")
        if np.ptp(p, 0).max() < 0.05:
            raise ValueError("That is too small to see")
        return [[round(float(x), 3), round(float(y), 3)] for x, y in p]

    def add(self, shape, kind, name=None, by="you"):
        if kind not in KINDS:
            raise ValueError("The robot doesn't know this kind of zone")
        z = {"id": "z" + secrets.token_hex(3), "kind": kind, "name": " ".join(str(name or NAMES[kind]).split())[:40], "shape": self._shape(shape), "by": by, "sure": by == "you"}
        self.list.append(z)
        self.save()
        return z

    def change(self, id, shape=None, kind=None, name=None):
        z = self[id]
        if kind is not None and kind not in KINDS:
            raise ValueError("The robot doesn't know this kind of zone")
        if shape is not None:
            z["shape"] = self._shape(shape)
        if name is not None:
            z["name"] = " ".join(str(name).split())[:40] or z["name"]
        if kind is not None:
            z["kind"] = kind
        z["sure"] = True  # the person has looked at it
        self.save()
        return z

    def remove(self, id):
        """By the person only."""
        self.list.remove(self[id])
        self.save()

    def suggest(self, shape, kind="drop", name=None):
        """What a camera has found. Nothing new if a zone is there already."""
        mid = np.mean(shape, 0)
        for z in self.list:
            if z["kind"] in MARGIN and distance(z["shape"], mid[None])[0] < 0.3:
                return None
        return self.add(shape, kind, name, by="robot")

    # ------------------------------------------------------------------ for the robot
    def guard(self, outline, sure=0.0):
        """A test for base poses. outline: (x0, x1, half width) of the base in its own frame, or points (n, 2). sure: m that its own place may be off."""
        zs = [z for z in self.list if z["kind"] in MARGIN]
        if not zs:
            return None
        return Guard(zs, outline, sure)

    def dry(self, p, near=0.0):
        """Which of the points (n, 2) lie in a zone to keep dry, or within `near` metres of one. The mopping chore asks when it plans its strokes."""
        out = np.zeros(len(p), bool)
        for z in self.list:
            if z["kind"] == "keep_dry":
                out |= distance(z["shape"], p) <= near
        return out

    def holds(self, p):
        """The zone that a thing at p lies in, or None."""
        return next((z for z in self.list if z["kind"] in MARGIN and distance(z["shape"], np.asarray(p, float)[None, :2])[0] <= 0), None)


def distance(shape, p):
    """From points (n, 2) to the line or outline, m: 0 inside an outline."""
    s, p = np.asarray(shape, float), np.asarray(p, float)
    a, b = (s, np.roll(s, -1, 0)) if len(s) > 2 else (s[:1], s[1:])
    d = b - a
    t = np.clip(((p[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0, 1)
    out = np.linalg.norm(p[:, None] - a - t[..., None] * d, axis=-1).min(1)
    if len(s) > 2:
        up = (a[:, 1] > p[:, None, 1]) != (b[:, 1] > p[:, None, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (b[:, 0] - a[:, 0]) * (p[:, None, 1] - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0]
        out[(up & (p[:, None, 0] < x)).sum(1) % 2 == 1] = 0.0
    return out


class Guard:
    def __init__(self, zones, outline, sure=0.0):
        self.zones, self.sure = zones, sure
        if len(outline) == 3 and np.ndim(outline) == 1:
            x0, x1, w = outline
            u, v = np.linspace(x0, x1, 12), np.linspace(-w, w, 8)
            outline = np.vstack([np.c_[u, np.full(12, w)], np.c_[u, np.full(12, -w)], np.c_[np.full(8, x0), v], np.c_[np.full(8, x1), v], [[(x0 + x1) / 2, 0]]])
        self.p = np.asarray(outline, float)

    def room(self, x, y, yaw):
        """(m to spare beyond the margin, zone) of the nearest zone."""
        c, s = math.cos(yaw), math.sin(yaw)
        p = self.p @ np.array([[c, s], [-s, c]]) + [x, y]
        return min(((float(distance(z["shape"], p).min()) - MARGIN[z["kind"]] - self.sure, z["id"], z) for z in self.zones))[::2]

    def __call__(self, x, y, yaw):
        m, z = self.room(x, y, yaw)
        return z if m < 0 else None


def outline_of(m, d, base) -> np.ndarray:
    """The edge of everything that is fixed to the simulated robot's base, seen from above, in the base's own frame: (n, 2). base: (x, y, yaw)."""
    import cv2

    root = m.body_weldid[m.body("base_link").id]
    pts = []
    for g in range(m.ngeom):
        if m.body_weldid[m.geom_bodyid[g]] == root and (m.geom_contype[g] or m.geom_conaffinity[g]):
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h + c
            pts.append((box @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, :2])
    c, s = math.cos(base[2]), math.sin(base[2])
    p = (np.vstack(pts) - base[:2]) @ np.array([[c, -s], [s, c]])
    hull = cv2.convexHull(p.astype(np.float32))[:, 0].astype(float)
    nxt = np.roll(hull, -1, 0)
    n = np.maximum(1, np.ceil(np.hypot(*(nxt - hull).T) / 0.05).astype(int))
    return np.vstack([a + np.linspace(0, 1, k, endpoint=False)[:, None] * (b - a) for a, b, k in zip(hull, nxt, n)])
