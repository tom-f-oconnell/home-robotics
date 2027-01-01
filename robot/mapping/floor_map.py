"""A floor map from depth pictures: where the floor is bare, where something stands or lies on it, and what hasn't been seen.

Each picture is kept as a short list of floor cells seen from where it was taken, so that the whole map can be drawn again
when the SLAM moves the pictures. Heights are measured from the floor each picture itself shows, which takes out most of the
camera's mounting error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL = 0.05
TOP = 1.95  # m: higher things are passed under
LOW = 0.010  # m: what is lower than this is taken for bare floor, close by; further off it has to be higher
UNKNOWN, FREE, TAKEN = 0, 1, 2


@dataclass
class View:
    """What one picture says about the floor, in the robot's frame when it was taken."""
    xy: np.ndarray  # (n, 2)
    bare: np.ndarray  # (n,) weight for "bare floor"
    stuff: np.ndarray  # (n,) weight for "something there"
    top: np.ndarray  # (n,) highest thing seen there, m


def points(depth, f, cam, step=3, far=4.5):
    """(points in the robot's frame, distance along the view axis)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth[::step, ::step]
    ok = (z > 0.2) & (z < far)
    z = z[ok]
    p = np.stack([(u[ok] - w / 2 + 0.5) / f * z, (v[ok] - h / 2 + 0.5) / f * z, z], -1)
    return p @ cam[1].T + cam[0], z


def level(p, z, seed=0):
    """Heights above the floor in this picture: fits z = a + bx + cy to what is near 0."""
    near = (np.abs(p[:, 2]) < 0.06) & (z < 3.5)
    if near.sum() < 400:
        return p[:, 2]
    q = p[near]
    A, w, x = np.c_[np.ones(len(q)), q[:, :2]], 1 / z[near] ** 2, np.zeros(3)
    for k in range(8):
        r = q[:, 2] - A @ x
        g = np.abs(r) < (0.04 if k < 2 else 0.018)
        # a light pull towards what the camera's place says, for when only a strip of floor is in view
        x = np.linalg.solve((A[g] * w[g, None]).T @ A[g] + np.diag([1e-1, 30, 30]), (A[g] * w[g, None]).T @ q[g, 2])
    return p[:, 2] - (x[0] + p[:, :2] @ x[1:])


def view(depth, f, cam, body, fB=66.0) -> View:
    """body: (x0, x1, y) the robot's own outline, whose points are left out. fB: focal length in px times the two
    cameras' distance in m, which sets how rough the depth is."""
    p, z = points(depth, f, cam)
    hgt = level(p, z)
    rough = 0.35 * z**2 / fB  # m along the ray, 1 sigma
    down = np.abs(p[:, 2] - cam[0][2]) / np.linalg.norm(p - cam[0], axis=1)
    tol = 0.014 + 3.0 * rough * down
    own = (p[:, 0] > body[0] - 0.05) & (p[:, 0] < body[1] + 0.05) & (np.abs(p[:, 1]) < body[2] + 0.05)
    keep = ~own & (hgt < TOP) & (hgt > -3 * tol - 0.03)
    p, z, hgt, tol = p[keep], z[keep], hgt[keep], tol[keep]
    k = np.floor(p[:, :2] / CELL).astype(int)
    key, inv, n = np.unique(k[:, 0] * 10000 + k[:, 1], return_inverse=True, return_counts=True)
    high = hgt > tol
    nh = np.bincount(inv, high, len(key))
    top = np.zeros(len(key))
    np.maximum.at(top, inv, np.where(high, hgt, 0))
    zz = np.bincount(inv, z, len(key)) / n
    cx = np.round(key / 10000).astype(int)
    xy = np.c_[cx, key - cx * 10000] * CELL + CELL / 2
    full = (zz < 1.5) * 4 + 8 * (1.5 / np.maximum(zz, 1.5)) ** 3  # points a cell should have at that distance, roughly
    # a few stray points aren't a thing; a cell where a fifth of them stand up is
    is_thing = (nh >= np.maximum(3, 0.2 * n)) & (nh >= 0.15 * full)
    # low things: their points are each within the noise, but together they aren't (the noise of neighbours is alike: n / 6)
    mean, sd = np.bincount(inv, hgt, len(key)) / n, np.bincount(inv, rough * down, len(key)) / n
    low = (mean > LOW + 3 * sd / np.sqrt(np.maximum(n / 6, 1))) & (n >= 6) & (n >= 0.4 * full)
    top = np.where(low & ~is_thing, np.maximum(top, mean), top)
    is_thing |= low
    w = np.clip(1.5 / zz, 0.25, 1.5) * np.minimum(n / np.maximum(full, 1), 1)
    return View(xy, np.where(is_thing, 0, w), np.where(is_thing, w, 0), np.where(is_thing, top, 0))


class FloorMap:
    def __init__(self, size=30.0):
        self.x0 = self.y0 = -size / 2
        self.n = int(size / CELL)
        self.views = {}  # number of the picture -> View
        self.clear = []  # (x, y, r) in the map: taken as bare from the start
        self.felt = []  # (x, y) on the map where the robot ran into something it hadn't seen
        self._done = {}
        self.bare = np.zeros((self.n, self.n), np.float32)
        self.stuff = np.zeros_like(self.bare)
        self.top = np.zeros_like(self.bare)

    def cell(self, p):
        return np.floor((np.asarray(p)[..., :2] - [self.x0, self.y0]) / CELL).astype(int)

    def centre(self, ix, iy):
        return self.x0 + (np.asarray(ix) + 0.5) * CELL, self.y0 + (np.asarray(iy) + 0.5) * CELL

    def add(self, k, v: View):
        self.views[k] = v

    def draw(self, poses: dict):
        """The map with every picture at its present place. Redrawn in full only when a picture has moved by over 1 cm or 0.3 degrees."""
        poses = {k: p for k, p in poses.items() if k in self.views}
        moved = any(k not in poses or np.hypot(*(poses[k] - q)[:2]) > 0.01 or abs(poses[k][2] - q[2]) > 0.005 for k, q in self._done.items())
        if moved:
            self.bare[:], self.stuff[:], self.top[:] = 0, 0, 0
            self._done = {}
        for k, q in poses.items():
            if k in self._done:
                continue
            v, c, s = self.views[k], np.cos(q[2]), np.sin(q[2])
            xy = np.c_[q[0] + c * v.xy[:, 0] - s * v.xy[:, 1], q[1] + s * v.xy[:, 0] + c * v.xy[:, 1]]
            i = self.cell(xy)
            ok = ((i >= 0) & (i < self.n)).all(1)
            i = i[ok]
            np.add.at(self.bare, (i[:, 1], i[:, 0]), v.bare[ok])
            np.add.at(self.stuff, (i[:, 1], i[:, 0]), v.stuff[ok])
            np.maximum.at(self.top, (i[:, 1], i[:, 0]), v.top[ok])
            self._done[k] = q.copy()
        return self.state()

    def state(self) -> np.ndarray:
        import cv2

        tot = self.bare + self.stuff
        st = np.zeros(tot.shape, np.uint8)
        st[(self.bare > 0.3)] = FREE
        # drawing turned pictures on a grid leaves pinholes: a cell with bare floor on nearly all sides is bare
        ring = cv2.boxFilter((st == FREE).astype(np.float32), -1, (3, 3), normalize=False)
        st[(st == UNKNOWN) & (ring >= 6) & (self.stuff < 0.2)] = FREE
        st[(self.stuff > 0.4) & (self.stuff > 0.30 * tot)] = TAKEN
        gx, gy = self.centre(*np.meshgrid(np.arange(self.n), np.arange(self.n)))
        for x, y, r in self.clear:
            st[(np.hypot(gx - x, gy - y) < r) & (st == UNKNOWN)] = FREE
        for x, y in self.felt:
            st[np.hypot(gx - x, gy - y) < 0.06] = TAKEN
        return st
