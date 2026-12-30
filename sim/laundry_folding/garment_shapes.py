"""Outlines of many garments, flat and partly folded, to train the network that finds a
garment's six points from its outline (train_points.py; used by robot/vision/garment.py).

The six points are the usual ones (garments.py), but put where a picture shows them, on the
outline: LeHome's lie 1 to 3 cm further in (more on an adult garment), at a distance that
differs from garment to garment, and FoldNet's sleeve point is the cuff's lower corner.
  tops      p0 p1 shoulder seam at the top edge, p2 p3 middle of the cuff, p4 p5 hem corners
  trousers  p0 p1 waistband corners, p2 p3 outer seam level with the crotch, p4 p5 outer cuff corners

Folding is done on "paper" as in paper_fold.py: the cloth beyond a line is mirrored over it.
After a fold, a body corner that was folded in counts as lying where the fold line now makes
the new corner, and a sleeve or leg end that was folded in is no longer asked for.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import foldnet
import garments as G


def _top(v, x, w):
    near = np.abs(v[:, 0] - x) < w
    return v[near, 1].max()


def on_outline(kind, v, p):
    """The six points p (LeHome's, garment frame, collar or waistband toward +y) moved to the outline."""
    v, p = v[:, :2], np.array(p, float)[:, :2]
    size = np.linalg.norm(p[0] - p[4])
    out = p.copy()

    def far(j, d, r):
        near = v[np.linalg.norm(v - p[j], axis=1) < r * size]
        return near[(near @ np.array(d, float)).argmax()]

    for left, s in ((0, -1), (1, 1)):
        out[4 + left] = far(4 + left, (s, -1), 0.25)
        if kind.startswith("top"):
            out[left] = p[left, 0], _top(v, p[left, 0], 0.02 * size)
            u = (p[2 + left] - p[left]) / np.linalg.norm(p[2 + left] - p[left])
            rel = v - p[2 + left]
            # (a short sleeve's end is close to the body: look only outward of the point)
            near = v[(np.linalg.norm(rel, axis=1) < 0.2 * size) & (s * rel[:, 0] > -0.02 * size)]
            a, n = near @ u, np.array([-u[1], u[0]])
            b = near[a > a.max() - 0.03 * size] @ n
            out[2 + left] = (a.max() - 0.01 * size) * u + 0.5 * (b.min() + b.max()) * n
        else:
            out[left] = far(left, (s, 1), 0.2)
            band = v[(np.abs(v[:, 1] - p[2 + left, 1]) < 0.02 * size) & (s * v[:, 0] > 0)]
            out[2 + left] = s * (s * band[:, 0]).max(), p[2 + left, 1]
    return out


class Shape:
    """A garment as flat triangles with its points; `ok` marks the points still asked for."""

    def __init__(self, kind, v, tris, p):
        self.kind, self.v, self.tris, self.p = kind, np.array(v, float)[:, :2], tris, np.array(p, float)
        self.ok = np.ones(6, bool)
        self.edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]]])

    def copy(self):
        s = object.__new__(Shape)
        s.__dict__ = dict(self.__dict__, v=self.v.copy(), p=self.p.copy(), ok=self.ok.copy())
        return s

    def fold(self, a, b, whole=False):
        """Mirror what lies beyond the line half-way from a to b, on a's side, and hangs together with a."""
        n = (b - a) / np.linalg.norm(b - a)
        mid = 0.5 * (a + b)
        far = (self.v - mid) @ n < 0
        if not whole:
            e = self.edges[far[self.edges].all(1)]
            _, lab = connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(len(far),) * 2), directed=False)
            near = np.linalg.norm(self.v - a, axis=1)
            near[~far] = np.inf
            # front and back may not be joined there: everything close to a
            far &= np.isin(lab, lab[near < near.min() + 0.02])
        hull = self.v[far]
        self.v[far] -= 2 * ((self.v[far] - mid) @ n)[:, None] * n
        for j in range(6):
            d = (self.p[j] - mid) @ n
            if d < 0 and len(hull) and np.linalg.norm(hull - self.p[j], axis=1).min() < 0.05:
                if self.kind.startswith("top") and j in (0, 1, 4, 5) and not whole:
                    self.p[j] -= d * n
                else:
                    self.ok[j] = False

    def mask(self, size=256, margin=6):
        """(picture, points in its pixels): up in the picture is the garment's +y."""
        lo, hi = self.v.min(0), self.v.max(0)
        k = (size - 2 * margin) / (hi - lo).max()
        c = 0.5 * (lo + hi)
        to = lambda x: (x - c) * [k, -k] + size / 2 - 0.5  # noqa: E731
        im = np.zeros((size, size), np.uint8)
        q = np.round(to(self.v)[self.tris] * 16).astype(np.int32)
        for t in q:
            cv2.fillConvexPoly(im, t, 255, shift=4)
        return cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), to(self.p)


def foldnet_shape(category, index):
    v, f, k = foldnet._read(category, index)
    kind = foldnet.kind_of(category, v, k)
    x = v[:, :2]
    if kind.startswith("top"):
        p = [x[k["l_shoulder"]], x[k["r_shoulder"]], *(0.5 * (x[k[s + "_sleeve_top"]] + x[k[s + "_sleeve_bottom"]]) for s in "lr"),
             x[k["l_corner"]], x[k["r_corner"]]]
    else:
        band = x[np.abs(x[:, 1] - x[k["crotch"], 1]) < 0.02]
        p = [x[k["l_corner"]], x[k["r_corner"]], band[band[:, 0].argmin()], band[band[:, 0].argmax()], x[k["l_leg_o"]], x[k["r_leg_o"]]]
    return Shape(kind, x, f, p)


def lehome_shape(kind, asset, size="adult"):
    g = G.load(kind, rel=G.ASSETS[kind][asset], size=size)
    return Shape(kind, g.vertices, g.triangles, on_outline(kind, g.vertices, g.vertices[g.check_points]))


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def vary(s: Shape, rng) -> Shape:
    """Another cut, laid down another way: body wider or longer, sleeves longer, shorter and turned, legs spread."""
    s = s.copy()
    k = rng.uniform(0.8, 1.25, 2)
    s.v, s.p = s.v * k, s.p * k
    both = rng.normal(0, 1, 2)
    for left, sg in ((0, -1), (1, 1)):
        own = rng.normal(0, 1, 2)
        if s.kind.startswith("top"):
            a, hem = s.p[left], s.p[4 + left]
            turn = -sg * np.clip(np.radians(20 + 16 * both[0] + 7 * own[0]), np.radians(-15), np.radians(60))  # hanging down more
            u = (a - hem) / np.linalg.norm(a - hem)
            out = np.array([u[1], -u[0]]) * sg
            grow = np.clip(1 + 0.2 * both[1], 0.6, 1.5) - 1
            arm = (s.p[2 + left] - a) / np.linalg.norm(s.p[2 + left] - a)

            def bend(x):
                w = _smooth(((x - a) @ out) / 0.06)[:, None]
                y = x + w * grow * np.maximum((x - a) @ arm, 0)[:, None] * arm
                c, q = np.cos(turn * w[:, 0]), np.sin(turn * w[:, 0])
                r = y - a
                return np.c_[c * r[:, 0] - q * r[:, 1], q * r[:, 0] + c * r[:, 1]] + a
        else:
            turn = np.clip(np.radians(sg * 5 * both[0] + 3 * own[0]), np.radians(-14), np.radians(14))
            a = s.p[2 + left]

            def bend(x):
                w = _smooth((a[1] - x[:, 1]) / 0.15) * (sg * x[:, 0] > 0)
                r = x - a
                c, q = np.cos(turn * w), np.sin(turn * w)
                return np.c_[c * r[:, 0] - q * r[:, 1], q * r[:, 0] + c * r[:, 1]] + a
        s.v, s.p = bend(s.v), bend(s.p)
    # nothing lies perfectly straight: bend the whole garment a little
    f, ph, am = rng.uniform(2, 7), rng.uniform(0, 6.3, 2), rng.normal(0, 0.008, 2)
    for x in (s.v, s.p):
        x += np.c_[am[0] * np.sin(f * x[:, 1] + ph[0]), am[1] * np.sin(f * x[:, 0] + ph[1])]
    return s


STAGES = {"top": ("flat", "flat", "one sleeve", "both sleeves", "one side", "both sides", "hem", "hem and a side"),
          "pant_long": ("flat", "flat", "one leg", "one leg"), "pant_short": ("flat",)}


def folded(s: Shape, stage: str, rng) -> Shape:
    """The garment after `stage`, folded about as one of our routines would."""
    s = s.copy()
    p = s.p.copy()
    j = int(rng.integers(2))  # which side goes first
    wide = np.linalg.norm(p[4] - p[5])

    def inward(i):
        u = p[i] - p[4 + i]
        n = np.array([-u[1], u[0]]) / np.linalg.norm(u)
        return n if n @ (p[5 - i] - p[4 + i]) > 0 else -n

    def sleeve(i):
        end = p[2 + i] + 0.02 * (p[i] - p[2 + i])
        if rng.random() < 0.5:  # to the middle of the body
            b = 0.25 * (p[0] + p[1] + p[4] + p[5]) + rng.normal(0, 0.05, 2)
        else:  # over the body's side
            n = inward(i)
            out = (p[i] - end) @ n
            b = end + (out + min(out, 0.6 * wide)) * n + rng.normal(0, 0.02, 2)
        s.fold(end, b)

    def side(i):
        n, a = inward(i), rng.uniform(0.18, 0.42) * wide
        m = 0.5 * (p[4] + p[5]) - a * n  # on the fold line, a from the middle
        c = 0.5 * (p[4 + i] + p[i])
        s.fold(c, c + 2 * ((m - c) @ n) * n)  # the sleeve goes with the strip
        s.ok[2 + i] = False

    if stage in ("one sleeve", "both sleeves"):
        sleeve(j)
        if stage == "both sleeves":
            sleeve(1 - j)
    elif stage in ("one side", "both sides"):
        side(j)
        if stage == "both sides":
            side(1 - j)
    elif stage.startswith("hem"):
        a, b = 0.5 * (p[4] + p[5]), 0.5 * (p[0] + p[1])
        b = b + rng.uniform(0, 0.12) * (a - b)
        mid, n = 0.5 * (a + b), (b - a) / np.linalg.norm(b - a)
        far = (s.v - mid) @ n < 0
        # sleeves that hang below the line stay (nobody holds them)
        for i, sg in ((0, -1), (1, 1)):
            far &= ~((s.v - p[4 + i]) @ inward(i) < -0.03)
        s.v[far] -= 2 * ((s.v[far] - mid) @ n)[:, None] * n
        s.ok[4:] = False
        if stage == "hem and a side":
            side(j)
            s.ok[4:] = False
    elif stage == "one leg":
        b = p[j] + rng.uniform(0, 0.06) * (p[4 + j] - p[j]) + rng.normal(0, 0.015, 2)
        s.fold(p[4 + j], b)
        s.ok[2 + j] = s.ok[4 + j] = False
    return s
