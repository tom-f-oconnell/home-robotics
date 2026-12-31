"""Finding dishes that stand in a dishwasher rack, from pictures by the head camera.

locate.py needs a dish that lies or stands free on a flat surface. In a rack, plates stand on edge,
half hidden by each other, among wires. But a rack leaves few ways to stand: a plate on its rim,
facing left or right, and a cup or bowl upside down. So every known shape is slid over the rack, and
kept where its outline falls on edges in the picture that run the same way (the measure leaning.py
uses for cutlery). Where the rack is, and how high its floor, comes from the map of the kitchen.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .leaning import _rot, _View

RIM = 72  # points round a circle
THICK = 0.004  # half of it, of the chef knife's blade; its handle is 1.6 times that


@dataclass
class InRack:
    type: str
    pos: np.ndarray  # world, body origin as in sim/dish_unloading/items.py
    R: np.ndarray
    score: float  # share of the outline that lies on an edge, 0 to 1
    own: float = 0.0  # the same without edges that belong to dishes found before it


@lru_cache(None)
def _circle(r, z, n=RIM):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, float(z))], 1)


def _surface(c):
    """Points spread over the outside of a dish, and the way each faces."""
    P, N = [], []
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    e = np.c_[np.cos(a), np.sin(a), 0 * a]
    if c.kind == "plate":
        r, t = c.dims
        for s in (-1, 1):
            for q in np.linspace(0.15, 0.95, 7):
                P.append(e * r * q + [0, 0, s * t / 2]), N.append(np.tile([0.0, 0, s], (48, 1)))
        P.append(e * r), N.append(e)
    else:
        rb, rt, h, _ = c.dims
        for z in np.linspace(0.08, 0.92, 9):
            P.append(e * (rb + (rt - rb) * z) + [0, 0, h * z]), N.append(e * h - [0, 0, rt - rb])
        for q in (0.3, 0.6, 0.9):
            P.append(e * rb * q), N.append(np.tile([0.0, 0, -1], (48, 1)))
    N = np.concatenate(N)
    return np.concatenate(P), N / np.linalg.norm(N, axis=1, keepdims=True)


def rack_lines(m, body):
    """What a rack looks like, as lines in its own axes: (start, end, radius, wall normals or None).
    From the map of the kitchen: wires are capsules, walls are boxes."""
    import mujoco

    out = []
    b = m.body(body).id
    for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
        p, R = m.geom_pos[g], np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R, h = R.reshape(3, 3), m.geom_size[g]
        kind = int(m.geom_type[g])
        if kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            out.append((p - R[:, 2] * h[1], p + R[:, 2] * h[1], h[0], None))
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            for ax in range(3):
                i, j = [k for k in range(3) if k != ax]
                for si in (-1, 1):
                    for sj in (-1, 1):
                        c = p + si * h[i] * R[:, i] + sj * h[j] * R[:, j]
                        out.append((c - R[:, ax] * h[ax], c + R[:, ax] * h[ax], 0.0, np.stack([si * R[:, i], sj * R[:, j]])))
    return out


def line_up(views, lines, rack, sd=(0.004, 0.006), drive=0.003):
    """Corrects where the robot thinks its camera is, by where the rack shows in the pictures. The camera's
    mounting is known to a few mm and tenths of a degree (sd: m, rad); at 1 m that shifts everything by a cm.
    That error is the same in every picture, so one correction is sought for all of them, and besides it how
    far off the robot stood in each (drive: m, level). Changes view.f. Returns the correction in the camera's
    axes (3 lengths, 3 angles), then x and y in the room for each picture."""
    from dataclasses import replace

    from scipy.optimize import least_squares

    o, Ro = rack
    first = [v.f for v in views]
    alone = [line_up([v], lines, rack, sd, drive) for v in views] if len(views) > 1 else []
    for v, f in zip(views, first):
        v.f = f
    edges = []
    for f in first:
        P, D = [], []
        for a, b, r, n in lines:
            a, b = o + Ro @ a, o + Ro @ b
            L = np.linalg.norm(b - a)
            if L < 0.02:
                continue
            way = (b - a) / L
            p = a + np.linspace(0.0, 1.0, max(3, int(L / 0.012)))[:, None] * (b - a)
            if n is None:  # a wire's two sides, as the camera sees them
                side = np.cross(way, f.pos - p)
                side /= np.linalg.norm(side, axis=1, keepdims=True)
                p = np.r_[p + r * side, p - r * side]
            else:
                p = p[(np.einsum("fi,ki->kf", n @ Ro.T, f.pos - p) > 0).any(1)]
            P.append(p), D.append(np.tile(way, (len(p), 1)))
        P, D = np.concatenate(P), np.concatenate(D)
        k = len(P) // 1500 + 1
        edges.append((P[::k], D[::k]))
    n = sum(len(P) for P, _ in edges)
    pull, each = np.sqrt(n) * 0.05, np.r_[np.repeat(sd, 3), np.full(2 * len(views), drive)]

    def move(q):
        for k, (v, f) in enumerate(zip(views, first)):
            v.f = replace(f, pos=f.pos + f.R @ q[:3] + np.r_[q[6 + 2 * k:8 + 2 * k], 0], R=f.R @ _rot(q[3:6]))

    def res(q, thin=1):
        move(q)
        return np.concatenate([np.sqrt(1 - np.exp(-(v.off(P[::thin], D[::thin]) / s) ** 2)) * np.sqrt(thin)
                               for v, (P, D) in zip(views, edges)] + [pull * q / each])

    def solve(q, steps):
        nonlocal s

        for s in steps:
            q = least_squares(res, q, jac=jac, x_scale=each, max_nfev=12).x
        return float((res(q) ** 2).sum()), q

    def jac(q):
        return np.stack([(res(q + e) - res(q - e)) / 6e-4 for e in np.eye(len(q)) * 3e-4], 1)

    # Wires repeat every 25 mm, and lining up one wire off looks good too: start from turns all round,
    # and keep the one that fits best in the end.
    s, starts = 5.0, []
    for a in np.arange(-4, 5) * 0.004:
        for b in np.arange(-4, 5) * 0.004:
            q = np.zeros(6 + 2 * len(views))
            q[3:5] = a, b
            starts.append((float((res(q, 5) ** 2).sum()), a, b, q))
    starts.sort(key=lambda k: k[0])
    apart = []
    for k in starts:
        if all(max(abs(k[1] - o[1]), abs(k[2] - o[2])) > 0.0061 for o in apart):
            apart.append(k)
    cost, q = min((solve(k[3], (5.0, 2.5)) for k in apart[:3]), key=lambda k: k[0])
    # One of the pictures can settle a few mm off, and then nothing fits in it. So start again from what each
    # picture says by itself.
    for f in alone:
        t = np.r_[f[:6], np.zeros(2 * len(views))]
        for k in range(len(views)):
            near = []
            for x in np.arange(-3, 4) * 0.003:
                for y in np.arange(-3, 4) * 0.003:
                    t[6 + 2 * k:8 + 2 * k] = x, y
                    near.append((float((res(t, 5) ** 2).sum()), x, y))
            t[6 + 2 * k:8 + 2 * k] = min(near)[1:]
        other = solve(t, (2.5,))
        if other[0] < 0.995 * cost:  # less than that says nothing about which is right
            cost, q = other
    move(q)
    return q


def _drawn(view, lines, rack):
    """The rack's own lines in the picture, like RackFinder.outline: points, directions, weights."""
    o, Ro = rack
    out = []
    for a, b, r, n in lines:
        a, b = o + Ro @ a, o + Ro @ b
        L = np.linalg.norm(b - a)
        if L < 0.02:
            continue
        way = (b - a) / L
        p = a + np.linspace(0, 1, max(3, int(L / 0.003)))[:, None] * (b - a)
        sides = [p]
        if n is None:
            s = np.cross(way, view.f.pos - p)
            s /= np.linalg.norm(s, axis=1, keepdims=True)
            sides = [p + r * s, p - r * s]
        for q in sides:
            uv = view.f.project(q)
            d = np.gradient(uv, axis=0)
            out.append(np.c_[uv, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9), np.ones(len(uv))])
    return np.concatenate(out)


LEANS = (-0.25, -0.12, 0.12, 0.25)  # how far a plate leans on another tine than its own, rad


class RackFinder:
    def __init__(self, catalogue: dict, floor=0.003):
        """catalogue: type -> object with .kind, .dims and .handle. floor: height of what dishes stand on
        above the rack's origin."""
        self.cat = {t: c for t, c in catalogue.items() if c.kind in ("plate", "hollow") or t == "chef_knife"}
        self.floor = floor

    # ---------------------------------------------------------------- shapes
    def stand(self, t, x, y, lean=0.0, turn=0.0, nod=0.0, up=0.0):
        """(position, rotation) in the rack's axes. A plate's face points along x, leaned by `lean`
        and turned about the vertical by `turn`; a cup is upside down, its handle at `turn`."""
        c = self.cat[t]
        ct, st = np.cos(turn), np.sin(turn)
        Rz = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1.0]])
        if c.kind == "plate":
            r = c.dims[0]
            n = np.array([np.cos(lean), 0.0, np.sin(lean)])
            u = np.array([-np.sin(lean), 0.0, np.cos(lean)])
            R = Rz @ np.stack([np.cross(u, n), u, n], 1)
            foot = np.array([x, y, self.floor + up])
            return foot + Rz @ (r * u), R
        if c.kind == "cutlery":  # flat on the wires, the blade's end at `turn`
            return np.array([x, y, self.floor + up + THICK * 1.6]), _rot(np.array([nod, lean, 0.0])) @ Rz
        R = _rot(np.array([nod, lean, 0.0])) @ Rz @ np.diag([1.0, -1.0, -1.0])
        return np.array([x, y, self.floor + up + c.dims[2]]), R

    def outline(self, frame, t, pos, R, px=3.0):
        """Points (n, 2) on the outline in the picture, and the way it runs there (n, 2)."""
        import cv2

        c = self.cat[t]
        proj = lambda p: frame.project(p @ R.T + pos)  # noqa: E731
        curves = []

        def add(uv, w=1.0):
            uv = np.concatenate([uv, uv[:1]])
            d = np.hypot(uv[1:, 0] - uv[:-1, 0], uv[1:, 1] - uv[:-1, 1])
            at = np.zeros(len(uv))
            at[1:] = np.cumsum(d + 1e-6)
            n = max(8, int(at[-1] / px))
            m = (np.arange(n) + 0.5) / n * at[-1]
            k = np.clip(np.searchsorted(at, m) - 1, 0, len(at) - 2)
            way = (uv[k + 1] - uv[k]) / (at[k + 1] - at[k])[:, None]
            out = np.empty((n, 5))
            out[:, :2] = uv[k] + way * (m - at[k])[:, None]
            out[:, 2:4], out[:, 4] = way, w * at[-1] / n
            curves.append(out)

        eye = (frame.pos - pos) @ R
        if c.kind == "plate":
            r, th = c.dims
            faces = [_circle(r, s * th / 2) for s in (-1, 1)]
            hull = cv2.convexHull(proj(np.concatenate(faces)).astype(np.float32))[:, 0].astype(float)
            add(hull)
            add(proj(faces[int(eye[2] > 0)]), w=0.5)  # the edge of the face towards the camera
        elif c.kind == "cutlery":
            L, wh, wd, lh = c.dims
            for lo, hi, w, th in ((-L / 2, L / 2 - lh, wh / 2, THICK * 1.6), (L / 2 - lh, L / 2, wd / 2, THICK)):
                q = np.array([[a, b, z] for a in (lo, hi) for b in (-w, w) for z in (-th, th)])
                add(cv2.convexHull(proj(q).astype(np.float32))[:, 0].astype(float))
        else:
            rb, rt, h, _ = c.dims
            hull = cv2.convexHull(proj(np.r_[_circle(rb, 0), _circle(rt, h)]).astype(np.float32))[:, 0].astype(float)
            add(hull)
            if eye[2] < 0:  # the base, now on top
                add(proj(_circle(rb, 0)), w=0.5)
            if c.handle:
                q = np.array([[a, b, z] for a in (rt - 0.004, rt + 0.040) for b in (-0.006, 0.006) for z in (h / 2 - 0.03, h / 2 + 0.03)])
                hh = cv2.convexHull(proj(q).astype(np.float32))[:, 0].astype(float)
                n0 = len(curves)
                add(hh)
                body = hull.astype(np.float32).reshape(-1, 1, 2)
                curves[n0:] = [k[[cv2.pointPolygonTest(body, (float(p[0]), float(p[1])), False) < 0 for p in k]] for k in curves[n0:]]
        return np.concatenate(curves)

    def _off(self, v, c):
        """Distance in px from outline points to a picture edge that runs the same way."""
        from .leaning import BINS, FAR

        u, w = c[..., 0] - v.o[0], c[..., 1] - v.o[1]
        b = np.round((np.arctan2(c[..., 3], c[..., 2]) % np.pi) / np.pi * BINS).astype(int) % BINS
        H, W = v.dt.shape[1:]
        i, j = np.floor(np.clip(w, 0, H - 1.001)).astype(int), np.floor(np.clip(u, 0, W - 1.001)).astype(int)
        a, q = np.clip(w, 0, H - 1.001) - i, np.clip(u, 0, W - 1.001) - j
        t = v.dt
        r = (t[b, i, j] * (1 - a) * (1 - q) + t[b, i + 1, j] * a * (1 - q) + t[b, i, j + 1] * (1 - a) * q + t[b, i + 1, j + 1] * a * q)
        out = (u < 0) | (w < 0) | (u >= W - 1) | (w >= H - 1)
        return np.where(out, FAR, np.minimum(r, FAR))

    def score(self, views, t, pos, R, s=2.0, px=3.0):
        tot = 0.0
        for v in views:
            c = self.outline(v.f, t, pos, R, px)
            tot += (np.exp(-(self._off(v, c) / s) ** 2) * c[:, 4]).sum() / c[:, 4].sum()
        return tot / len(views)

    def depths(self, frame, t, pos, R, tol=0.025):
        """Where depth is known on the dish's outside: the shares measured (nearer than, on, beyond) it,
        and how many points that rests on."""
        if self.cat[t].kind == "cutlery":
            return 0.0, 0.0, 0.0, 0  # flat on the wires: depth can't tell
        P, N = _surface(self.cat[t])
        p, n = P @ R.T + pos, N @ R.T
        to = frame.pos - p
        p = p[np.einsum("ij,ij->i", n, to) > 0.1 * np.linalg.norm(to, axis=1)]
        uv = np.round(frame.project(p)).astype(int)
        h, w = frame.depth.shape
        ok = (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
        d = frame.depth[uv[ok, 1], uv[ok, 0]] - ((p[ok] - frame.pos) @ frame.R[:, 2])
        d = d[np.isfinite(d) & (frame.depth[uv[ok, 1], uv[ok, 0]] > 0)]
        return (np.mean(d < -tol), np.mean(np.abs(d) <= tol), np.mean(d > tol), len(d)) if len(d) else (0.0, 0.0, 0.0, 0)

    # ---------------------------------------------------------------- searching
    def _slide(self, views, t, o, Ro, xs, ys, turns, s, lean=0.0):
        """Scores on a grid: the outline is drawn once every few cm and shifted in between."""
        best = []
        for turn in turns:
            S = np.zeros((len(xs), len(ys)))
            for v in views:
                for i0 in range(0, len(xs), 5):
                    for j0 in range(0, len(ys), 5):
                        ix, jy = range(i0, min(i0 + 5, len(xs))), range(j0, min(j0 + 5, len(ys)))
                        xm, ym = np.mean(xs[ix[0]:ix[-1] + 1]), np.mean(ys[jy[0]:jy[-1] + 1])
                        p, R = self.stand(t, xm, ym, lean, turn)
                        P = o + Ro @ p
                        c = self.outline(v.f, t, P, Ro @ R)
                        mid = v.f.project(P[None])[0]
                        gx, gy = np.meshgrid(xs[ix[0]:ix[-1] + 1] - xm, ys[jy[0]:jy[-1] + 1] - ym, indexing="ij")
                        q = v.f.project(P + np.stack([gx, gy, 0 * gx], -1).reshape(-1, 3) @ Ro.T) - mid
                        k = np.repeat(c[None], len(q), 0)
                        k[..., :2] += q[:, None]
                        r = (np.exp(-(self._off(v, k) / s) ** 2) * c[:, 4]).sum(1) / c[:, 4].sum()
                        S[ix[0]:ix[-1] + 1, jy[0]:jy[-1] + 1] += r.reshape(gx.shape) / len(views)
            best.append(S)
        return np.stack(best)

    def _polish(self, views, t, o, Ro, q0, rough):
        """rough: a quick approach from a few mm away; else the last mm. q = x, y, lean, turn, nod, up. Lengths in m, angles / 10 (1 mm counts like 0.6 degrees)."""
        from scipy.optimize import minimize

        c = self.cat[t]
        lean = min((0.0, *LEANS), key=lambda a: abs(a / 10 - q0[2])) / 10 if c.kind == "plate" else 0.0
        free = [0, 1, 2, 3, 5] if c.kind == "plate" else [0, 1, 2, 4, 5] + ([3] if c.handle or c.kind == "cutlery" else [])

        def full(z):
            q = np.array(q0, float)
            q[free] += z
            return q

        def pose(q):
            p, R = self.stand(t, q[0], q[1], q[2] * 10, q[3] * 10, q[4] * 10, q[5])
            return o + Ro @ p, Ro @ R

        def loss(z, s):
            q = full(z)
            # dishes hardly lean (a tipped plate: more than expected), and stand on the rack's floor
            prior = ((q[2] - lean) / 0.008) ** 2 + (q[4] / 0.008) ** 2 + (q[5] / 0.004) ** 2 + (0 if c.handle or c.kind == "cutlery" else (q[3] / 0.008) ** 2)
            return -self.score(views, t, *pose(q), s=s, px=6.0 if rough else 3.0) + 0.01 * prior
        z = np.zeros(len(free))
        for s, step, n in ((5.0, 0.004, 60),) if rough else ((2.0, 0.0015, 120),):
            r = minimize(loss, z, args=(s,), method="Nelder-Mead",
                         options=dict(initial_simplex=np.vstack([z] + [z + step * e for e in np.eye(len(z))]), xatol=1e-4, fatol=1e-4, maxiter=n))
            z = r.x
        q = full(z)
        return q, *pose(q)

    def _inside(self, t, along=24, across=5):
        """Points spread over a knife's upper side, away from its outline."""
        L, wh, wd, lh = self.cat[t].dims
        P = np.concatenate([np.stack(np.meshgrid(np.linspace(lo + 0.008, hi - 0.008, along), np.linspace(-0.6, 0.6, across) * w), -1).reshape(-1, 2)
                            for lo, hi, w in ((-L / 2, L / 2 - lh, wh / 2), (L / 2 - lh, L / 2, wd / 2))])
        return np.c_[P, np.full(len(P), THICK)]

    def _bare(self, v, X):
        """Which of the points X (..., 3) are in the picture with no edge near them."""
        if not hasattr(v, "near"):
            v.near = v.dt.min(0)
        u = np.round(v.f.project(X.reshape(-1, 3)) - v.o).astype(int)
        H, W = v.near.shape
        ok = (u >= 0).all(1) & (u[:, 0] < W) & (u[:, 1] < H)
        out = np.zeros(len(u), bool)
        out[ok] = v.near[u[ok, 1], u[ok, 0]] > 1.5
        return out.reshape(X.shape[:-1])

    def plain(self, views, t, pos, R):
        """Share of a knife's inside that no edge crosses: a real one hides the wires below it."""
        P = self._inside(t) @ R.T + pos
        return float(np.mean([self._bare(v, P).mean() for v in views]))

    def _lying(self, views, t, o, Ro, half, step=0.012, keep=12):
        """Places for a knife that lies any way round: a coarse search in one picture, the best in all."""
        xs, ys = (np.arange(-h + 0.04, h - 0.04 + 1e-6, step) for h in half)
        turns = np.arange(48) * np.pi / 24
        S = self._slide(views[:1], t, o, Ro, xs, ys, turns, 6.0)
        inside = self._inside(t, 10, 3)
        for k, a in enumerate(turns):  # places along the wires would crowd out the knife, but it hides them
            at = np.stack([self.stand(t, x, y, turn=a)[0] for x in xs for y in ys])
            P = (at[:, None] + inside @ self.stand(t, 0.0, 0.0, turn=a)[1].T) @ Ro.T + o
            S[k] *= self._bare(views[0], P).mean(1).reshape(len(xs), len(ys))
        reach = self.cat[t].dims[0] / 2 - 0.03  # its ends stay in the rack
        for k, a in enumerate(turns):
            S[k][(np.abs(xs)[:, None] + reach * abs(np.cos(a)) > half[0]) | (np.abs(ys)[None] + reach * abs(np.sin(a)) > half[1])] = -1
        got = []
        while len(got) < 12 * keep and S.max() > 0.2:
            k, i, j = np.unravel_index(S.argmax(), S.shape)
            p, R = self.stand(t, xs[i], ys[j], turn=turns[k])
            p, R = o + Ro @ p, Ro @ R
            got.append((self.score(views, t, p, R, s=6.0) * self.plain(views, t, p, R), t, xs[i], ys[j], float(turns[k]), 0.0))
            for q in (k - 1, k, (k + 1) % len(turns)):
                S[q][(np.abs(xs - xs[i]) < 0.02)[:, None] & (np.abs(ys - ys[j]) < 0.02)[None]] = -1
        return sorted(got, reverse=True)[:keep]

    def own(self, views, f, drawn):
        """The score without the edges that dishes already found account for. The gap between two plates
        looks like a plate, but both its sides belong to its neighbours."""
        from scipy.spatial import cKDTree

        tot = 0.0
        for v, others in zip(views, drawn):
            c = self.outline(v.f, f.type, f.pos, f.R)
            hit = np.exp(-(self._off(v, c) / 2.0) ** 2) * c[:, 4]
            if others:
                o = np.concatenate(others)
                d, i = cKDTree(o[:, :2]).query(c[:, :2])
                hit = np.where((d < 4) & (np.abs((c[:, 2:4] * o[i, 2:4]).sum(1)) > 0.9), 0, hit)
            tot += hit.sum() / c[:, 4].sum()
        return tot / len(views)

    def there(self, views, f, wires):
        """Is it a dish, or do the rack's wires only look like one? By how much of its outline shows, how much
        of that the wires can't account for, and whether depth sees something there. The limits are
        from pictured racks on layouts 0 to 4 (robot/vision/README.md)."""
        kind = self.cat[f.type].kind
        d = np.array([self.depths(v.f, f.type, f.pos, f.R) for v in views])
        n = d[:, 3].sum()
        past = (d[:, 2] * d[:, 3]).sum() / max(n, 1)  # share of it that the view goes straight past
        on = (d[:, 1] * d[:, 3]).sum() / max(n, 1)
        solid = n > 40 and past < 0.5
        beyond = self.own(views, f, wires) if wires else f.score
        if kind == "cutlery":
            return f.score >= 0.45 and beyond >= 0.3 or f.score >= 0.59  # it may lie right along a wire
        if kind == "plate":
            return f.score >= 0.68 and (solid or beyond >= 0.36) or f.score >= 0.6 and n >= 60 and past < 0.3 and on > 0.35
        # depth goes past most of a clear glass, but past all of one that isn't there; or its outline is clear enough
        return f.score >= 0.5 and solid or f.score >= 0.55 and beyond >= 0.42 and past < 0.9 or f.score >= 0.64 and beyond >= 0.48

    def past(self, views, t, pos, R):
        """The share of a dish that the view goes straight past, and from how many points."""
        d = np.array([self.depths(v.f, t, pos, R) for v in views])
        n = d[:, 3].sum()
        return (d[:, 2] * d[:, 3]).sum() / max(n, 1), n

    def worth(self, views, t, pos, R, score):
        """Is this spot worth a closer look? Among wires, a hundred empty spots can score better than a real mug
        in the coarse search. Depth sees something at a mug or bowl, and at part of a clear glass."""
        if self.cat[t].kind == "plate":  # edge-on, depth says little
            return True
        past, n = self.past(views, t, pos, R)
        return past < (0.95 if t == "glass" else 0.5) if n > 40 else score > 0.6

    def find(self, frames, rack, half, types=None, lines=None, start=0.35, step=0.006, known=None, tipped=False):
        """Dishes in a rack at `rack` = (position, rotation) whose floor reaches `half` = (x, y) from its middle.
        lines: rack_lines, to line the pictures up and to tell dishes from
        wires. known: dishes found before; then only those are looked at again.
        tipped: also look for plates that a touch has tipped over to another tine. Takes longer."""
        o, Ro = rack
        box = np.array([[a * half[0], b * half[1], z] for a in (-1, 1) for b in (-1, 1) for z in (0.0, 0.28)])
        views = []
        for f in frames:
            uv = f.project(box @ Ro.T + o)
            views.append(_View(f, (*(uv.min(0) - 20), *(uv.max(0) + 20))))
        if lines:
            self.fix = line_up(views, lines, rack)
        got = []
        for f in known or ():
            p, R = Ro.T @ (f.pos - o), Ro.T @ f.R
            turned = self.cat[f.type].handle or f.type == "chef_knife"
            lean = float(np.arcsin(np.clip(R[2, 2] * np.sign(R[0, 2]), -1, 1))) if self.cat[f.type].kind == "plate" else 0.0
            foot = p - self.cat[f.type].dims[0] * np.array([-np.sin(lean), 0.0, np.cos(lean)]) if lean else p
            got.append((f.score, f.type, foot[0], p[1], float(np.arctan2(R[1, 0], R[0, 0])) if turned else 0.0, lean))
        for t in () if known is not None else types or self.cat:
            c = self.cat[t]
            if c.kind == "cutlery":
                got += self._lying(views, t, o, Ro, half)
                continue
            r = max(c.dims[:2]) if c.kind == "hollow" else c.dims[0]
            xs = np.arange(-half[0] + (0.01 if c.kind == "plate" else r), half[0] - (0.01 if c.kind == "plate" else r) + 1e-6, step)
            ys = np.arange(-half[1] + r, half[1] - r + 1e-6, step)
            if not len(xs) or not len(ys):
                continue
            for lean in (0.0, *LEANS) if tipped and c.kind == "plate" else (0.0,):
                top = self._slide(views, t, o, Ro, xs, ys, (0.0,), 5.0, lean)[0]
                looked = 0
                while top.max() > start:
                    i, j = np.unravel_index(top.argmax(), top.shape)
                    looked += 1
                    tries = []
                    p, R = self.stand(t, xs[i], ys[j], lean)
                    worth = self.worth(views, t, o + Ro @ p, Ro @ R, top[i, j])
                    for turn in () if not worth else np.arange(8) * np.pi / 4 if c.handle else (0.0,):
                        p, R = self.stand(t, xs[i], ys[j], lean, turn)
                        tries.append((self.score(views, t, o + Ro @ p, Ro @ R, s=5.0), turn))
                    if worth:
                        best = sorted(tries, reverse=True)
                        got += [(float(top[i, j]), t, xs[i], ys[j], float(b[1]), lean) for b in best[:3]]  # which way a handle points shows only once the rest fits
                    near = (np.abs(xs - xs[i]) < (0.009 if c.kind == "plate" else 0.03))[:, None] & (np.abs(ys - ys[j]) < 0.03)[None]
                    top[near] = -1
                    if sum(g[1] == t and g[5] == lean for g in got) >= (36 if c.handle else 16) or looked >= 200:
                        break
        near = []
        for s0, t, x, y, turn, lean in got:
            q, P, R = self._polish(views, t, o, Ro, (x, y, lean / 10, turn / 10, 0.0, 0.0), True)
            near.append((self.score(views, t, P, R), t, q, P, R))
        near.sort(key=lambda k: -k[0])
        some = []
        for k in near:  # most start points end up at the same few places; many fit nowhere
            if k[0] > 0.3 and sum(o[1] == k[1] for o in some) < (28 if tipped else 14) and not any(
                    o[1] == k[1] and np.linalg.norm(o[3] - k[3]) < 0.006 and o[4][:, 0] @ k[4][:, 0] > 0.9 for o in some):
                some.append(k)
        out = []
        for _, t, q, *_ in some:
            q, P, R = self._polish(views, t, o, Ro, q, False)
            out.append(InRack(t, P, R, self.score(views, t, P, R) * (self.plain(views, t, P, R) if self.cat[t].kind == "cutlery" else 1.0)))
        self.views, self.all = views, sorted(out, key=lambda f: -f.score)
        keep = []
        drawn = [[] for _ in views]
        wires = [[_drawn(v, lines, rack)] for v in views] if lines else None
        for f in self.all:
            if all(self.apart(f, k) for k in keep) and self.there(views, f, wires):
                f.own = self.own(views, f, drawn)
                if f.own < 0.6 * f.score:
                    continue
                keep.append(f)
                for v, d in zip(views, drawn):
                    d.append(self.outline(v.f, f.type, f.pos, f.R))
        return keep

    def apart(self, a, b):
        """Could both be there?"""
        ca, cb = self.cat[a.type], self.cat[b.type]
        d = b.pos - a.pos
        if ca.kind == cb.kind == "plate":
            return abs(d @ a.R[:, 2]) > 0.8 * (ca.dims[1] + cb.dims[1]) / 2 or np.linalg.norm(d - (d @ a.R[:, 2]) * a.R[:, 2]) > ca.dims[0] + cb.dims[0] - 0.02
        if "cutlery" in (ca.kind, cb.kind):
            return ca.kind != cb.kind
        r = [c.dims[0] if c.kind == "plate" else max(c.dims[:2]) for c in (ca, cb)]
        return np.hypot(*d[:2]) > 0.8 * sum(r)
