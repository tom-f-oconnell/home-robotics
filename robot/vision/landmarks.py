"""Where the robot stands, from how the furniture on its map shows in a picture.

The robot draws the edges its map says it should see from where it thinks it is (`expect`), and looks for the
pose at which they fall on edges in the picture (`find`). It works for any furniture in the map: counter,
cupboards, the dishwasher's front. Loose things, and what the robot can't be sure of, are left out of the
drawing but still hide what is behind them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .aim import turn_head
from .leaning import _rot, _View


ENOUGH = 1000  # edge points (of at most 1500): with fewer, looks were up to 40 mm wrong and seemed fine
PULL = 0.08  # how much it holds to what it thought, against what the picture shows


@dataclass
class Fix:
    x: float  # the believed base pose is to be moved by this: turned about the base's own axis, then moved
    y: float
    turn: float
    share: float  # of the expected edges that show in the picture within 3 px
    second: float  # cost of the best quite different pose over that of this one: near 1 means it could be either
    edges: int
    sure: bool
    frame: object = None  # the (first) picture with the camera where the furniture says it is


class Landmarks:
    """m: the robot's map (the model it believes). geoms: ids of the ones to go by."""

    def __init__(self, m, camera="head_cam", geoms=(), size=None, tilt=(0.004, np.radians(0.4))):
        from .camera import head_size

        size = size or head_size()
        self.m, self.cam, self.size, self.tilt = m, camera, size, tilt
        self.use = np.zeros(m.ngeom + 1, bool)
        self.use[list(geoms)] = True
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, size[1]), max(m.vis.global_.offheight, size[0])
        # Without edge smoothing: hal's graphics driver blends the numbers of neighbouring objects into numbers of others, or of none.
        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.r = mujoco.Renderer(m, *size)
        m.vis.quality.offsamples = smooth

    def close(self):
        self.r.close()

    def _draw(self, d, what):
        getattr(self.r, f"enable_{what}_rendering")()
        try:
            self.r.update_scene(d, self.cam)
            return self.r.render().copy()
        finally:
            getattr(self.r, f"disable_{what}_rendering")()

    def expect(self, d, most=1500, seed=0, use=None, box=None, smooth=False, foot=False):
        """Edges the map has, seen from where the robot believes its camera to be: points (n, 3) and which way each runs (n, 3),
        both in the room's axes. Not in the picture's: that one comes from a camera mounted a little differently than believed.
        Over a flat face 1 / depth is linear in the picture, so where it bends there is an edge.
        box: (x0, y0, x1, y1), the part of the picture to go through, for a small thing. Much faster.
        smooth: leave out the upright lines on the sides of cylinders, which are only drawn with flat faces.
        foot: also where a thing meets what it stands on or leans against."""
        depth, seg = self._draw(d, "depth").astype(np.float64), self._draw(d, "segmentation")
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        h, w = self.size
        f = (h / 2) / np.tan(np.radians(self.m.cam_fovy[self.m.camera(self.cam).id]) / 2)
        x0, y0 = 0, 0
        if box is not None:
            x0, y0, x1, y1 = np.clip(np.round(box).astype(int), 0, [w, h, w, h]).tolist()
            if min(x1 - x0, y1 - y0) < 20:
                return np.zeros((0, 3)), np.zeros((0, 3))
            depth, geom = depth[y0:y1, x0:x1], geom[y0:y1, x0:x1]
        q = 1 / np.maximum(depth, 1e-3)
        ok = self.use if use is None else use
        use = ok[geom]
        k = 2
        near = np.zeros(depth.shape, bool)
        for ax in (0, 1):
            a, b = np.roll(q, k, ax), np.roll(q, -k, ax)
            bend = a - 2 * q + b
            jump = np.maximum(np.abs(a - q), np.abs(b - q)) > 0.03 * q
            fold = np.abs(bend) > 2.5e-4 * np.maximum(q, 0.3)
            s = np.where((bend < 0) | ~jump, np.abs(bend), 0)  # the far side of a jump is no edge of its own
            top = (s >= np.roll(s, 1, ax)) & (s > np.roll(s, -1, ax)) & (s >= np.roll(s, 2, ax)) & (s > np.roll(s, -2, ax))
            hit = fold & top & (s > 0)
            if foot:
                hit &= use | (~jump & (ok[np.roll(geom, k, ax)] | ok[np.roll(geom, -k, ax)]))
                near |= hit
                continue
            hit &= use
            # both faces of a fold must be furniture: an edge against a dish isn't the furniture's
            for sh in (3, -3):
                o = np.roll(geom, sh, ax)
                hit &= ok[o] | (np.roll(q, sh, ax) < 0.97 * q)
            near |= hit
        near[:6], near[-6:], near[:, :6], near[:, -6:] = False, False, False, False
        v, u = np.nonzero(near)
        if smooth:
            on = geom[v, u]
            side = np.isin(on, np.flatnonzero(self.m.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER))
            z, c = depth[v, u], self.m.camera(self.cam).id
            at = np.c_[(u + x0 + 0.5 - w / 2) / f * z, (v + y0 + 0.5 - h / 2) / f * z, z] @ (d.cam_xmat[c].reshape(3, 3) * [1, -1, -1]).T + d.cam_xpos[c]
            up = np.abs(np.einsum("ij,ij->i", at - d.geom_xpos[on], d.geom_xmat[on][:, 2::3]))
            edge = np.zeros(len(v), bool)
            for dv, du in ((0, 4), (0, -4), (4, 0), (-4, 0)):  # something else, or the far side, close by
                edge |= depth[np.clip(v + dv, 0, depth.shape[0] - 1), np.clip(u + du, 0, depth.shape[1] - 1)] > 1.03 * z
            keep = ~side | edge | (up > self.m.geom_size[on, 1] - 0.006)
            v, u = v[keep], u[keep]
        if len(v) < 50:
            return np.zeros((0, 3)), np.zeros((0, 3))
        # which way the edge runs: from its neighbours in a 13 px window
        import cv2

        n = near.astype(np.float64)
        g = np.arange(-6, 7, dtype=float)
        one = np.ones(13)
        s0 = cv2.sepFilter2D(n, -1, one, one)
        sx, sy = cv2.sepFilter2D(n, -1, g, one) / np.maximum(s0, 1), cv2.sepFilter2D(n, -1, one, g) / np.maximum(s0, 1)
        xx = cv2.sepFilter2D(n, -1, g * g, one) / np.maximum(s0, 1) - sx**2
        yy = cv2.sepFilter2D(n, -1, one, g * g) / np.maximum(s0, 1) - sy**2
        xy = cv2.sepFilter2D(n, -1, g, g) / np.maximum(s0, 1) - sx * sy
        way = 0.5 * np.arctan2(2 * xy, xx - yy)
        line = np.hypot(xx - yy, 2 * xy) > 0.8 * (xx + yy)  # not at corners
        keep = line[v, u] & (s0[v, u] >= 8)
        v, u = v[keep], u[keep]
        if len(v) > most:
            pick = np.random.default_rng(seed).choice(len(v), most, replace=False)
            v, u = v[pick], u[pick]
        z = depth[v, u]
        a = way[v, u]
        # An outline lies between its last pixel and the first one behind it, which is up to k px away and not equally far on
        # all sides. Left as they are, things come out 2 px too small, so too near: 1 cm for a 25 cm jug 1.1 m away.
        du, dv = np.zeros(len(v)), np.zeros(len(v))
        up = np.abs(np.cos(a)) < 0.7
        for n_ in range(k, 0, -1):
            for sh in (-n_, n_):
                x = up & (q[v, u + sh] < 0.97 * q[v, u])
                y = ~up & (q[v + sh, u] < 0.97 * q[v, u])
                du[x], dv[y] = sh - 0.5 * np.sign(sh), sh - 0.5 * np.sign(sh)
        P = np.c_[(u + x0 + du + 0.5 - w / 2) / f * z, (v + y0 + dv + 0.5 - h / 2) / f * z, z]
        c = self.m.camera(self.cam).id
        R = d.cam_xmat[c].reshape(3, 3) * [1, -1, -1]
        return d.cam_xpos[c] + P @ R.T, np.c_[np.cos(a), np.sin(a), 0 * a] @ R.T

    def take(self, d, frame):
        """A picture and the edges expected in it, for find()."""
        return (frame, *self.expect(d))

    def find(self, d, frame, base, sd=(0.02, 0.02, np.radians(1.5))):
        """d: the robot's belief, frame: the picture with the camera's believed pose, base: believed (x, y, turn),
        sd: how far off that may be, 1 sigma. Returns a Fix, or None with too little furniture in view.
        frame may also be a list of what take() gave, from one place with the head turned in between."""
        from scipy.optimize import least_squares

        takes = frame if isinstance(frame, list) else [self.take(d, frame)]
        h, w = self.size
        takes = [(_View(f, (0, 0, w, h)), f, P, D) for f, P, D in takes if len(P)]
        n = sum(len(t[2]) for t in takes)
        if n < 200:
            return None
        o = np.array([base[0], base[1], 0.0])
        sd = np.asarray(sd, float)
        each = np.r_[sd, self.tilt[0], self.tilt[1], self.tilt[1]]
        pull = np.sqrt(n) * PULL

        def place(q, frame):
            """The frame if the base is moved by q[:3], and the camera sits q[3] higher and tilted by q[4:]."""
            c, s = np.cos(q[2]), np.sin(q[2])
            Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            return replace(frame, pos=o + Z @ (frame.pos - o) + [q[0], q[1], q[3]], R=Z @ frame.R @ _rot(np.r_[q[4], 0.0, q[5]]))

        def off(q, thin=1):
            for view, f, *_ in takes:
                view.f = place(q, f)
            return np.concatenate([view.off(P[::thin], D[::thin]) for view, _, P, D in takes])

        def res(q, s, thin=1):
            return np.r_[np.sqrt(1 - np.exp(-(off(q, thin) / s) ** 2)) * np.sqrt(thin), pull * q / each]

        starts = []
        grid = [np.arange(-k, k + 1) * t for k, t in ((int(np.ceil(2.5 * s / t)), t) for s, t in zip(sd, (0.012, 0.012, 0.008)))]
        thin = max(1, n // 300)
        for a in grid[2]:
            for x in grid[0]:
                for y in grid[1]:
                    q = np.array([x, y, a, 0, 0, 0.0])
                    starts.append((float((res(q, 9.0, thin) ** 2).sum()), q))
        starts.sort(key=lambda k: k[0])
        apart = []
        for c, q in starts:
            if all((np.abs(q - o_)[:3] > (0.013, 0.013, 0.009)).any() for o_ in apart):
                apart.append(q)
            if len(apart) == 6:
                break
        ends = []
        for q in apart:
            for s in (9.0, 4.0, 2.0):
                q = least_squares(res, q, args=(s,), x_scale=each, max_nfev=12, diff_step=1e-3 / np.maximum(np.abs(q), 1e-2) * 0.3).x
            ends.append((float((res(q, 2.0) ** 2).sum()), q))
        ends.sort(key=lambda k: k[0])
        cost, q = ends[0]
        other = min((c for c, p in ends if np.hypot(*(p - q)[:2]) > 0.01 or abs(p[2] - q[2]) > 0.01), default=np.inf)
        share = float((off(q) < 3).mean())
        return Fix(*q[:3], share, other / cost, n, bool(share > 0.45 and other / cost > 1.04 and n >= ENOUGH),
                   place(q, takes[0][1]))

    def line_up(self, d, frame, base, sd=(0.004, 0.004, np.radians(0.3))):
        """The picture with its camera put right by the furniture's edges, for a robot that knows where it stands: the camera sits
        a little differently on the head than it thinks, which shifts all it sees the same way. The picture as it was if unsure."""
        fix = self.find(d, frame, base, sd)
        return fix.frame if fix and fix.sure else frame


    def find_camera(self, d, frames, sd=(0.003, 0.3)):
        """How the camera sits on the head, from the robot's own arms in its pictures: it knows where its hands are, so if they
        show up elsewhere, the camera points elsewhere. frames: pictures of the same moment (d). Returns (shift, turn) in the
        camera's axes, to be applied to the believed pose, or None if too little of the arms shows or they don't fit.
        sd: m and degrees, 1 sigma, of what it may be off by."""
        from scipy.optimize import least_squares

        m = self.m
        arms = np.array(["link_r" in m.body(int(b)).name or "link_l" in m.body(int(b)).name for b in m.geom_bodyid] + [False])
        P, D = self.expect(d, use=arms)
        if len(P) < 400:
            return None
        h, w = self.size
        views = [_View(f, (0, 0, w, h)) for f in frames]
        each = np.r_[np.full(3, sd[0]), np.full(3, np.radians(sd[1]))]

        def off(q, thin=1):
            for v, f in zip(views, frames):
                v.f = replace(f, pos=f.pos + f.R @ q[:3], R=f.R @ _rot(q[3:]))
            return np.concatenate([v.off(P[::thin], D[::thin]) for v in views])

        def res(q, s, thin=1):
            return np.r_[np.sqrt(1 - np.exp(-(off(q, thin) / s) ** 2)) * np.sqrt(thin), np.sqrt(len(P) * len(views)) * PULL / 4 * q / each]

        # a mm or a fifth of a degree decides which edge is taken for which (the hands are near), so start from many guesses
        thin = max(1, len(P) // 300)
        cost = lambda q: float((res(q, 5.0, thin) ** 2).sum())
        starts = sorted(np.random.default_rng(0).standard_normal((1200, 6)) * 1.3 * each, key=cost)[:40]
        starts = sorted((least_squares(res, q, args=(6.0, thin), x_scale=each, max_nfev=5, diff_step=3e-2).x for q in starts), key=cost)
        ends = []
        for q in starts[:6]:
            for s in (6.0, 3.0, 2.0):
                q = least_squares(res, q, args=(s,), x_scale=each, max_nfev=10, diff_step=1e-3 / np.maximum(np.abs(q), 1e-2) * 0.3).x
            ends.append((float((res(q, 2.0) ** 2).sum()), q))
        ends.sort(key=lambda e: e[0])
        cost, q = ends[0]
        other = min((c for c, p in ends if np.abs(p[3:] - q[3:]).max() > np.radians(0.15)), default=np.inf)
        share = float((off(q) < 3).mean())
        return (q[:3], q[3:], share, other / cost)

    def find_thing(self, d, frame, body, sd=(0.03, 0.03, np.radians(12)), step=np.radians(8), any_turn=False, foot=False):
        """Where a thing on the map really stands on its surface, if it has been shifted and turned: a Fix whose
        x, y and turn are to be applied to it (turned about its own origin). None if too little of it shows.
        Works for furniture and for loose things (with a free joint), once it's roughly known where they are: sd is how roughly.
        any_turn: it looks the same from all sides, so its turn is left as it is. foot: see expect()."""
        from scipy.optimize import least_squares

        m = self.m
        b = m.body(body).id
        use = np.r_[np.array([_under(m, int(k), b) for k in m.geom_bodyid]), False]
        free = m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
        if free:  # where it is stands in the joint, not in the map
            a = m.jnt_qposadr[m.body_jntadr[b]]
            at, way = d.qpos[a:a + 3], d.qpos[a + 3:a + 7]
        else:
            at, way = m.body_pos[b], m.body_quat[b]
        keep = at.copy(), way.copy()
        o = d.xpos[b].copy()
        sd = np.asarray(sd, float)
        h, w = self.size
        view = None

        def put(q):
            at[:] = keep[0] + [q[0], q[1], 0]
            t = np.zeros(4)
            mujoco.mju_mulQuat(t, np.array([np.cos(q[2] / 2), 0, 0, np.sin(q[2] / 2)]), keep[1])
            way[:] = t
            _kinematics(m, d)

        def fit(q0, wide):
            """Edges drawn with the thing at q0, then slid about."""
            put(q0)
            P, D = self.expect(d, most=700, use=use, box=part, smooth=any_turn, foot=foot)
            if len(P) < 60:
                return None
            c0 = o + [q0[0], q0[1], 0]
            pull = np.sqrt(len(P)) * PULL

            def off(q, thin=1):
                e = q - q0
                Z = _rot(np.array([0, 0, e[2]]))
                return view.off(c0 + (P[::thin] - c0) @ Z.T + [e[0], e[1], 0], D[::thin] @ Z.T)

            def res(q, s, thin=1):
                return np.r_[np.sqrt(1 - np.exp(-(off(q, thin) / s) ** 2)) * np.sqrt(thin), pull * q / sd]

            tries = [q0]
            if wide:
                thin = max(1, len(P) // 150)
                gx, gy = (np.arange(-k, k + 1) * 0.01 for k in np.ceil(2.5 * sd[:2] / 0.01).astype(int))
                got = sorted(((float((res(np.array([x, y, q0[2] + a]), 9.0, thin) ** 2).sum()), x, y, q0[2] + a)
                              for x in gx for y in gy for a in (-step / 4, step / 4)), key=lambda k: k[0])
                tries = [np.array(k[1:]) for k in got[:3]]
            out = []
            for q in tries:
                for s in (9.0, 4.0, 2.0) if wide else (4.0, 2.0):
                    q = least_squares(res, q, args=(s,), x_scale=sd, max_nfev=12, diff_step=3e-4 / np.maximum(np.abs(q), 1e-2)).x
                out.append((float((res(q, 2.0) ** 2).mean()), tuple(q), float((off(q) < 3).mean()), len(P)))
            return min(out)

        try:
            box = _corners(m, d, use[:-1])
            uv = frame.project(box)
            pad = 1.2 * frame.f * np.hypot(*sd[:2]) * 2 / max(1e-3, float(((box - frame.pos) @ frame.R)[:, 2].min()))
            lo, hi = uv.min(0) - pad, uv.max(0) + pad
            if hi[0] < 40 or hi[1] < 40 or lo[0] > w - 40 or lo[1] > h - 40:
                return None
            view, part = _View(frame, (*lo, *hi)), (*(lo - 30), *(hi + 30))
            turns = [0.0] if any_turn else np.arange(-np.ceil(2 * sd[2] / step), np.ceil(2 * sd[2] / step) + 1) * step
            ends = [e for e in (fit(np.array([0, 0, a]), True) for a in turns) if e]
            ends = [e for e in (fit(np.array(e[1]), False) for e in sorted(ends)[:4]) if e]  # drawn again from there
            ends = sorted([e for e in (fit(np.array(e[1]), False) for e in ends) if e])
            if not ends:  # too few edges, from the start or once moved to where it seemed to fit
                return None
            cost, q, share, n = ends[0]
            other = min((e[0] for e in ends if np.hypot(e[1][0] - q[0], e[1][1] - q[1]) > 0.008 or (abs(e[1][2] - q[2]) > 0.05 and not any_turn)),
                        default=np.inf)
            # cut off by the picture's edge, a small thing can slide along and still fit
            put(np.array(q))
            box = _outline(m, d, b)
            uv = frame.project(box)
            whole = np.ptp(box, 0).max() > SMALL or bool((uv > 4).all() and (uv < np.array([w, h]) - 4).all())
            if any_turn:
                q = (q[0], q[1], 0.0)
            return Fix(*q, share, other / cost, n, bool(share > 0.5 and other / cost > 1.04 and whole))
        finally:
            at[:], way[:] = keep
            _kinematics(m, d)


def _kinematics(m, d):
    from belief import kinematics

    kinematics(m, d)


def _under(m, b, top):
    while b > 0 and b != top:
        b = int(m.body_parentid[b])
    return b == top


def _corners(m, d, use):
    out = []
    for g in np.flatnonzero(use):
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        k = c + h * np.array([[i, j, l] for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)])
        out.append(d.geom_xpos[g] + k @ d.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(out)


SMALL = 0.6  # m: what is no longer than this has to be wholly in the picture


def _outline(m, d, b):
    """Points round what shows of a thing: its meshes' own, not the boxes round them, which are too big when tilted."""
    out = [np.zeros((0, 3))]
    for g, k in enumerate(m.geom_bodyid):
        if m.geom_rgba[g, 3] == 0 or not _under(m, int(k), b):
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]: m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            out.append(d.geom_xpos[g] + v[:: max(1, len(v) // 2000)] @ d.geom_xmat[g].reshape(3, 3).T)
        else:
            out.append(_corners(m, d, np.arange(m.ngeom) == g))
    return np.concatenate(out)


def fixed_furniture(m, skip=("knife_block", "organiser")):
    """Geoms of the room to go by: all but the floor, loose things, the robot, and what gets shifted about.
    Door, racks and drawer count where they have been moved to; a rack's own wires don't."""
    out, names = [], {m.body(b).name for b in range(m.nbody)}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        root = int(m.body_rootid[b])
        if (m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or m.body(root).name == "base_link" or m.body(b).name.endswith("_rack")
                or m.body_dofnum[root] == 6 or any(_under(m, b, m.body(k).id) for k in skip if k in names)):
            continue
        out.append(g)
    return out


ROUND = ((0.4, 0.0), (-0.4, 0.0), (0.0, -0.4))  # (pan, tilt) of the head, when the usual picture doesn't tell


class Eyes:
    """Corrects a Belief's place whenever the robot has come somewhere: b.eyes = Eyes(b)."""

    def __init__(self, belief, seed=0, every=0.35):
        from .camera import Camera

        self.b, self.every, self.log = belief, every, []
        # (pan, tilt) of the head for each picture of a look. The OAK-D sees too little furniture at once from the pitch
        # robot's lower camera: with one picture 2 to 5 looks of 13 weren't sure, with a second one further up 0 to 2.
        low = belief.bd.cam_xpos[belief.bm.camera("head_cam").id][2] < 1.6
        two = low and os.environ.get("HOMEBOT_HEAD") == "oakd"
        self.ways = ((0.0, 0.0), (0.0, -0.4)) if two else ((0.0, 0.0),)
        self.camera = Camera(belief.bm, "head_cam", seed=seed, depth="none")  # one ordinary picture will do
        self.marks = Landmarks(belief.bm, geoms=fixed_furniture(belief.bm))

    def close(self):
        self.camera.close(), self.marks.close()

    def aim(self, body, margin=0.09):
        """How far joint_head_tilt has to turn (rad, up is negative) to have a small thing wholly in the picture, with a margin
        for its having been shifted (0.09: 2.5 degrees or so a side). 0 if it is, or if it is too big for that."""
        m, d = self.b.bm, self.b.bd
        c, b = m.camera("head_cam").id, m.body(body).id
        box = _outline(m, d, b)
        if np.ptp(box, 0).max() > SMALL:
            return 0.0
        v = (box - d.cam_xpos[c]) @ d.cam_xmat[c].reshape(3, 3)
        up = np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2]))
        if np.abs(v[:, 1] / -v[:, 2]).max() < np.tan(np.radians(m.cam_fovy[c]) / 2) - margin:
            return 0.0
        return -float((up.min() + up.max()) / 2)

    def calibrate(self):
        """Work out how the camera sits, from the robot's own arms, once per run (tried again at the next look if unsure)."""
        b, name = self.b, self.camera.name
        if name in b.learned or not self.camera.shared:
            return
        got = self.marks.find_camera(b.bd, [self.camera.see(b.bd)])
        sure = bool(got and got[2] > 0.5 and got[3] > 1.01)
        if sure:
            b.learned[name] = got[:2]
            self.marks.tilt = (0.002, np.radians(0.1))  # little is left
        self.log.append(dict(t=round(float(b.d.time), 1), camera=name, sure=sure, share=got and round(got[2], 2)))

    def find(self, body, along=(), sd=(0.03, 0.03, np.radians(12))):
        """Look for a thing that may have been shifted, and correct the map. Returns the Fix, or None."""
        b = self.b
        self.calibrate()
        before = b.off_body(body)
        fix = self.marks.find_thing(b.bd, self.camera.see(b.bd), body, sd)
        if fix and fix.sure:
            b.believe(body, fix.x, fix.y, fix.turn, along)
        k = [1e3, 1e3, np.degrees(1)]
        self.log.append(dict(t=round(float(b.d.time), 1), thing=body, sure=bool(fix and fix.sure), share=fix and round(fix.share, 2),
                             second=fix and round(min(fix.second, 9.9), 2), edges=fix and fix.edges,
                             before=(before * k).round(1).tolist(), after=(b.off_body(body) * k).round(1).tolist()))
        return fix

    def __call__(self, ctrl):
        """True if it has corrected itself. Doesn't look again after a move too short to matter."""
        b = self.b
        if b.since < self.every:
            return False
        before = b.off()
        self.calibrate()
        takes, fix = [], None
        for ways in (self.ways, ROUND) if ctrl else (((0.0, 0.0),),):  # no clear answer: look to both sides and up too, before going on
            for pan, tilt in ways:
                if ctrl:
                    turn_head(ctrl, pan, tilt)
                takes.append(self.marks.take(b.bd, self.camera.see(b.bd)))
            if ctrl:
                turn_head(ctrl, 0.0, 0.0)
            got = look(b, self.marks, takes, believe=False)
            if got and (got.sure or not (fix and fix.sure)):
                fix = got
            if got and got.sure and got.share > 0.6 and got.second > 1.15:
                break
            if not (fix and fix.sure):  # perhaps further off than it thought
                b.unsure = b.unsure * 1.5
        if fix and fix.sure:
            b.set_base(b.at[0] + fix.x, b.at[1] + fix.y, b.at[2] + fix.turn, "furniture")
        self.edges = fix.edges if fix else 0
        self.log.append(dict(t=round(float(b.d.time), 1), at=b.at.round(2).tolist(), sure=bool(fix and fix.sure), pictures=len(takes),
                             share=fix and round(fix.share, 2), second=fix and round(min(fix.second, 9.9), 2),
                             before=[round(float(v), 1) for v in before * [1e3, 1e3, np.degrees(1)]],
                             after=[round(float(v), 1) for v in b.off() * [1e3, 1e3, np.degrees(1)]]))
        return bool(fix and fix.sure)


def look(belief, landmarks, camera, sd=None, why="furniture", believe=True):
    """Take a picture (or, for camera, a list of Landmarks.take) and correct where the robot thinks it stands. Returns the Fix; nothing changes unless it
    is sure."""
    f = camera if isinstance(camera, list) else camera.see(belief.bd)
    fix = landmarks.find(belief.bd, f, belief.at, np.clip(belief.unsure, (0.005, 0.005, 0.005), (0.04, 0.04, 0.05)) if sd is None else sd)
    if believe and fix and fix.sure:
        belief.set_base(belief.at[0] + fix.x, belief.at[1] + fix.y, belief.at[2] + fix.turn, why)
    return fix
