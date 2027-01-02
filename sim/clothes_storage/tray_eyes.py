"""The robot's own idea of the scene while it puts clothes away, from its head camera (tray_put.py --eyes).

`Sight` is a Belief (robot/aharobot/belief.py): a copy of the scene in which things are where the robot has worked out
that they are. The planner and the arms only ever use the copy; the real scene is for the physics and the score.

  its own place     the dresser's and the table's edges, after every drive (vision/landmarks.py)
  the drawer        how far it's open, from its front's edges (`find_drawer`)
  the tray          printed markers on its handle (`look_tray`), on the table and in the hand
  the garment       what differs from a picture of the empty tray, fitted with a fold of the size it folded (`find_garment`)
  clothes in there  drawer_eyes.py

Every picture has the camera's faults and its mounting error (vision/camera.py). Still from the simulator: the arms' angles,
which are exact, the force on the fingertips, whether the hand holds the tray, and the map: the shapes of dresser, table and tray.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "robot"), str(REPO / "robot" / "aharobot"), str(Path(__file__).resolve().parent)]
import belief  # noqa: E402
import dresser as dr  # noqa: E402
from vision import landmarks  # noqa: E402
from vision.camera import Camera, _turn  # noqa: E402

MARKERS = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
_keen = cv2.aruco.DetectorParameters()
_keen.adaptiveThreshWinSizeMin, _keen.adaptiveThreshWinSizeMax, _keen.adaptiveThreshWinSizeStep = 5, 65, 12
KEEN = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), _keen)


def finer(grey, uv, r=4):
    """Corners to a fraction of a pixel. Those at the picture's border or beyond it (OpenCV refuses them) stay as they are."""
    uv = np.array(uv, np.float32)
    h, w = grey.shape
    ok = ((uv > r + 1) & (uv < [w - r - 2, h - r - 2])).all(1)
    if ok.any():
        uv[ok] = cv2.cornerSubPix(grey, uv[ok].reshape(-1, 1, 2).copy(), (r, r), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)).reshape(-1, 2)
    return uv
GARMENT = [f"garment_h{i}" for i in range(1, dr.SEGMENTS)]


def pose_of(d, body):
    return d.xpos[body].copy(), d.xmat[body].reshape(3, 3).copy()


class Sight(belief.Belief):
    """Use `world` (a dresser.World whose m, d and home are what the robot believes; its `real` is the real one)."""

    def __init__(self, real, seed=0, perfect=False):
        super().__init__(real.m, real.d, seed=seed, perfect=perfect)
        m, bm = real.m, self.bm
        self.drawers = {i: int(m.joint(f"drawer{i}").qposadr[0]) for i in range(len(dr.FLOORS))}
        self.opened = {i: 0.0 for i in self.drawers}  # m, as far as it knows
        # what lies in the drawers isn't known before it has looked: out of the way
        self.things = [int(m.joint(f"{it.name}_free").qposadr[0]) for it in real.home.items]
        self.lies = {a: None for a in self.things}  # (drawer, position in its frame, yaw)
        self.tray = m.body("tray").id if real.tray else None
        self.garment = m.body("garment").id if real.kind else None
        self.tray_at = self.in_hand = self.on_tray = None  # the tray in the room; in the hand, if that holds it; the garment on it
        self.deep, self.half_sure = None, {}  # the same camera with depth, if somebody opened it; drawer: how far open at an unsure look
        self.on_table = None  # without a tray: (position, axes) of the garment's first plate on the table or where the hand left it; None: told
        self.log, self.last_look = [], -1.0
        bm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE  # boxes get other sizes in put_items
        w = self.world = copy.copy(real)
        w.m, w.d, w.real, w.sight = bm, self.bd, real, self
        w.home = dr.Home([], [])
        if self.tray is not None:  # the map says where it's kept; the fold is put down on it
            self.tray_at = np.array([dr.TABLE_X, dr.TABLE_Y + dr.TRAY_LONG - dr.FIN_OUT, dr.TABLE_Z + 0.001]), np.eye(3)
            w_, l, t = dr.TYPES[real.kind][0]
            yaw, depth = dr.FACING[real.tray], dr.turned_size((w_, l, t), real.tray)[1]
            self.size = (w_, l, t)
            self.on_tray = self._fold(np.array([0, dr.TRAY_BEYOND - depth / 2]), yaw)
        self._ready = True
        self.refresh()
        self.eyes = landmarks.Eyes(self, seed)
        self.photo = self.eyes.camera  # one ordinary picture

    def close(self):
        self.eyes.close()
        if self.deep:
            self.deep.close()
            self.deep = None

    def _fold(self, mid, yaw, rests=dr.TRAY_T):
        """(position, axes) of the garment's first plate in the tray's frame, for a fold whose middle is at `mid`. rests: how high it lies."""
        _, l, t = self.size
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = np.asarray(mid) + (l / 2 - l / dr.SEGMENTS / 2) * np.array([s, -c])
        return np.array([x, y, rests + t / 2]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def _places(self):
        if not getattr(self, "_ready", False):
            return super()._places()
        d, bd, m = self.d, self.bd, self.m
        bd.qpos[:], bd.qvel[:], bd.time = d.qpos, d.qvel, d.time
        bd.qpos[self.base] = self.at
        for i, a in self.drawers.items():
            bd.qpos[a] = self.opened[i]
        for a, it in self.lies.items():
            if it is None:
                bd.qpos[a:a + 7] = [0, 0, 20 + a, 1, 0, 0, 0]
            else:
                i, p, yaw = it
                o = np.array([0, dr.Y_IN + dr.IN_D / 2 - self.opened[i], dr.FLOORS[i]])
                bd.qpos[a:a + 7] = [*(o + p), np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if self.tray is None:
            belief.kinematics(self.bm, bd)
            if self.on_table is not None:
                if self.nth[self.garment] in self.held:
                    p, R = self.hand()
                    if self.in_hand is None:  # just closed on it
                        self.in_hand = R.T @ (self.on_table[0] - p), R.T @ self.on_table[1]
                    self.on_table = p + R @ self.in_hand[0], R @ self.in_hand[1]
                else:
                    self.in_hand = None
                self._set(self.garment, *self.on_table)
                for j in GARMENT:
                    bd.qpos[m.joint(j).qposadr[0]] = 0
                belief.kinematics(self.bm, bd)
        else:
            if self.nth[self.tray] in self.held:
                belief.kinematics(self.bm, bd)
                p, R = self.hand()
                if self.in_hand is None:  # just closed on it
                    self.in_hand = R.T @ (self.tray_at[0] - p), R.T @ self.tray_at[1]
                self.tray_at = p + R @ self.in_hand[0], R @ self.in_hand[1]
            else:
                self.in_hand = None
            self._set(self.tray, *self.tray_at)
            T = self.tray_at
            if self.garment is not None:
                self._set(self.garment, T[0] + T[1] @ self.on_tray[0], T[1] @ self.on_tray[1])
                for j in GARMENT:
                    bd.qpos[m.joint(j).qposadr[0]] = 0
            belief.kinematics(self.bm, bd)
        mujoco.mj_comPos(self.bm, bd)
        mujoco.mj_camlight(self.bm, bd)

    def _set(self, body, p, R):
        a = self.adr[self.nth[body]]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
        self.bd.qpos[a:a + 7] = [*p, *q]

    def put_items(self, drawer, seen):
        """Blocks in the map for the clothes it has seen in a drawer (storage_map.Seen), each down to the floor."""
        m, w = self.bm, self.world
        for a in self.things:
            self.lies[a] = None
        w.home = dr.Home([dr.Region(drawer, (-dr.IN_W / 2, dr.IN_W / 2), "", "flat", "front")], [])
        seen = sorted(seen, key=lambda s: -s.pixels)[:len(self.things)]
        for a, it, s in zip(self.things, self.world.real.home.items, seen):
            g = m.geom(f"{it.name}_g").id  # only a block to put to use: which one, and its size, mean nothing
            half = np.array([s.size[0], s.size[1], s.top]) / 2
            m.geom_size[g], m.geom_rbound[g], m.geom_aabb[g] = half, np.linalg.norm(half), [0, 0, 0, *half]
            self.lies[a] = drawer, np.array([*s.centre, s.top / 2 + 0.001]), s.yaw
            w.home.items.append(dr.Item(it.name, s.type, s.style, (2 * half[0], 2 * half[1], s.top), self.lies[a][1], s.yaw, 0, it.rgb))
        self._places()

    def pulled(self, i, amount):
        """The hand has moved drawer i; about how far it is open now."""
        self.opened[i] = float(np.clip(amount, 0, dr.OPEN))
        self.half_sure.pop(i, None)
        self._trust(i, False)
        self._places()

    def _trust(self, i, yes):
        """Whether to find its own place from drawer i too."""
        geoms = np.flatnonzero(self.bm.geom_bodyid == self.bm.body(f"drawer{i}").id)
        self.eyes.marks.use[geoms] = yes

    def hand(self, side="r"):
        import grasping as g

        p, R = g.tcp_pose(self.bm, self.bd, side)
        return np.array(p), np.array(R)

    # ------------------------------------------------------------------ the tray
    def look_tray(self):
        """Where the tray is now, from the markers on its handle. True if it saw enough of them."""
        if self.d.time - self.last_look < 0.04:  # a camera gives 25 pictures a second
            return True
        self.last_look = float(self.d.time)
        self._places()
        self.eyes.calibrate()
        f = self.photo.see(self.bd)
        held = self.nth[self.tray] in self.held
        got = self.tray_from(f, held)
        true = self._tray_off()
        if got is None:
            self.log.append(dict(tray="not seen", off=true))
            return False
        self.tray_at = got[0], got[1]
        if held:
            p, R = self.hand()
            self.in_hand = R.T @ (got[0] - p), R.T @ got[1]
        self._places()
        self.log.append(dict(tray="held" if held else "lying", markers=got[2], px=round(got[3], 2), before=true, off=self._tray_off()))
        return True

    def tray_from(self, f, held):
        """(position, axes, markers, pixels off) of the tray in a picture, near to where it was thought to be; or None."""
        x = f.project(self.tray_at[0][None] - [0, 0.35, 0])[0]  # only the part of the picture where it can be
        h, w = f.depth.shape
        r = 420
        v0, v1, u0, u1 = (int(v) for v in (np.clip(x[1] - r, 0, h), np.clip(x[1] + r, 0, h), np.clip(x[0] - r, 0, w), np.clip(x[0] + r, 0, w)))
        if v1 - v0 < 60 or u1 - u0 < 60:
            return None
        part = cv2.resize(cv2.cvtColor(np.ascontiguousarray(f.rgb[v0:v1, u0:u1]), cv2.COLOR_RGB2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        quads, ids, _ = MARKERS.detectMarkers(part)
        if ids is not None and len(ids) == 1:  # it says little about the tray's angle: look harder for a second beside it
            c = quads[0].reshape(-1, 2).mean(0) / 2 - 0.25 + [u0, v0]
            a0, b0 = (int(max(0, v - 150)) for v in c)
            near = cv2.cvtColor(np.ascontiguousarray(f.rgb[b0:b0 + 300, a0:a0 + 300]), cv2.COLOR_RGB2GRAY)
            near = cv2.GaussianBlur(cv2.resize(near, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), (0, 0), 1.6)
            q3, i3, _ = KEEN.detectMarkers(near)
            if i3 is not None and len(i3) > 1:  # in the pixels of `part`
                quads, ids = [(((q + 0.5) / 3 - 0.5 + [a0 - u0, b0 - v0] + 0.5) * 2 - 0.5).astype(np.float32) for q in q3], i3
        corners = dr.tag_corners(2 * self.bm.geom("tray_g").size[:2], self.world.fin_lean)
        got = [(q[0], corners[int(i)]) for q, i in zip(quads, ids.ravel() if ids is not None else []) if int(i) in corners]
        if len(got) < (2 if held else 1):  # one marker alone put the tray in the hand up to 5 cm off, even where it fitted well:
            return None  # how the hand held it at the last good look is the better guide then
        g = cv2.GaussianBlur(part, (0, 0), 1.0)
        uv = finer(g, np.vstack([q.reshape(-1, 2) for q, _ in got]))
        uv = (uv + 0.5) / 2 - 0.5 + [u0, v0]
        P = np.vstack([c for _, c in got])
        p0, R0 = self.tray_at
        mid = P.mean(0)
        # Lying on the table it is level, and its height is known
        sd = np.r_[0.03, 0.03, 0.03, np.radians([12, 8, 8])] if held else np.r_[0.03, 0.03, 0.0005, np.radians([0.1, 0.1, 8])]

        def at(q):
            R = _turn(q[3:]) @ R0
            return p0 + R0 @ mid + q[:3] - R @ mid, R

        def res(q):
            p, R = at(q)
            return np.r_[((f.project(p + P @ R.T) - uv) / 0.3).ravel(), q / sd]

        q = least_squares(res, np.zeros(6), x_scale=np.maximum(sd, 1e-3), loss="soft_l1", max_nfev=60).x
        off = float(np.sqrt((res(q)[:-6] ** 2).mean()) * 0.3)
        return None if off > (1.0 if len(got) == 1 else 1.5) else (*at(q), len(got), off)

    def _tray_off(self):
        """For scoring: how far the believed tray is from where it is beside the hand: mm at the handle and at the far end, degrees."""
        A, B = (np.r_[0, -dr.TRAY_LONG, dr.FIN_GRIP], np.zeros(3))
        b = self.tray
        import grasping as g

        out = []
        rel = []
        for m, d, t in ((self.m, self.d, pose_of(self.d, b)), (self.bm, self.bd, self.tray_at)):
            p, R = g.tcp_pose(m, d, "r")
            rel.append([np.array(R).T @ (t[0] + t[1] @ v - p) for v in (A, B)])
        out = [round(1e3 * float(np.linalg.norm(x - y)), 1) for x, y in zip(*rel)]
        return out

    # ------------------------------------------------------------------ the garment on it
    def picture_empty(self):
        """The tray with nothing on it, as seen before folding. Call with the robot where find_garment will be called."""
        a = self.adr[self.nth[self.garment]]
        z, self.d.qpos[a + 2] = self.d.qpos[a + 2], 30.0
        belief.kinematics(self.m, self.d)
        f = self.photo.see(self.bd)
        self.d.qpos[a + 2] = z
        mujoco.mj_forward(self.m, self.d)
        return f

    def find_garment(self, empty):
        """Where the fold lies on the tray (its middle and turn in the tray's frame), from what differs from `empty`."""
        best = self._find_fold(empty, self.tray_at, [0, dr.TRAY_BEYOND - dr.turned_size(self.size, self.world.tray)[1] / 2, dr.FACING[self.world.tray]], dr.TRAY_T)
        if best:
            self.on_tray = self._fold(best[1][:2], best[1][2])
            self._places()
        return best

    def expect_on_table(self, size, over):
        """A fold of this size is thought to lie square to the table, `over` beyond its front edge."""
        self.size = size
        self.usual = np.array([dr.TABLE_X, dr.TABLE_Y - over + size[1] / 2, 0.0])
        self.on_table = self._fold(self.usual[:2], 0.0, dr.TABLE_Z)
        self._places()

    def find_on_table(self, empty):
        """Where the fold lies on the table: how far from where it was expected (x, y, turn), or None. Notes how wrong that is."""
        T = np.array([0, 0, dr.TABLE_Z]), np.eye(3)
        best = self._find_fold(empty, T, self.usual, 0.0)
        if best is None:
            self.log.append(dict(fold="not seen"))
            return None
        self.on_table = self._fold(best[1][:2], best[1][2], dr.TABLE_Z)
        self._places()
        err = belief.move(self.E, self.d.xpos[self.garment])[:2] - self.on_table[0][:2]  # beside the robot, which is what counts
        self.log.append(dict(fold=[round(1e3 * float(v), 1) for v in err]))
        return best[1] - self.usual

    def _find_fold(self, empty, T, q0, rests):
        f = self.photo.see(self.bd)
        h, w = f.depth.shape
        sx, sy, t = self.size

        def outline(q):
            """Pixels (n, 2) of the fold's hull with its middle at q[:2], turned by q[2]."""
            c, s = np.cos(q[2]), np.sin(q[2])
            box = np.array([[x, y, z] for x in (-sx / 2, sx / 2) for y in (-sy / 2, sy / 2) for z in (0, t)])
            p = np.c_[box[:, 0] * c - box[:, 1] * s + q[0], box[:, 0] * s + box[:, 1] * c + q[1], box[:, 2] + rests]
            return cv2.convexHull(f.project(T[0] + p @ T[1].T).astype(np.float32))[:, 0]

        q0 = np.array(q0, float)
        uv = outline(q0)
        lo, hi = np.maximum(uv.min(0) - 60, 0).astype(int), np.minimum(uv.max(0) + 60, [w, h]).astype(int)
        cut = slice(lo[1], hi[1]), slice(lo[0], hi[0])
        a, b = (cv2.GaussianBlur(x.rgb[cut].astype(np.float32), (0, 0), 1.2) + 4 for x in (f, empty))
        r = np.log(a / b)
        light = r.mean(-1)
        hue = np.linalg.norm(r - light[..., None], axis=-1) * np.minimum(a.mean(-1), b.mean(-1)) / 128
        mask = ((hue > 0.10) | (light > 0.25) | (light < -1.0)).astype(np.uint8)
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        if mask.sum() < 500:
            return None

        def miss(q):
            m = np.zeros_like(mask)
            cv2.fillPoly(m, [np.round((outline(q) - lo) * 16).astype(np.int32)], 1, shift=4)
            return float((m != mask).mean() / mask.mean())

        best, step = (miss(q0), q0), np.array([0.01, 0.01, np.radians(3)])
        while step[0] > 4e-4:  # downhill, in ever smaller steps
            tries = [best[1] + step * np.array(k) for k in np.ndindex(3, 3, 3) for k in [np.array(k) - 1]]
            new = min(((miss(q), tuple(q)) for q in tries), key=lambda x: x[0])
            if new[0] < best[0] - 1e-9:
                best = new[0], np.array(new[1])
            else:
                step = step / 2
        return best if best[0] <= 0.15 else None

    # ------------------------------------------------------------------ the drawer
    def find_drawer(self, i, about=dr.OPEN, sd=0.015):
        """How far drawer i is open, from its edges. about: what the robot expects, from how far it has pulled."""
        self.opened[i] = about
        self._places()
        self.eyes.calibrate()
        fix = self.eyes.marks.find_thing(self.bd, self.photo.see(self.bd), f"drawer{i}", (0.002, sd, np.radians(0.5)), step=np.radians(2))
        ok = bool(fix and fix.share > 0.5)
        if fix and fix.share > 0.35:  # half sure: believed if it's the second time that it looks like this
            ok = ok or abs(self.half_sure.get(i, 9.0) - (about - fix.y)) < 0.004
            self.half_sure[i] = about - fix.y
        if ok:
            self.opened[i] = float(np.clip(about - fix.y, 0, dr.OPEN))
            self._trust(i, True)
            self._places()
        self.log.append(dict(drawer=i, sure=ok, share=fix and round(fix.share, 2), off_mm=round(1e3 * float(self.opened[i] - self.d.qpos[self.drawers[i]]), 1)))
        return ok

    def summary(self):
        """For a run's results: how far off (mm) the tray, the drawer and its own place were after looking, at worst and in the middle."""
        seen = [max(l["off"]) for l in self.log if "tray" in l]
        own = [float(np.hypot(*l["after"][:2])) for l in self.eyes.log if "at" in l and l["sure"]]
        two = lambda v: [round(float(np.median(v)), 1), round(float(max(v)), 1)] if v else None  # noqa: E731
        return dict(tray_looks=len(seen), tray_not_seen=sum(l.get("tray") == "not seen" for l in self.log), tray_mm=two(seen), own_place_mm=two(own),
                    fold_mm=next((l["fold"] for l in self.log if "fold" in l), None),
                    unsure=sum(not l["sure"] for l in self.eyes.log if "at" in l), drawer_mm=[l["off_mm"] for l in self.log if "drawer" in l])


def look_tray(w):
    """Before anything that goes by where the tray is. Does nothing for a robot that is told."""
    if getattr(w, "sight", None):
        w.sight.look_tray()


def real(w):
    """The scene for the score."""
    return getattr(w, "real", w)
