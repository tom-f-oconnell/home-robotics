"""Loose things the robot knows only from its pictures: for skills that tidy a floor or a table.

    E = eyes_for(ctx)            # None if the robot is told where things are (SimpleEnv without eyes)
    E.survey()                   # drive about and look until the floor has been seen; puts what it finds into ctx.world
    E.closer("sock_a")           # one more picture of a thing, from where the robot is now
    E.let_go("sock_a", into=...) # where did it end up?

robot/vision/floor.py finds the things in the picture, without knowing their shapes. Here each sighting is given a place and a
shape in the robot's copy of the room (eyes.py), and its shape there is made of a few boxes round what the pictures showed,
so that grasps, routes and arm moves all go by that and not by the simulator's shapes.

One piece of bookkeeping uses the simulator: a sighting goes by the id of the real thing that is there, so that "do the fingers
touch it" is asked about the right one. What the robot takes it for, and so where it will put it, comes from the picture
(ctx.memory["taken_for"]). The camera also reports things that aren't there. The robot decides for itself which sightings to believe: what looks like
something in the household, or shows from two places (LooseEyes.believed). What is real but not believed is unknown to it. What it believes though
nothing is there is in E.fooled: the floor then doesn't count as clear.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from .robot import rot_about
from .eyes import THING_PICTURE

CELL = 0.15  # m, grid on which the robot keeps track of which floor it has seen
NEAR = 2.0  # m along the view up to which a thing is seen well enough to grasp
GOOD = 2.7  # m along the view up to which floor counts as seen


def eyes_for(ctx):
    if not hasattr(ctx.world, "look") or "catalogue" not in ctx.memory:  # without a catalogue, things have known shapes, and world.look finds them
        return None
    if "loose_eyes" not in ctx.memory:
        ctx.memory["loose_eyes"] = LooseEyes(ctx)
    return ctx.memory["loose_eyes"]


def _fit_rim(t, hx, hy, h, turn):
    """Where an open box of known size stands: its rim laid over what the picture shows standing high. What it shows lower, such as
    the box's shadow, doesn't count. Gives its middle and its turn."""
    Q = t.top[t.top[:, 2] > t.base + 0.5 * h][:, :2]
    if len(Q) < 30:
        return t.center, turn
    Q = Q[:: max(1, len(Q) // 600)]
    best = (-np.inf, t.center, turn)
    for step, reach, wide in ((0.02, 0.10, np.radians(np.arange(-88, 89, 4))), (0.005, 0.02, np.radians(np.arange(-4, 5, 1)))):
        mid, a0 = best[1:]
        g = np.arange(-reach, reach + 1e-6, step)
        shift = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        for a in a0 + wide:
            c, s = np.cos(a), np.sin(a)
            q = np.abs((Q[None] - mid - shift[:, None]) @ np.array([[c, -s], [s, c]]))
            out = np.maximum(q[..., 0] - hx, q[..., 1] - hy)  # how far outside the rim; less than nothing inside
            score = (np.abs(out) < 0.012).mean(1) - 2 * (out > 0.012).mean(1)
            k = int(score.argmax())
            # of equally good ones, the one turned least from what was thought
            if score[k] - 1e-3 * abs(a - turn) > best[0]:
                best = (score[k] - 1e-3 * abs(a - turn), mid + shift[k], a)
    return best[1], best[2]


def home_of(ctx, item):
    """Where a thing belongs, by what the robot takes it for (or is told it is)."""
    told = ctx.tools.get(item).get("home")
    taken = ctx.memory.get("taken_for")
    if taken is None or ctx.world is ctx.truth:
        return told
    return (ctx.memory["catalogue"].get(taken.get(item)) or {}).get("home")


class LooseEyes:
    def __init__(self, ctx):
        from vision.floor import FloorFinder

        self.ctx, self.w, self.b = ctx, ctx.world, ctx.world.b
        self.items = list(ctx.truth.loose_objects())
        self.room = ctx.robot.navigator.bounds
        ctx.robot.navigator.touch = 0.014  # m: it knows its own place to a few mm only
        ctx.robot.navigator.room = 0.07
        ctx.robot.bump_force = 60.0
        m = self.b.bm
        tops = {}
        for k, t in ctx.tools.items.items():
            if "top" in t:
                g = self._top_geom(t["top"])
                if g is not None:
                    tops[g] = (k, float(t["top"]["center"][2]))
        self.f = FloorFinder(m, hide=[self.w.body(i) for i in self.items], surfaces=tops)
        self.sight = {}  # item -> the Thing it was last seen as
        self.floor = set()  # cells of floor seen so far
        self.pictures, self.moved = 0, set()
        self.claims = None  # while it looks round: [{"t": the best sighting, "from": base places it showed from, "ids": the real things there (None: nothing)}]
        self.fooled = []  # where the last look round left it believing in something that isn't there
        ctx.memory.setdefault("taken_for", {})
        cat = ctx.memory["catalogue"]
        self.catalogue = {k: {"size": e["size_m"], **e["looks"]} for k, e in cat.items()}
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)  # shapes change as more is seen
        for i in self.items:  # joints inside a thing (folds, a cable's links) are not something it can know
            for b in self.w.bodies(i):
                for j in range(m.body_jntadr[m.body(b).id], m.body_jntadr[m.body(b).id] + m.body_jntnum[m.body(b).id]):
                    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                        a = int(m.jnt_qposadr[j])
                        self.b.other[m.joint(j).name], self.b.joint[m.joint(j).name] = slice(a, a + 4), np.array([1.0, 0, 0, 0])

    def _top_geom(self, top):
        """The box on the map whose upper face this flat top is."""
        m, d = self.b.bm, self.b.bd
        best = None
        for g in np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_BOX):
            if m.body_weldid[m.geom_bodyid[g]] == 0 and abs(d.geom_xpos[g][2] + m.geom_size[g][2] - top["center"][2]) < 0.005:
                e = np.hypot(*(d.geom_xpos[g][:2] - top["center"][:2]))
                if e < 0.1 and (best is None or e < best[0]):
                    best = e, int(g)
        return best and best[1]

    # ------------------------------------------------------------------ pictures
    def _inside(self, q):
        x0, x1, y0, y1 = self.room
        return (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1)

    def take(self, at=None):
        """One picture, the head turned to `at` if given. Returns the things in it."""
        from vision.aim import turn_head

        w, r = self.w, self.ctx.robot
        r.wait(0.3)
        if at is None:
            turn_head(r.ctrl, 0.0, 0.0)
        if not self.pictures and not self.b.looks:
            self.b.since = 9.0  # it has never made sure where it starts from
        w.arrived()
        w.marks().calibrate()
        if at is not None:
            w.turn_to(at)
        frame = w.see(depth="pair")
        if "head_cam" not in self.b.learned:
            self._calibrate_twice()
            self.b.since = 9.0
            w.arrived()
            frame = w.see(depth="pair")
        if "head_cam" not in self.b.learned:
            frame = self.f.line_up(self.b.bd, frame, self.b.at)
        held = [w.body(i) for i in self.ctx.memory.get("held", {}).values()]
        keep = os.environ.get("HOMEBOT_LOOSE_PICTURES")  # a folder: for looking at what it found
        debug = {} if keep else None
        out = self.f.look(self.b.bd, frame, self._inside, debug=debug, held=held)
        self.pictures += 1
        last = w.marks().log[-1] if w.marks().log else {}
        if "head_cam" not in self.b.learned or last.get("sure") is False:
            for t in out:  # it isn't sure where it looked from: any later sighting is better
                t.dist += 2.0
        if keep:
            import cv2

            im = frame.rgb.copy()
            for mask in debug.get("masks", {}).values():
                im[mask > 0] = im[mask > 0] // 2 + np.array([127, 0, 127], np.uint8)
            Path(keep).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(keep) / f"{self.b.d.time:06.0f}.jpg"), cv2.resize(im[..., ::-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            Path(keep, f"{self.b.d.time:06.0f}.txt").write_text("\n".join(
                f"{t.center.round(3)} h {t.height:.3f} size {np.round(t.outline()[:2], 3)} cut {t.cut} deep {t.deep} dist {t.dist:.2f} {t.surface} {t.rgb.astype(int)}" for t in out))
        cells = {tuple(c) for c in np.unique(np.floor(self.f.seen_floor[::7, :2] / CELL).astype(int), axis=0)}
        self.floor |= cells
        return out

    def _calibrate_twice(self):
        """Where the camera sits, from the robot's own arms, when one picture alone didn't make it sure (marks().calibrate): two
        pictures with the head turned differently that say the same will do."""
        from vision.aim import turn_head

        marks, ctrl = self.w.marks(), self.ctx.robot.ctrl
        pan, tilt = (float(self.b.bd.actuator(a).ctrl[0]) for a in ("head_pan", "head_tilt"))
        got = []
        for dp, dt in ((0.0, 0.0), (-0.25, 0.15)):
            turn_head(ctrl, pan + dp, tilt + dt)
            self.b.refresh()
            got.append(marks.marks.find_camera(self.b.bd, [marks.camera.see(self.b.bd)]))
        turn_head(ctrl, pan, tilt)
        if all(g and g[2] > 0.4 and g[3] > 1.01 for g in got):
            (p, a, *_), (q, c, *_) = got
            if np.abs(p - q).max() < 0.0015 and np.abs(a - c).max() < np.radians(0.12):
                self.b.learned["head_cam"] = (p + q) / 2, (a + c) / 2
                marks.marks.tilt = (0.002, np.radians(0.1))
                self.ctx.note("camera's place worked out from two pictures")

    # ------------------------------------------------------------------ what is what
    def _real(self, t, among, limit=0.15):
        """Bookkeeping only, see above: the real thing at a sighting."""
        best = None
        for i in among:
            P = self.ctx.truth.surface_points(i)
            P = P[P[:, 2] > t.base - 0.02]  # a cable may hang over the edge
            if not len(P) or P[:, 2].min() - t.base > 0.06:
                continue
            long = 0.3 if self.catalogue.get(i, {}).get("length") else 0.0  # its plug may be all that shows
            e = np.hypot(*(t.top[:, None, :2] - P[None, ::4, :2]).transpose(2, 0, 1)).min(1)
            if np.median(e) < 0.05 and (best is None or np.median(e) < best[0]) and np.hypot(*(t.center - (P[:, :2].min(0) + P[:, :2].max(0)) / 2)) < limit + 0.5 * t.cut + long:
                best = np.median(e), i
        return best and best[1]

    def note(self, things, only=None, fresh=None):
        """Take sightings in. fresh: an item that may have been moved, whose latest sighting counts. Returns the ids seen."""
        got = {}
        held = self.ctx.memory.get("held", {}).values()
        for t in sorted(things, key=lambda t: (t.cut, not t.deep, -np.prod(t.outline()[:2]))):  # of two pieces of a thing the bigger one counts
            i = self._real(t, [i for i in self.items if i not in held and i not in got])
            if self.claims is not None:
                self._claim(t, i or self._real(t, [k for k in got if k not in held]))  # or a second piece of something, with the arm in between
            if i is None:
                continue
            got[i] = t
            if only is not None and i not in only:
                continue
            old = self.sight.get(i)
            apart = 9.0 if old is None else float(np.hypot(*(old.center - t.center)))
            if old is not None and i != fresh and t.cut and not old.cut and apart < 0.5 * max(old.outline()[:2]) and abs(old.base - t.base) < 0.05:
                continue  # a piece of what it has seen whole
            if old is not None and i != fresh and apart < 0.08 and abs(old.base - t.base) < 0.05:
                if (t.cut, not t.deep, t.dist) > (old.cut, not old.deep, old.dist + 0.2):
                    continue  # it has been seen better
            self.sight[i] = t
        self._name()
        for i in got:
            if self.sight.get(i) is got[i]:
                self._place(i, got[i])
        return set(got)

    def _claim(self, t, i):
        here = np.array(self.b.at[:2])
        for c in self.claims:
            if np.hypot(*(c["t"].center - t.center)) < 0.12 and abs(c["t"].base - t.base) < 0.05:
                if all(np.hypot(*(here - q)) > 0.3 for q in c["from"]):
                    c["from"].append(here)
                if (t.cut, not t.deep, t.dist) < (c["t"].cut, not c["t"].deep, c["t"].dist):
                    c["t"] = t
                break
        else:
            c = {"t": t, "from": [here], "ids": [], "visited": False}
            self.claims.append(c)
        c["ids"].append(i)

    def _unlike(self):
        """How badly each claim fits the household's things, each of which can only be in one place (0: just like one of them; over 1: like none)."""
        from vision.floor import tell_apart

        gone = {self.ctx.memory["taken_for"].get(i) for i in self.ctx.memory.get("held", {}).values()}
        who = tell_apart([c["t"] for c in self.claims], {k: v for k, v in self.catalogue.items() if k not in gone})
        return [who[n][1] if n in who else 9.0 for n in range(len(self.claims))]

    def _believed(self, claim, unlike) -> bool:
        """Likely enough to go by. What looks only roughly like something it knows gets the benefit of the doubt if there was no better view to be had."""
        return unlike < 1.0 or len(claim["from"]) > 1 or (unlike < 1.6 and not claim["t"].cut and not claim.get("clear", True))

    def _name(self):
        """What the robot takes each thing for, all sightings considered together."""
        from vision.floor import tell_apart

        ids = [i for i in self.sight if i not in self.moved]  # what it has carried, it knows
        taken = self.ctx.memory["taken_for"]
        gone = {taken.get(i) for i in self.moved}
        who = tell_apart([self.sight[i] for i in ids], {k: v for k, v in self.catalogue.items() if k not in gone})
        for n, i in enumerate(ids):
            if n in who:
                taken[i] = who[n][0]
            else:
                taken.setdefault(i, None)

    def _place(self, i, t):
        """Put a sighting into the robot's copy of the room."""
        a, b, turn = t.outline()
        if i in self.w.points and self.w.known(i):  # of the ways round its outline fits, the one nearest to what it expected
            R0 = self.w.pose(i)[1]
            was = np.arctan2(R0[1, 0], R0[0, 0])
            ways = [turn + k * np.pi / 2 for k in range(4) if k % 2 == 0 or b > 0.75 * a]
            turn = min(ways, key=lambda q: abs(np.angle(np.exp(1j * (q - was)))))
        R = rot_about([0, 0, 1], turn)
        P, mid = t.solid(), t.center
        name = self.ctx.memory["taken_for"].get(i)
        if name in self.catalogue and (not t.deep or t.height < 0.6 * self.catalogue[name]["size"][2]):  # the picture didn't show its height, the household's list does
            P = np.r_[P, t.top * [1, 1, 0] + [0, 0, t.base + self.catalogue[name]["size"][2]]]
        known = self.catalogue.get(name)
        if known and not known.get("limp") and not t.cut:  # a picture makes things a little too big, and then the hand seems too small for them
            big = np.minimum(1, sorted(known["size"][:2], reverse=True) / np.maximum([a, b], 1e-3))
            if abs(np.sin(turn - t.outline()[2])) > 0.7:
                big = big[::-1]
            if big.min() > 0.6:
                Q = (P[:, :2] - t.center) @ R[:2, :2] * big
                P = np.c_[Q @ R[:2, :2].T + t.center, P[:, 2]]
        walls = None
        if self.catalogue.get(name, {}).get("hollow"):  # an open box: a picture from one side doesn't show its walls, the list says it has them
            hx, hy, h = np.array(self.catalogue[name]["size"]) / [2, 2, 1]
            walls = [((-hx, -hy, 0), (hx, hy, 0.005)), *(((-hx, s * hy - 0.004, 0), (hx, s * hy + 0.004, h)) for s in (-1, 1)),
                     *(((s * hx - 0.004, -hy, 0), (s * hx + 0.004, hy, h)) for s in (-1, 1))]
            n = lambda lo, hi: np.linspace(lo, hi, max(2, int((hi - lo) / 0.01)))
            P = np.concatenate([np.stack(np.meshgrid(*(n(u, v) for u, v in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3) for lo, hi in walls])
            mid, turn = _fit_rim(t, hx, hy, h, turn)
            R = rot_about([0, 0, 1], turn)
            P = P @ R.T + [*mid, t.base]
        self.w.place(i, [*mid, t.base], R, points=P)
        self.w.seen[i] = float(self.b.d.time)
        self.shape(i, boxes=walls)
        if walls and t.dist < 1.6:
            self._by_edges(i)

    def _by_edges(self, i):
        """A box whose size is known: lay its edges over those in the picture just taken. Its outline alone is 2 to 7 cm off, as
        the box hides where it stands and hangs over what it stands on."""
        pos, R = self.w.pose(i)
        frame, best = self.w.see(size=THING_PICTURE, depth="none"), None
        for k in (0, 1):  # the outline may have mistaken its long side
            S = rot_about([0, 0, 1], k * np.pi / 2) @ R
            self.w.place(i, pos, S)
            fix = self.w.things().find_thing(self.b.bd, frame, self.w.body(i), (0.04, 0.04, np.radians(15)))
            if fix and fix.share > 0.5 and (best is None or fix.share > best[0].share):
                best = fix, S
        if best is None:
            self.w.place(i, pos, R)
        else:
            self.w.place(i, pos + [best[0].x, best[0].y, 0], rot_about([0, 0, 1], best[0].turn) @ best[1])
        self.ctx.note("laid over its edges", item=i, share=best and round(best[0].share, 2), miss=self.w.miss(i))

    def shape(self, i, n_max=4, boxes=None):
        """Make the thing's solid shape in the robot's copy of the room out of its points: up to four boxes side by side."""
        m, d = self.b.bm, self.b.bd
        ids = [g for n in self.w.bodies(i) for g in range(m.body(n).geomadr[0], m.body(n).geomadr[0] + m.body(n).geomnum[0])]
        P = self.w.points[i]
        pos, R = self.w.pose(i)
        n = min(n_max, len(ids))
        edge = np.linspace(P[:, 0].min(), P[:, 0].max() + 1e-6, n + 1)
        given, boxes = boxes, []
        for lo, hi in zip(edge[:-1], edge[1:]):
            q = P[(P[:, 0] >= lo) & (P[:, 0] <= hi)]
            if len(q):
                boxes.append((np.r_[lo, q[:, 1:].min(0)], np.r_[hi, q[:, 1:].max(0)]))
        if given is not None:
            boxes = [(np.array(lo, float), np.array(hi, float)) for lo, hi in given]
        off = self.b._shape
        for k, g in enumerate(ids):
            on = k < len(boxes)
            off[0][g], off[1][g] = (1, 1) if on else (0, 0)
            if not on:
                continue
            lo, hi = boxes[k]
            if hi[2] - lo[2] < 0.02:  # nothing is so flat that it may be driven over
                hi = np.r_[hi[:2], lo[2] + 0.02]
            half = np.maximum((hi - lo) / 2, 0.003)
            b = int(m.geom_bodyid[g])
            Rb = d.xmat[b].reshape(3, 3)
            m.geom_type[g], m.geom_dataid[g] = mujoco.mjtGeom.mjGEOM_BOX, -1
            m.geom_size[g], m.geom_rbound[g], m.geom_aabb[g] = half, np.linalg.norm(half), np.r_[0, 0, 0, half]
            m.geom_pos[g] = Rb.T @ (pos + R @ ((lo + hi) / 2) - d.xpos[b])
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (Rb.T @ R).ravel())
            m.geom_quat[g] = q
            m.geom_sameframe[g] = 0  # or MuJoCo takes it to stand where the body's (inertia's) axes are, whatever geom_pos and geom_quat say
        self.b._solid(self.w._nth(i), bool(self.w.known(i)))
        self.b._places()
        if hasattr(self.ctx.robot, "_mc"):  # the route checker's copy of the map
            del self.ctx.robot._mc

    # ------------------------------------------------------------------ looking about
    def _rays(self, n=(26, 15)):
        """A coarse grid of the camera's rays, in the base's frame, without those the robot itself is in the way of."""
        m, d = self.b.bm, self.b.bd
        c = m.camera("head_cam").id
        t = np.tan(np.radians(m.cam_fovy[c]) / 2)
        h, w = self.f.size
        u, v = np.meshgrid(np.linspace(-0.94, 0.94, n[0]) * t * w / h, np.linspace(-0.94, 0.94, n[1]) * t)
        rays = np.c_[u.ravel(), v.ravel(), -np.ones(u.size)] @ d.cam_xmat[c].reshape(3, 3).T
        x, y, a = self.b.at
        R = rot_about([0, 0, 1], -a)
        return R @ (d.cam_xpos[c] - [x, y, 0]), rays @ R.T

    def _would_see(self, pose, eye, rays):
        """Cells of floor in view from a base pose, by the map."""
        m, d = self.b.bm, self.b.bd
        R = rot_about([0, 0, 1], pose[2])
        o, v = R @ eye + [pose[0], pose[1], 0], rays @ R.T
        down = v[:, 2] < -0.15
        v = v[down]
        far = -o[2] / v[:, 2]  # the floor, as a multiple of v (whose part along the view is 1)
        v = v[far < GOOD]
        n = len(v)
        if not n:
            return set()
        hit, geom = np.zeros(n), np.zeros(n, np.int32)
        unit = v / np.linalg.norm(v, axis=1)[:, None]
        mujoco.mj_multiRay(m, d, o, unit.ravel().copy(), self._groups, 1, -1, geom, hit, None, n, 20.0)
        P = o + unit * hit[:, None]
        ok = (hit > 0) & (np.abs(P[:, 2]) < 0.01) & self._inside(P)
        return {tuple(c) for c in np.floor(P[ok][:, :2] / CELL).astype(int)}

    def next_view(self, least=6):
        """The base pose that shows the most floor not seen yet for the way there, or None if little is left to see."""
        r, nav = self.ctx.robot, self.ctx.robot.navigator
        nav.survey(r)
        keys, poses, dist = nav.nodes()
        if not len(poses):
            return None
        pick = [k for k, (i, j, h) in enumerate(keys) if i % 3 == 0 and j % 3 == 0 and h % 2 == 0]
        m = self.b.bm
        keep = m.geom_group.copy()
        m.geom_group[self.f.own[:-1]] = 5
        m.geom_group[self.f.hidden] = 5
        self._groups = np.array([1, 1, 1, 1, 1, 0], np.uint8)
        best = None
        try:
            eye, rays = self._rays()
            for k in pick:
                new = len(self._would_see(poses[k], eye, rays) - self.floor)
                score = new - 4.0 * dist[k] - 15.0 * nav.tight(poses[k])
                if new >= least and (best is None or score > best[0]):
                    best = score, poses[k], new
        finally:
            m.geom_group[:] = keep
        return best and best[1]

    def _pixels(self, poses, point):
        """Where a point shows in the picture from each of the base poses, head straight: (u, v, distance along the view)."""
        m, d = self.b.bm, self.b.bd
        c = m.camera("head_cam").id
        x, y, a = self.b.at
        R = rot_about([0, 0, 1], -a)
        eye, axes = R @ (d.cam_xpos[c] - [x, y, 0]), R @ d.cam_xmat[c].reshape(3, 3)
        dx, dy = point[0] - poses[:, 0], point[1] - poses[:, 1]
        cs, sn = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        q = (np.c_[cs * dx + sn * dy, cs * dy - sn * dx, np.full(len(poses), point[2])] - eye) @ axes
        z = np.maximum(-q[:, 2], 1e-3)
        h, w = self.f.size
        f = h / 2 / np.tan(np.radians(m.cam_fovy[c]) / 2)
        return w / 2 + f * q[:, 0] / z, h / 2 - f * q[:, 1] / z, np.where(q[:, 2] < 0, -q[:, 2], 99.0)

    def _open(self, poses, point, near=NEAR):
        """Which of the poses give a clear view of a point: near enough, well inside the picture, not behind the robot's own arm."""
        import cv2

        from vision.aim import turn_head

        turn_head(self.ctx.robot.ctrl, 0.0, 0.0)
        self.b.refresh()
        frame = type("", (), {})()
        c = self.b.bm.camera("head_cam").id
        frame.pos, frame.R = self.b.bd.cam_xpos[c].copy(), self.b.bd.cam_xmat[c].reshape(3, 3) * [1, -1, -1]
        held = np.flatnonzero(np.isin(self.b.bm.geom_bodyid, [self.b.bm.body(n).id for i in self.ctx.memory.get("held", {}).values() for n in self.w.bodies(i)]))
        geom, _ = self.f.expect(self.b.bd, frame, held)
        mine = self.f.own.copy()
        mine[held] = True
        free = cv2.erode((~mine[geom]).astype(np.uint8), np.ones((181, 181), np.uint8)) > 0
        u, v, z = self._pixels(poses, point)
        h, w = self.f.size
        ok = (z < near) & (u > 260) & (u < w - 120) & (v > 120) & (v < h - 110)
        ok[ok] = free[v[ok].astype(int), u[ok].astype(int)]
        return ok

    def good_view(self, point):
        """The base pose, soonest reached, with a clear view of a point (the present one if it has); None if there is none."""
        r = self.ctx.robot
        here = np.array([r.base_pose()])
        if self._open(here, point)[0]:
            return tuple(here[0])
        from .skills.manipulation import carried_bodies

        nav = r.navigator
        nav.survey(r, carried_bodies(self.ctx))
        _, poses, dist = nav.nodes()
        if not len(poses):
            return None
        ok = np.flatnonzero(self._open(poses, point))
        if not len(ok):
            ok = np.flatnonzero(self._open(poses, point, GOOD))
        m, d = self.b.bm, self.b.bd
        x, y, a = self.b.at
        eye = rot_about([0, 0, 1], -a) @ (d.cam_xpos[m.camera("head_cam").id] - [x, y, 0])
        keep = m.geom_group.copy()
        m.geom_group[self.f.own[:-1]] = 5
        m.geom_group[self.f.hidden] = 5
        groups, hit = np.array([1, 1, 1, 1, 1, 0], np.uint8), np.zeros(1, np.int32)
        try:
            for k in ok[np.argsort(dist[ok] + np.array([nav.tight(poses[q]) for q in ok]))][:60]:
                o = rot_about([0, 0, 1], poses[k][2]) @ eye + [*poses[k][:2], 0]
                v = np.array([*point[:2], point[2] + 0.02]) - o
                far = np.linalg.norm(v)
                t = mujoco.mj_ray(m, d, o, v / far, groups, 1, -1, hit)
                if t < 0 or t > far - 0.03:
                    return tuple(float(q) for q in poses[k])
        finally:
            m.geom_group[:] = keep
        return None

    def view(self, point):
        """Go to where a point can be seen well and take a picture there: (the things in it, whether the point was in clear view)."""
        from .skills.tidy import drive

        for _ in range(3):
            pose = self.good_view(point)
            if pose is None or np.hypot(*(np.array(pose[:2]) - self.b.at[:2])) + abs(np.angle(np.exp(1j * (pose[2] - self.b.at[2])))) < 1e-3:
                break
            if drive(self.ctx, pose, "to look closer"):
                pose = None
                break
            self.ctx.robot.wait(0.5)  # the arm may have swung on the way, so it asks again from there
        clear = pose is not None and bool(self._open(np.array([self.ctx.robot.base_pose()]), point, GOOD)[0])
        return self.take(None if clear else point), clear

    def sure(self, item):
        """Whether it has been seen well enough to take hold of."""
        t = self.sight.get(item)
        return t is not None and not t.cut and t.deep and t.dist < NEAR

    def survey(self, stops=10):
        """Look from here, then from wherever most of the floor still to be seen shows, until little is left."""
        from .skills.tidy import drive

        self.floor, self.claims = set(), []  # what was seen before may have changed since
        seen = self.note(self.take())
        used = 1
        for _ in range(stops - 1):
            goal = self.next_view()
            if goal is None or drive(self.ctx, tuple(float(v) for v in goal), "to look"):
                break
            seen |= self.note(self.take())
            used += 1
        for n in range(8):  # what showed from one place only and isn't like anything it knows: go and look, the likeliest first
            todo = sorted(((u, k) for k, (c, u) in enumerate(zip(self.claims, self._unlike())) if not c["visited"] and not self._believed(c, u)))
            if not todo or (n >= 3 and todo[0][0] > 1.6):
                break
            c = self.claims[todo[0][1]]
            c["visited"] = True
            things, c["clear"] = self.view(np.r_[c["t"].center, 0.0])
            seen |= self.note(things)
            used += 1
        yes, no, self.fooled = set(), set(), []
        for c, u in zip(self.claims, self._unlike()):
            there = [i for i in c["ids"] if i is not None]
            what = max(set(there), key=there.count) if there else None
            if self._believed(c, u):
                yes.add(what)
                if what is None and c["t"].surface == "floor":  # what is on the shoe mat is where it belongs
                    self.fooled.append(c["t"].center.round(2).tolist())
            else:
                no.add(what)
        lost = sorted((no - yes - {None}) & seen)
        for i in lost:  # really there, but it took it for nothing
            self.sight.pop(i, None)
            self.w.forget(i)
        seen -= set(lost)
        nothing = sum(None in c["ids"] and set(c["ids"]) == {None} for c in self.claims)
        self.claims = None
        self.ctx.note("survey", stops=used, seen=sorted(seen), taken_for=dict(self.ctx.memory["taken_for"]), false_finds=nothing, fooled=self.fooled, not_believed=lost,
                      miss_mm={i: self.w.miss_place(i) if hasattr(self.w, "miss_place") else self.off(i) for i in seen})
        return seen

    def off(self, i):
        """Scoring only: how far the middle of a thing is from where the robot has it (mm)."""
        P, Q = self.w.surface_points(i), self.ctx.truth.surface_points(i)
        mid = lambda p: (p[:, :2].min(0) + p[:, :2].max(0)) / 2
        return round(1e3 * float(np.hypot(*(mid(P) - mid(Q)))))

    def closer(self, item):
        """Go and look at a thing from nearby. False if it isn't there."""
        if not self.w.known(item):
            return False
        before = self.w.pose(item)
        old = self.sight.get(item)
        things, clear = self.view(self.w.surface_points(item).mean(0))
        seen = self.note(things, fresh=item)
        if item in seen:
            t = self.sight[item]
            f = self.ctx.memory.get("found_at", {}).get(item)
            if f and item not in self.moved and t is not old:  # a better idea of where it lay
                self.found(item)
            self.ctx.note("closer look", item=item, off_mm=self.off(item), dist=round(t.dist, 2), cut=t.cut, shifted_mm=round(1e3 * float(np.hypot(*(self.w.pose(item)[0] - before[0])[:2]))))
            return True
        self.ctx.note("not seen from here", item=item, clear_view=clear)
        return not clear  # something in the way says nothing about the thing

    def glance(self, item) -> float:
        """Just before taking hold of a thing: one more look from where the robot now stands. How far (m) the thing turned out to be
        from where it was thought; 0 if it can't be seen well from here."""
        old, before = self.sight.get(item), self.w.surface_points(item).mean(0)
        if old is None:
            return 0.0
        for t in self.take(before):
            if self._real(t, [item]) is None or t.cut or not t.deep:
                continue
            a, b = np.array(t.outline()[:2]), np.array(old.outline()[:2])
            if (np.abs(a - b) > 0.15 * b + 0.01).any():
                continue  # something hides a part of it
            self.sight[item] = t
            self._place(item, t)
            return float(np.hypot(*(self.w.surface_points(item).mean(0) - before)[:2]))
        return 0.0

    def found(self, item):
        p, R = self.w.pose(item)
        self.ctx.memory.setdefault("found_at", {})[item] = {"pos": p.tolist(), "R": R.tolist(), "yaw": float(np.arctan2(R[1, 0], R[0, 0]))}

    # ------------------------------------------------------------------ in the hand, and let go
    def gripped(self, item, before, pos, hand):
        """The fingers have just closed on it. They may have brushed it on the way, so it is in the hand as it lay before (pose
        `before`, gripped at pos), but for having been centred between the fingers."""
        self.b.refresh()
        if self.w._nth(item) in self.b.grip:
            p, H = self.ctx.robot.tcp_pose(hand)
            self.w.place(item, before[0] + H[:, 1] * float(H[:, 1] @ (p - pos)), before[1])

    def picked(self, item, tcp):
        """It is in the hand now. What is limp hangs down from the fingers, which a picture of it lying can't show."""
        self.moved.add(item)
        self.sight.pop(item, None)
        name = self.ctx.memory["taken_for"].get(item)
        if name is None or not self.catalogue[name].get("limp"):
            return
        p, R = self.w.pose(item)
        P = self.w.surface_points(item)
        out = P[:, :2] - tcp[:2]
        far = np.hypot(*out.T)
        drop = np.maximum(far - 0.03, 0)
        keep = np.minimum(far, 0.03 + 0.3 * drop) / np.maximum(far, 1e-6)
        z = np.minimum(P[:, 2], tcp[2]) - 0.95 * drop
        Q = np.c_[tcp[:2] + out * keep[:, None], z]
        long = self.catalogue[name].get("length")
        if long:  # a coiled cable uncoils
            Q = np.r_[Q, np.c_[np.full((20, 2), tcp[:2]) + 0.01 * np.random.default_rng(0).standard_normal((20, 2)), tcp[2] - np.linspace(0, 0.9 * long, 20)]]
        self.w.points[item] = (Q - p) @ R
        self.shape(item)

    def let_go(self, item, into=None, dropped=False):
        """Look where a thing went after the fingers opened. into: the container it was to fall into, if any. It is believed
        to be in there if it doesn't show anywhere round about: the robot can't see the bottom of a hamper. Likewise what it
        set down and then doesn't see is believed to be where the fingers let go of it. dropped: it was lost somewhere on the way."""
        from vision.aim import turn_head

        w, P, pose = self.w, self.w.surface_points(item), self.w.pose(item)
        here = P.mean(0)
        self.sight.pop(item, None)
        w.forget(item)
        things, clear = self.view(here)
        seen = self.note(things, only={item})
        turn_head(self.ctx.robot.ctrl, 0.0, 0.0)
        if item in seen:
            self.ctx.note("lies", item=item, off_mm=self.off(item), on=self.sight[item].surface)
        elif into is not None:
            p, R = w.pose(into)
            P = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (0.0, 0.05)])
            w.place(item, p + [0, 0, 0.02], R, points=p + [0, 0, 0.02] + P @ R.T)
            self.shape(item)
        elif not dropped:
            base = max([0.0] + [t["top"]["center"][2] for t in self.ctx.tools.items.values() if "top" in t and self._over(here, t["top"]) and t["top"]["center"][2] < here[2] + 0.02])
            high = self.catalogue.get(self.ctx.memory["taken_for"].get(item), {"size": (0, 0, 0.06)})["size"][2]  # a cable that hung down lies now
            Q = np.c_[P[:, :2], np.clip(P[:, 2] - P[:, 2].min() + base, base, base + high)]
            w.place(item, [*pose[0][:2], base], pose[1], points=Q)
            self.shape(item)
            self.ctx.note("not seen where it was let go", item=item, clear_view=clear, off_mm=self.off(item))
        else:
            Q = self.ctx.truth.surface_points(item).mean(0)
            self.ctx.note("not where it was let go", item=item, let_go_at=here.round(2).tolist(), really_at=Q.round(2).tolist(), base=np.round(self.b.at, 2).tolist())
        return item in seen

    @staticmethod
    def _over(p, top):
        loc = rot_about([0, 0, 1], -top["yaw"]) @ (np.asarray(p, float) - top["center"])
        return bool(np.all(np.abs(loc[:2]) < top["half_size"]))
