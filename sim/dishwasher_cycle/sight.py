"""The dishwasher and the pods as the robot's cameras show them, instead of as the simulator has them.

    b = SeenBelief(m, d, seed)            # what the robot believes, see robot/aharobot/belief.py
    sight = Sight(ctrl, b, robot)         # ctrl = Controller(b.bm, b.bd)
    sight.look()                          # its own place, the dishwasher's, door, racks, lid and button

`Seen` stands in for wd.Machine: cycle.py asks it how far the door is open and so on, and it answers from the last look, or,
while the hand moves something, from where the hand is. The real machine runs behind it and is for scoring only.
"""

from __future__ import annotations

import os
import sys

import mujoco
import numpy as np
from motions import REPO, Option, Way, X, Y, Z, g, scene, variants, wd

for p in (REPO / "robot", REPO / "robot" / "aharobot"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import belief as bl  # noqa: E402
from vision.landmarks import Eyes, Landmarks, _under, fixed_furniture  # noqa: E402
from vision.leaning import _rot, _View  # noqa: E402

PARTS = {"door": "door_hinge", "lower": "lower_rack_slide", "upper": "upper_rack_slide", "lid": "lid_slide"}
CHANCE = 0.45
SNAP = np.radians(1.9)  # a door nearer than this to shut, or to flat, is taken to be there: it can't rest in between
THIN = 4  # every how many pixels the measured depth is used
AWAY = (4.0, 4.0, 0.05)  # where the map keeps pods the robot hasn't seen


class SeenBelief(bl.Belief):
    """A Belief that isn't told where the dishwasher's parts and the pods are."""

    def __init__(self, m, d, **kw):
        self.parts = {}  # qpos address -> believed value
        self.pods = {}  # body id -> believed pose: (position, quaternion) in the room, or (side, position, rotation) in the hand
        self.hidden = []
        super().__init__(m, d, **kw)
        self.q = {k: int(m.joint(j).qposadr[0]) for k, j in PARTS.items()}
        self.lying = {r: () for r in ("lower", "upper")}
        # before its first look it takes the dishwasher to be open with the racks out
        first = dict(door=np.pi / 2, lower=scene.RACK_OUT_Q, upper=scene.RACK_OUT_Q, lid=-wd.LID_TRAVEL)
        self.parts = {self.q[k]: v for k, v in first.items()} | {int(m.joint("start_button").qposadr[0]): 0.0}
        self.hidden = [b for b in range(m.nbody) if m.body(b).name.startswith("pod_") and m.body(b).name[4:].isdigit()]
        self.adr_of = {b: int(m.jnt_qposadr[m.body_jntadr[b]]) for b in self.hidden}
        self.in_racks()
        self.refresh()

    def in_racks(self):
        """Which loose things stand in which rack (the robot has loaded them, or knows the load): they move with it."""
        self.lying = {r: [int(self.m.jnt_qposadr[self.m.body_jntadr[i]]) for i in wd.dishes_in(self.m, self.d, r)] for r in self.lying}

    def _places(self):
        super()._places()
        if not self.parts:
            return
        d, bd = self.d, self.bd
        for r, rows in self.lying.items():
            for a in rows:
                bd.qpos[a + 1] += self.parts[self.q[r]] - d.qpos[self.q[r]]
        for a, v in self.parts.items():
            bd.qpos[a] = v
        bd.qvel[:] = 0
        for k, b in enumerate(self.hidden):
            a, p = self.adr_of[b], self.pods.get(b)
            if p is None:
                bd.qpos[a:a + 7] = [AWAY[0] + 0.1 * k, *AWAY[1:], 1, 0, 0, 0]  # apart, or hundreds of contacts between them slow it all down
            elif len(p) == 2:
                bd.qpos[a:a + 3], bd.qpos[a + 3:a + 7] = p
        bl.kinematics(self.bm, bd)
        for b, p in self.pods.items():
            if len(p) == 3:
                s = self.bm.site(f"{p[0]}_tcp").id
                R = bd.site_xmat[s].reshape(3, 3)
                a, q = self.adr_of[b], np.zeros(4)
                mujoco.mju_mat2Quat(q, (R @ p[2]).ravel())
                bd.qpos[a:a + 3], bd.qpos[a + 3:a + 7] = bd.site_xpos[s] + R @ p[1], q
                bl.kinematics(self.bm, bd)
        mujoco.mj_comPos(self.bm, bd)
        mujoco.mj_camlight(self.bm, bd)

    def set_part(self, **q):
        for k, v in q.items():
            self.parts[self.q[k]] = float(v)
        self._places()

    def part(self, k):
        return self.parts[self.q[k]]


class RealMachine(wd.Machine):
    """The machine's physics, on the real scene. Its forces go through the copy, from where Belief.step takes them."""

    def __init__(self, b: SeenBelief):
        self.copy = b
        super().__init__(b.m, b.d)

    def update(self):
        super().update()
        for v in self.v.values():
            self.copy.bd.qfrc_applied[v] = self.d.qfrc_applied[v]


class Marks(Landmarks):
    """Landmarks that draws the map once for several calls of expect() in a row: call fresh() when something has moved."""

    drawn = None

    def fresh(self):
        self.drawn = {}

    def _draw(self, d, what):
        if self.drawn is None:
            return super()._draw(d, what)
        if what not in self.drawn:
            self.drawn[what] = super()._draw(d, what)
        return self.drawn[what]


class PartFinder:
    """How far door and racks are open and where the dishwasher stands exactly, from one head camera picture."""

    def __init__(self, b: SeenBelief):
        from vision.camera import head_size

        h, w = head_size()
        # the search draws the map at half size, four times quicker
        self.b, self.fine, self.coarse, m = b, Marks(b.bm, size=(h, w)), Marks(b.bm, size=(h // 2, w // 2)), b.bm
        own = {"door": "dw_door_body", "lower": "lower_rack", "upper": "upper_rack"}
        ids = {k: m.body(v).id for k, v in own.items()}
        skip = {m.body("pod_lid").id, m.body("start_button").id}
        self.use = {k: np.zeros(m.ngeom + 1, bool) for k in (*own, "tub")}
        top = m.body("dishwasher").id
        for g, body in enumerate(m.geom_bodyid):
            if int(body) in skip or not _under(m, int(body), top):
                continue
            k = next((k for k, i in ids.items() if _under(m, int(body), i)), "tub")
            self.use[k][g] = True

        smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0  # some graphics drivers blend the numbers of parts that meet at an edge
        self.small = mujoco.Renderer(m, h // THIN, w // THIN)
        m.vis.quality.offsamples = smooth

    def close(self):
        self.fine.close(), self.coarse.close(), self.small.close()

    # ---- roughly, by the measured depth
    def _depth(self, what="depth"):
        r = self.small
        r.enable_depth_rendering() if what == "depth" else r.enable_segmentation_rendering()
        r.update_scene(self.b.bd, "head_cam")
        x = r.render().copy()
        r.disable_depth_rendering(), r.disable_segmentation_rendering()
        return x

    def _agreement(self, frame):
        """A function that says how well the map as it is now agrees with the measured depth around the dishwasher."""
        b, m = self.b, self.b.bm
        z = frame.depth[THIN // 2::THIN, THIN // 2::THIN]
        f, (h, w) = frame.f / THIN, z.shape
        seg = self._depth("seg")
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        body = np.r_[m.geom_bodyid, 0][geom]
        robot = m.body_rootid[body] == m.body("base_link").id
        # all that the dishwasher and its open door and racks may cover
        o, R, _ = self._axes()
        k = np.array([[i, j, l] for i in (-0.34, 0.34) for j in (scene.DOOR_FRONT_Y - 0.03, 0.05) for l in (0.05, 0.86)])
        uv = frame.project(o + k @ R.T) / THIN
        U, V = np.meshgrid(np.arange(w), np.arange(h))
        near = (U > uv[:, 0].min()) & (U < uv[:, 0].max()) & (V > uv[:, 1].min()) & (V < uv[:, 1].max()) & ~robot & (z > 0)
        # the two cameras of the pair may have turned a little against each other, which shows on what stands still
        still = (z > 0) & (geom >= 0) & ~robot & (m.body_rootid[body] != m.body("dishwasher").id) & (m.body_weldid[body] == 0)
        mine = self._depth()
        e = (1 / np.maximum(z, 0.1) - 1 / np.maximum(mine, 0.1))[still]
        e = e[np.abs(e) < 0.02]
        inv = 1 / np.maximum(z[near], 0.1) - (np.median(e) if len(e) > 200 else 0.0)
        return lambda: float(np.exp(-((1 / np.maximum(self._depth()[near], 0.1) - inv) * 2.0 / 0.012) ** 2).mean())

    def rough(self, frame, sure):
        """Door to half a degree, racks to about 1 cm. Either the door is flat and the racks may be out, or the racks are in."""
        b, agree = self.b, self._agreement(frame)
        flat, out = np.pi / 2, scene.RACK_OUT_Q

        def best(k, lo, hi, n, fine):
            if k in sure and k != "door":
                lo, hi, n = max(lo, b.part(k) - 3 * sure[k]), min(hi, b.part(k) + 3 * sure[k]), 7
            while True:
                grid, got = np.linspace(lo, hi, n), []
                for q in grid:
                    b.set_part(**{k: q})
                    got.append(agree())
                q, step = grid[int(np.argmax(got))], grid[1] - grid[0]
                b.set_part(**{k: q})
                if step < fine:
                    return max(got)
                lo, hi, n = max(lo, q - step), min(hi, q + step), 7

        before = {k: b.part(k) for k in ("lower", "upper")}
        b.set_part(lower=0.0, upper=0.0)
        shut = best("door", 0.0, flat, 19, 0.004)
        door = b.part("door")
        b.set_part(door=flat, **before)
        for k, n in (("lower", 13), ("upper", 13), ("lower", 13), ("upper", 13)):
            open_ = best(k, out, 0.0, n, 0.004)
        if open_ < shut - 0.002 and door < flat - SNAP:
            b.set_part(door=0.0 if door < SNAP else door, lower=0.0, upper=0.0)

    def _axes(self):
        """The dishwasher's place and axes on the map, and the door's hinge."""
        m, d = self.b.bm, self.b.bd
        i = m.body("dishwasher").id
        return d.xpos[i].copy(), d.xmat[i].reshape(3, 3).copy(), d.xanchor[m.joint("door_hinge").id].copy()

    def _moved(self, k, P, D, by):
        """Edges of a part moved by `by` (rad or m) along its joint."""
        _, R, hinge = self._axes()
        if k == "door":
            T = _rot(R[:, 0] * by)
            return hinge + (P - hinge) @ T.T, D @ T.T
        return P + R[:, 1] * by, D

    def _search(self, view, k, grid, span, sigma=None):
        """The best place of one part on the grid; edges are drawn anew every `span` and slid in between."""
        b, best, keep = self.b, (0.05, None), self.b.part(k)
        at = np.linspace(grid[0], grid[-1], max(1, int(np.ceil((grid[-1] - grid[0]) / span))) + 1)
        for a in at if len(at) > 2 else [grid[len(grid) // 2]]:
            b.set_part(**{k: a})
            self.coarse.fresh()
            P, D = self.coarse.expect(b.bd, most=250, use=self.use[k])
            if len(P) < 30:
                continue
            for q in grid[np.abs(grid - a) <= 0.51 * span] if len(at) > 2 else grid:
                hit = np.exp(-(view.off(*self._moved(k, P, D, q - a)) / 4.0) ** 2)
                # among wires and dishes nearly half of the edges fall on something anywhere: only more than that counts
                s = (hit - CHANCE).sum() / (len(P) + 30) - (0.02 * ((q - keep) / sigma) ** 2 if sigma else 0.0)
                best = max(best, (float(s), float(q)), key=lambda t: t[0])
        b.set_part(**{k: keep if best[1] is None else best[1]})
        return best[0]

    def find(self, frame, sure=None, sd=(0.005, 0.005, 0.007)):
        """Corrects b's parts and the dishwasher's place. sure: {part: 1 sigma} of how well each is known already; the
        others are searched over their whole range. Returns {part: share of its edges found, or None if it can't be seen}."""
        from scipy.optimize import least_squares

        b, sure = self.b, sure or {}
        h, w = self.fine.size
        view = _View(frame, (0, 0, w, h))
        out, flat = scene.RACK_OUT_Q, np.pi / 2
        full = {"door": (0.0, flat), "lower": (out, 0.0), "upper": (out, 0.0)}
        if len(sure) < 3:
            b.set_part(**{k: flat if k == "door" else 0.0 for k in full if k not in sure})
        self.rough(frame, sure)
        door = b.part("door")
        if door > flat - SNAP:
            for k in ("lower", "upper"):
                lo, hi = max(out, b.part(k) - 0.015), min(0.0, b.part(k) + 0.015)
                self._search(view, k, np.linspace(lo, hi, max(3, int(np.ceil((hi - lo) / 0.003)) + 1)), 1.0, 0.006)
        # all together, with the dishwasher's own place
        names = ("tub", "door", "upper", "lower")
        # where the dishwasher stands shows only with the door flat: half open its angle is known too roughly, shut there is
        # little to see but a flat front
        for s in (5.0, 2.5, 1.5) if door > flat - SNAP else ():
            self.fine.fresh()
            E = {k: self.fine.expect(b.bd, most=400, use=self.use[k]) for k in names}
            E = {k: e for k, e in E.items() if len(e[0]) >= 40}
            o = self._axes()[0]
            free = [k for k in names[2:] if k in E]
            n = sum(len(e[0]) for e in E.values())
            if not n:
                break

            def off(x):
                Z, r = _rot(np.array([0, 0, x[2]])), []
                for k, (P, D) in E.items():
                    if k in free:
                        P, D = self._moved(k, P, D, x[3 + free.index(k)])
                    r.append(view.off(o + (P - o) @ Z.T + [x[0], x[1], 0], D @ Z.T))
                return np.concatenate(r)

            pull = np.sqrt(n) * 0.03
            fit = least_squares(lambda x: np.r_[np.sqrt(1 - np.exp(-(off(x) / s) ** 2)), pull * x[:3] / sd], np.zeros(3 + len(free)),
                                x_scale=np.r_[0.005, 0.005, 0.005, [0.01] * len(free)], max_nfev=15).x
            b.set_part(**{k: np.clip(b.part(k) + fit[3 + i], *full[k]) for i, k in enumerate(free)})
            b.believe("dishwasher", *fit[:3], self.along())
        self.fine.fresh()
        got = {}
        for k in ("tub", "door", "upper", "lower"):
            P, D = self.fine.expect(b.bd, most=400, use=self.use[k])
            got[k] = float((view.off(P, D) < 3).mean()) if len(P) >= 40 else None
        return got

    def along(self):
        """What stands in the racks moves with the dishwasher on the map."""
        m = self.b.m
        return [m.body(b).name for b in self.b.bodies if int(m.jnt_qposadr[m.body_jntadr[b]]) in sum(self.b.lying.values(), [])]


class WristEye:
    """The camera on the working arm's wrist, with its place on the hand put right by looking at the fingers."""

    def __init__(self, mover, side="r", seed=0):
        from vision.camera import Camera

        self.mv, self.side, self.m, self.d, self.ctrl = mover, side, mover.m, mover.d, mover.ctrl
        m, d = self.m, self.d
        self.camera = Camera(m, f"{side}_wrist_cam", seed=seed, depth="none")
        self.right = None
        cam, b = m.camera(f"{side}_wrist_cam").id, m.body(f"link_{side}6").id
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.cam_quat[cam])
        p, Rt = g.tcp_pose(m, d, side)
        to_tcp = Rt.T @ d.xmat[b].reshape(3, 3)
        self.c0 = to_tcp @ m.cam_pos[cam] + Rt.T @ (d.xpos[b] - p)  # the camera in the hand's axes
        self.c1 = to_tcp @ R.reshape(3, 3)

    def close(self):
        self.camera.close()

    def hand_for(self, eye, look, up):
        """Hand pose that puts the camera at `eye`, looking along `look`, with `up` up in the picture."""
        z = -look / np.linalg.norm(look)
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1) @ self.c1.T
        return eye - R @ self.c0, R

    def _in_hand(self):
        from vision.camera import Frame

        f = self.camera.see(self.d)
        p, R = g.tcp_pose(self.m, self.d, self.side)
        return Frame(f.rgb, f.depth, f.f, R.T @ (f.pos - p), R.T @ f.R)

    def see(self):
        from vision.camera import Frame
        from vision.fingers import moved

        f = self._in_hand()
        if self.right:
            f = moved(f, *self.right)
        p, R = g.tcp_pose(self.m, self.d, self.side)
        return Frame(f.rgb, f.depth, f.f, p + R @ f.pos, R @ f.R)

    def _fingers(self):
        m, d = self.m, self.d
        p, R = g.tcp_pose(m, d, self.side)
        out = []
        for i in range(m.ngeom):
            if m.body(m.geom_bodyid[i]).name in g.FINGERS[self.side] and m.geom_group[i] == 2 and m.geom_dataid[i] >= 0:
                k = m.geom_dataid[i]
                V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                F = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
                out.append((V @ (R.T @ d.geom_xmat[i].reshape(3, 3)).T + R.T @ (d.geom_xpos[i] - p), F))
        return out

    def calibrate(self):
        from vision.fingers import calibrate, mesh_edges

        frames, edges = [], []
        for o in (0.05, 0.02):
            g.set_gripper(self.ctrl, self.side, o, 1.0)
            frames.append(self._in_hand())
            edges.append(tuple(np.concatenate(q) for q in zip(*(mesh_edges(V, F) for V, F in self._fingers()))))
        t, w, s = calibrate(frames, edges)
        self.right = (t, w) if s > 0.6 else None
        return s


class Seen:
    """What wd.Machine tells cycle.py, as far as the robot can know it."""

    def __init__(self, b: SeenBelief, real: RealMachine):
        self.b, self.real, self.m, self.d = b, real, b.bm, b.bd
        self.q, self.v = real.q, real.v
        self.lid_latched, self.pod_seen, self.presses, self.state = False, None, [], "off"

    @property
    def pods(self):
        """Bodies standing for the pods it has seen and where."""
        return [b for b in self.b.hidden if b in self.b.pods]

    def angle(self):
        return self.b.part("door")

    @property
    def door_shut(self):
        return self.angle() < np.radians(0.6)

    def rack(self, name):
        return self.b.part(name)

    def pod_in_cup(self):
        """Name of a pod it has seen in the cup."""
        s, d = wd.shape(), self.d
        i = self.m.body("dw_door_body").id
        R = d.xmat[i].reshape(3, 3)
        for p in self.pods:
            x, y, z = R.T @ (d.xpos[p] - d.xpos[i])
            top = y + np.abs(R.T @ d.xmat[p].reshape(3, 3))[1] @ wd.POD
            if abs(x) < wd.CUP_X and abs(z - s.cup_z) < wd.CUP_Z and top < s.inner + 0.003:
                return self.m.body(p).name
        return None

    def finish_wash(self):
        """It hears that the wash is over: the lid has sprung open, the pod is gone."""
        self.real.finish_wash()
        if name := self.pod_in_cup():
            del self.b.pods[self.m.body(name).id]
        self.lid_latched, self.state = False, "finished"
        self.b.set_part(lid=-wd.LID_TRAVEL)
        self.b.refresh()


class Sight:
    """The robot's looks at the dishwasher (from in front, by the head camera) and into the bucket and the cup (by the wrist's),
    and what its hand feels. Everything found goes into the SeenBelief."""

    def __init__(self, mover, b: SeenBelief, seed=0):
        from vision.camera import Camera
        from vision.pods import PodFinder

        self.mv, self.b, self.m, self.d, self.ctrl, self.seen = mover, b, b.bm, b.bd, mover.ctrl, mover.machine
        self.home = self.m.body("dishwasher").pos.copy()
        self.eyes = Eyes(b, seed)
        skip = ("knife_block", "organiser", "dishwasher", "pod_bucket")
        self.eyes.marks.use[:] = False
        self.eyes.marks.use[fixed_furniture(b.bm, skip=skip)] = True
        b.eyes = self.eyes
        self.head = Camera(b.bm, "head_cam", seed=seed, depth="pair")
        self.parts = PartFinder(b)
        self.wrist = WristEye(mover, seed=seed)
        self.pods = PodFinder(wd.POD)
        self.button = np.zeros(3)  # m the start button sits beside where the map had it
        self.bucket_known = False
        self.white_in = False  # a white pod was let go over the cup and not seen beside it
        self.settled, self.moved = False, (0.0, None)  # whether the cup's rim has told where the dishwasher stands; see _shift_door
        self.lost = False  # the cup wasn't where the last line_up_door looked
        self.kind = {}  # body -> colour
        self.score = {}  # body -> how surely it was found
        self.missed = []  # where a pod couldn't be had lately
        self.views = []  # the last pictures into the bucket
        self.log = []

    def close(self):
        for c in (self.eyes, self.head, self.parts, self.wrist):
            c.close()

    # ---------------------------------------------------------------- the dishwasher's own axes
    def room(self, p, R=None):
        """From the axes cycle.py thinks in, where the dishwasher stands just so, to the room's."""
        i = self.m.body("dishwasher").id
        W = self.d.xmat[i].reshape(3, 3)
        q = self.d.xpos[i] + W @ (np.asarray(p) - self.home)
        return q if R is None else (q, W @ R)

    def turned(self, v):
        return None if v is None else self.d.xmat[self.m.body("dishwasher").id].reshape(3, 3) @ v

    def option(self, o: Option) -> Option:
        from dataclasses import replace

        ways = [Way(*self.room(w.pos, w.R), w.parts, self.turned(w.force)) for w in o.ways]
        return replace(o, ways=ways, before=self.turned(o.before), after=self.turned(o.after))

    # ---------------------------------------------------------------- from in front
    def _blob(self, frame, body, geoms, plane, normal, near):
        """How far (m, room) the middle of a thing of its own colour lies in the picture from where the map has it, along the plane
        (point, normal) it is in. None if it doesn't show."""
        import cv2

        m, r = self.m, self.parts.small
        want = (255 * m.geom_rgba[geoms[0]][:3]).astype(np.uint8)
        hue = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(int)  # noqa: E731
        h0 = hue(want.reshape(1, 1, 3))[0, 0]
        uv = frame.project(self.d.xpos[m.body(body).id][None])[0]
        k = int(near * frame.f / max(0.2, (self.d.xpos[m.body(body).id] - frame.pos) @ frame.R[:, 2]))
        h, w = frame.rgb.shape[:2]
        reach = k
        p = frame.project(np.concatenate([self._corners(g_) for g_ in geoms]))
        k += int(np.hypot(*(p - uv).T).max())  # room for all of it at that distance
        x0, x1, y0, y1 = max(int(uv[0]) - k, 0), min(int(uv[0]) + k, w), max(int(uv[1]) - k, 0), min(int(uv[1]) + k, h)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None
        hsv = hue(cv2.GaussianBlur(frame.rgb[y0:y1, x0:x1], (0, 0), 1.0))
        on = (np.abs((hsv[..., 0] - h0[0] + 90) % 180 - 90) < 9) & (hsv[..., 1] > 90) & (hsv[..., 2] > 30)
        n, lab, st, mid = cv2.connectedComponentsWithStats(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))))
        if n < 2:
            return None
        # its corners as the map has them give the size to look for and the middle to compare with
        hull = cv2.convexHull(p.astype(np.float32))
        area = cv2.contourArea(hull)
        M = cv2.moments(hull)
        mine = np.array([M["m10"], M["m01"]]) / max(M["m00"], 1e-9)
        ok = [i for i in range(1, n) if 0.5 * area < st[i, 4] < 1.6 * area and np.hypot(*(mid[i] + [x0, y0] - mine)) < 1.3 * reach]
        if not ok:
            return None
        i = min(ok, key=lambda i: np.hypot(*(mid[i] + [x0, y0] - uv)))

        def on_plane(q):
            ray = frame.rays(q[None])[0]
            return frame.pos + ray * ((plane - frame.pos) @ normal) / (ray @ normal)

        return on_plane(mid[i] + [x0, y0]) - on_plane(mine)

    def _corners(self, g_):
        m, d = self.m, self.d
        R, c, s, t = d.geom_xmat[g_].reshape(3, 3), d.geom_xpos[g_], m.geom_size[g_], m.geom_type[g_]
        if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            k = np.concatenate([np.c_[s[0] * np.cos(a), s[0] * np.sin(a), np.full(16, z)] for z in (-s[1], s[1])])
        else:
            k = s * np.array([[i, j, l] for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)])
        return c + k @ R.T

    def _geoms(self, body):
        return [int(i) for i in np.flatnonzero(self.m.geom_bodyid == self.m.body(body).id)]

    def _lid(self, frame):
        """Lid open or shut; and as it can only be at either end, where the door's middle is exactly. Returns (dx, dz) or None."""
        b, m, d = self.b, self.m, self.d
        W = d.xmat[m.body("dw_door_body").id].reshape(3, 3)
        keep, found = b.part("lid"), []
        for q in (-wd.LID_TRAVEL, 0.0):
            b.set_part(lid=q)
            by = self._blob(frame, "pod_lid", self._geoms("pod_lid"), d.xpos[m.body("pod_lid").id].copy(), W[:, 1], 0.025)
            if by is not None:
                found.append((float(np.linalg.norm(by)), q, W.T @ by))
        b.set_part(lid=keep)
        if not found:
            return None
        _, q, by = min(found, key=lambda t: t[0])
        b.set_part(lid=q)
        self.seen.lid_latched = q == 0.0
        return by[0], by[2]

    def look(self):
        """Stand in front of the dishwasher and see how it is."""
        mv, b, m, d = self.mv, self.b, self.m, self.d
        mv.fold()
        b.since = max(b.since, 1.0)  # look round on arrival even if it was there already
        mv.drive(0.0, mv.lane(), np.pi / 2)
        frame = self.head.see(d)
        frame = self.eyes.marks.line_up(d, frame, b.at)
        before = {k: b.part(k) for k in PARTS}
        got = self.parts.find(frame, **(dict(sd=(0.002, 0.002, 0.003)) if self.settled else {}))
        lid = None
        if b.part("door") > 1.4 and b.part("lower") > -0.05:
            lid = self._lid(frame)
        if scene.BUTTON == "top" or scene.DISHWASHER == "simple" or b.part("door") < 0.05:
            self._find_button(frame)
        b.refresh()
        real = self.seen.real
        self.log.append(dict(t=round(float(d.time), 1), look="dishwasher", found={k: v and round(v, 2) for k, v in got.items()},
                             off=dict(door_deg=round(float(np.degrees(b.part("door") - real.angle())), 2),
                                      **{f"{k}_mm": round(float(1e3 * (b.part(k) - real.rack(k))), 1) for k in ("lower", "upper")},
                                      lid_mm=lid and round(1e3 * (b.part("lid") - float(real.d.qpos[real.q["lid_slide"]])), 1),
                                      place_mm_deg=(b.miss("dishwasher") * [1e3, 1e3, 57.3]).round(1).tolist(),
                                      button_mm=self._button_off())))
        self.mv.say(f"  looked: {self.log[-1]['off']}")
        return before

    def _button_off(self):
        real = self.b.m.body("start_button").pos - self.button0
        return ((self.button - real) * 1e3).round(1).tolist()

    @property
    def button0(self):
        if not hasattr(self, "_b0"):
            self._b0 = self.m.body("start_button").pos.copy()
        return self._b0

    def _find_button(self, frame):
        m, d = self.m, self.d
        i = m.body("start_button").id
        start = self.button0  # before anything is moved
        axis = d.xmat[i].reshape(3, 3) @ m.jnt_axis[m.joint("start_button").id]
        by = self._blob(frame, "start_button", self._geoms("start_button"), d.xpos[i].copy(), axis, 0.06)
        if by is None:
            return False
        R = d.xmat[m.body_parentid[i]].reshape(3, 3)
        by = R.T @ by
        m.body_pos[i] += by * [1, 0, 0] if scene.BUTTON == "top" else by  # along the edge; its angle is known too roughly for more
        self.button = m.body_pos[i] - start
        self.b._places()
        return True

    def find_bucket(self):
        """Where the bucket stands on the counter, by its colour."""
        import cv2
        from vision.aim import turn_head

        mv, b, m, d = self.mv, self.b, self.m, self.d
        mv.fold()
        b.since = max(b.since, 1.0)
        i = m.body("pod_bucket").id
        mv.drive(d.xpos[i][0] + 0.25, mv.lane(), np.pi / 2)
        c = m.camera("head_cam").id
        v = (d.xpos[i] + [0, 0, 0.06] - d.cam_xpos[c]) @ d.cam_xmat[c].reshape(3, 3)
        turn_head(self.ctrl, 0.0, -float(np.arctan2(v[1], -v[2])))
        for _ in range(3):
            f = self.head.see(d)
            hsv = cv2.cvtColor(cv2.GaussianBlur(f.rgb, (0, 0), 1.0), cv2.COLOR_RGB2HSV).astype(int)
            on = (hsv[..., 0] >= 8) & (hsv[..., 0] <= 20) & (hsv[..., 1] > 130)
            uv = f.project((d.xpos[i] + [0, 0, 0.06])[None])[0]
            n, lab, st, mid = cv2.connectedComponentsWithStats(on.astype(np.uint8))
            k = [q for q in range(1, n) if st[q, 4] > 300 and np.hypot(*(mid[q] - uv)) < 250]
            if not k:
                break
            # the outline of all that is orange there, against the outline the map expects
            pts = np.concatenate([np.argwhere(lab == q)[:, ::-1] for q in k if np.hypot(*(mid[q] - uv)) < 250])
            seen = cv2.minAreaRect(cv2.convexHull(pts.astype(np.float32)))[0]
            a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            r = (wd.BUCKET_R + 0.003)
            ring = np.concatenate([d.xpos[i] + np.c_[r * np.cos(a), r * np.sin(a), np.full(16, z)] for z in (0.0, wd.BUCKET_H)])
            mine = cv2.minAreaRect(cv2.convexHull(f.project(ring).astype(np.float32)))[0]
            z = d.xpos[i][2] + 0.06
            by = f.on_plane(np.array([seen]), z)[0] - f.on_plane(np.array([mine]), z)[0]
            b.believe("pod_bucket", by[0], by[1], 0.0)
            self.bucket_known = True
            if np.hypot(*by[:2]) < 0.002:
                break
        turn_head(self.ctrl, 0.0, 0.0)
        b.refresh()
        off = (1e3 * b.miss("pod_bucket")[:2]).round(1).tolist()
        self.log.append(dict(t=round(float(d.time), 1), look="bucket", found=self.bucket_known, off_mm=off))
        self.mv.say(f"  bucket: {off} mm off")
        return self.bucket_known

    # ---------------------------------------------------------------- with the wrist camera
    def _views(self, target, up=Z, heights=(0.22, 0.27), stay=False):
        """Two pictures of a place from above, 7 cm or more apart; only one with stay, which keeps the base where it is. None if the arm
        can't get there."""
        mv, e, side = self.mv, self.wrist, "r"
        eyes = []
        for a in np.radians(np.arange(0, 360, 30)):
            for tilt in np.radians((0, 10, 20)):
                for h in heights:
                    u = np.array([np.cos(a), np.sin(a), 0])
                    eyes.append((target + Z * h - u * np.tan(tilt) * h, u))
        g.set_gripper(self.ctrl, side, 0.05, 0.3)
        beside = lambda u: (-0.05 * np.cross(u, Z), 0.05 * np.cross(u, Z), 0.05 * u, -0.05 * u)  # noqa: E731
        out, first, st = [], None, {}
        for k in range(1 if stay else 2):
            at = [(p + q, u) for p, u in eyes for q in beside(u) if first is None or np.linalg.norm(p + q - first) > 0.07]
            opts = [Option([Way(*e.hand_for(p, target - p, u))]) for p, u in at]
            pl = mv.find(side, opts, seconds=10.0, stats=st, stay=stay or k > 0, keep=1)
            if pl is None and k:  # the arm can't from here: drive a little
                near = [i for i, (p, _) in enumerate(at) if np.linalg.norm(p - first) < 0.13]
                pl = mv.find(side, [opts[i] for i in near], seconds=10.0, stats=st, keep=3)
                at = [at[i] for i in near]
            if pl is None:
                break
            first = at[pl.index][0]
            mv.go_to_start(side, pl)
            if self.wrist.right is None:
                s = self.wrist.calibrate()
                self.mv.say(f"  wrist camera lined up on the fingers: {s:.2f}")
                g.set_gripper(self.ctrl, side, 0.05, 0.4)
            self.ctrl.run(0.3)
            out.append(self.wrist.see())
        self.b.refresh()
        if len(out) < (1 if stay else 2):
            self.mv.say(f"  no way to look there {st}")
            return None
        return out

    def _pods_seen(self, found, zone):
        """Takes over the pods found; those it had in the zone (a test of a position) are forgotten."""
        b = self.b
        for k in [k for k, p in b.pods.items() if len(p) == 2 and zone(p[0])]:
            del b.pods[k]
        free = iter([k for k in b.hidden if k not in b.pods])
        for o in found:
            q = np.zeros(4)
            R = o.R if np.linalg.det(o.R) > 0 else o.R * [1, 1, -1]
            mujoco.mju_mat2Quat(q, R.ravel())
            b.pods[i := next(free)] = (o.pos.copy(), q)
            self.score[i], self.kind[i] = o.score, o.kind
        b.refresh()

    def look_again(self, name):
        """After a short drive: the pods it knows, and name above all, from one picture. They can't be far off. False if it isn't seen."""
        b, d = self.b, self.d
        i = self.m.body(name).id
        frames = self._views(d.xpos[i].copy(), stay=True)
        if frames is None:
            return False
        c = d.xpos[i].copy()
        found = self.pods.find(frames, c[2] - 0.03, c[2] + 0.03, c[:2], 0.06, sure=0.4)
        R0 = d.xmat[i].reshape(3, 3)
        same = [o for o in found if np.linalg.norm(o.pos - c) < 0.015 and np.abs((o.R * R0).sum(0)).min() > np.cos(0.25)]
        if not same:
            return False
        o = min(same, key=lambda o: np.linalg.norm(o.pos - c))
        by = o.pos - c
        for k, p in list(b.pods.items()):  # all have shifted alike
            if len(p) == 2 and np.linalg.norm(p[0] - c) < 0.3:
                b.pods[k] = (p[0] + by, p[1])
        b.refresh()
        self.views = frames
        self.mv.say(f"  looked again: pods {np.round(1e3 * by, 1).tolist()} mm from where it had them")
        return True

    def look_in_bucket(self):
        b, d = self.b, self.d
        if not self.bucket_known and not self.find_bucket():
            return False
        i = self.m.body("pod_bucket").id
        frames = self._views(d.xpos[i] + 0.05 * Z)
        if frames is None:
            return False
        self.views = frames
        c = d.xpos[i].copy()
        found = []  # starting from either picture: each shows corners that are hidden in the other
        for fs in (frames, frames[::-1]):
            found += [o for o in self.pods.find(fs, c[2], c[2] + 0.14, c[:2], wd.BUCKET_R + 0.01)
                      if all(np.linalg.norm(o.pos - p.pos) > 0.012 for p in found)]
        self._pods_seen(found, lambda p: np.hypot(*(p[:2] - c[:2])) < wd.BUCKET_R + 0.03)
        self._note_pods("bucket", found)
        return True

    def _cup(self):
        """(middle of the cup's opening, the cup's axes as columns: across the door, along it, out of it), where the robot has them."""
        s, k = wd.shape(), self.m.body("dw_door_body").id
        D = self.d.xmat[k].reshape(3, 3)
        return self.d.xpos[k] + D @ [0, s.inner, s.cup_z], np.c_[D[:, 0], np.cross(D[:, 1], D[:, 0]), D[:, 1]]

    def _lid_edges(self):
        """The open lid's outline, seen from the cup: its edges show better than the cup's, in a light dispenser above all."""
        if self.seen.lid_latched:
            return None
        c, axes = self._cup()
        plate = max(self._geoms("pod_lid"), key=lambda k: np.prod(self.m.geom_size[k]))
        s = np.abs(axes.T @ self.d.geom_xmat[plate].reshape(3, 3)) @ self.m.geom_size[plate]
        P, D = self.pods._rim(s[:2])
        return P + axes.T @ (self.d.geom_xpos[plate] - c) + [0, 0, s[2]], D

    def _shift_door(self, axes, off, frames=()):
        """The cup was seen that far (m, m, rad) from where it should be. The first time, if it isn't much, the dishwasher stands elsewhere;
        but it stays where it is, so later, or after a drive without a good look round, it is the robot that stands elsewhere. self.moved then says which:
        (how far the dishwasher has moved on the map (m, room), what has been done to the base's pose on it or None, see compose). The
        frames' places go with the base's."""
        b, c = self.b, self._cup()[0]
        by = (axes[:, 0] * off[0] + axes[:, 1] * off[1]) * [1, 1, 0]
        turn = -float(off[2]) if len(off) > 2 else 0.0
        if self.settled or b.since > 0.3 or np.linalg.norm(by) > 0.010 or abs(turn) > 0.01:
            # back to where the cup is on the map, and turned about it
            T = bl.compose((c[0], c[1], turn), bl.inverse((c[0] + by[0], c[1] + by[1], 0.0)))
            b.set_base(*bl.compose(T, b.at), "cup")
            for f in frames:
                f.pos, f.R = bl.move(T, f.pos, f.R)
            self.moved = 0.0, T
        else:
            b.believe("dishwasher", by[0], by[1], 0.0, self.parts.along())
            self.settled, self.moved = True, (by, None)
        b.refresh()
        return by

    def _by_lid(self, frame):
        """With the lid known to be open: roughly where the cup is, by the lid's colour, also if the wheels are some cm off."""
        if self.seen.lid_latched:
            return
        W = self.d.xmat[self.m.body("dw_door_body").id].reshape(3, 3)
        by = self._blob(frame, "pod_lid", self._geoms("pod_lid"), self.d.xpos[self.m.body("pod_lid").id].copy(), W[:, 1], 0.05)
        if by is not None and np.linalg.norm(by) > 0.006:
            axes = self._cup()[1]
            self._shift_door(axes, (by @ axes[:, 0], by @ axes[:, 1]), [frame])

    def look_at_cup(self, dropped=None, again=False, flat=False):
        """From near: the lid, the cup's rim, which tells where the door's middle is to a mm, the pod in the cup, and any beside it.
        dropped: the pod that has just been let go over the cup; flat: one was seen in there and has been felt to lie flat."""
        b, m, d, s = self.b, self.m, self.d, wd.shape()
        if b.part("door") < 1.4:
            return False
        frames = self._views(self._cup()[0], heights=(0.27, 0.32))
        if frames is None:
            return False
        was_in, lid = self.seen.pod_in_cup(), self._lid(frames[0])
        c, axes = self._cup()
        inside, off, share = None, None, {}
        if not self.seen.lid_latched:
            inside, off, share = self.pods.find_lying(frames, c, (wd.CUP_X, wd.CUP_Z), axes, wd.CUP_DEPTH - wd.POD[2], far=0.03, more=self._lid_edges())
        if off is None and lid is None and not again:
            if os.environ.get("HOMEBOT_LOOKS"):
                import imageio.v2 as imageio

                imageio.imwrite(f"{os.environ['HOMEBOT_LOOKS']}/lost_{scene.DISHWASHER}_{self.mv.variant}_{round(d.time)}.jpg", frames[0].rgb[::2, ::2])
            self.mv.say("  neither the cup nor the lid is where it looked: from further away, where is the dishwasher?")
            self.look()
            return self.look_at_cup(dropped, True, flat)
        if off is not None:
            self._shift_door(axes, off, frames)
            if inside is not None:
                if self.moved[1] is not None:
                    inside.pos, inside.R = bl.move(self.moved[1], inside.pos, inside.R)
        elif lid is not None and np.hypot(*lid) < 0.033:
            self._shift_door(axes, (lid[0], lid[1] * np.sign(axes[:, 1] @ d.xmat[m.body("dw_door_body").id].reshape(3, 3)[:, 2])), frames)
        c, axes = self._cup()
        h = c[2]

        def beside(p):
            x, y = axes.T[:2] @ (p - c)
            return abs(x) > wd.CUP_X - 0.005 or abs(y) > wd.CUP_Z - 0.005

        def sticks_out(o):
            return axes[:, 2] @ (o.pos - c) + np.abs(axes[:, 2] @ o.R) @ wd.POD > 0.004

        found = [o for o in self.pods.find(frames, h - 0.03, h + 0.04, c[:2], 0.17, sure=0.42) if self._can_lie(o) and (o.score > 0.55 if beside(o.pos) else sticks_out(o))]
        if flat:
            found, self.white_in = [o for o in found if beside(o.pos)], True
        hue = max((share[n] for n, k in self.pods.colours.items() if k is not None and n in share), default=0.0)
        if inside is None and not flat and hue > 0.1 and all(beside(o.pos) for o in found):
            # something coloured is in there, but it doesn't lie flat: take it to stand on edge, along the cup
            from vision.pods import Pod

            found.append(Pod(c - axes[:, 2] * (wd.CUP_DEPTH - wd.POD[1]), np.c_[axes[:, 0], axes[:, 2], -axes[:, 1]], 0.5, 1.0, max(share, key=share.get)))
        if any(not beside(o.pos) for o in found):
            inside, self.white_in = None, False  # it leans in the cup
        if inside is not None and inside.kind == "white" and inside.score < 0.85:
            inside = None  # white in a white cup hardly shows, and shadows in an empty one can look like it
        if dropped and self.kind.get(m.body(dropped).id) == "white":
            self.white_in = off is not None and not found  # but it was let go over the cup, and it isn't beside it
        if inside is None and (self.white_in or (self.seen.lid_latched and was_in)):
            from vision.pods import Pod

            inside = Pod(c - axes[:, 2] * (wd.CUP_DEPTH - wd.POD[2]), axes.copy(), 0.6, 1.0, "white")
        if inside is not None:
            found.append(inside)
        self._pods_seen(found, lambda p: np.hypot(*(p[:2] - c[:2])) < 0.19 and abs(p[2] - h) < 0.06)
        self._note_pods("cup", found)
        real = self.seen.real
        self.log[-1].update(lid=None if lid is None else round(b.part("lid"), 3), lid_real=round(float(real.d.qpos[real.q["lid_slide"]]), 3), rim=off is not None,
                            in_cup=bool(self.seen.pod_in_cup()), in_cup_real=bool(real.pod_in_cup()),
                            place_mm_deg=(b.miss("dishwasher") * [1e3, 1e3, 57.3]).round(1).tolist())
        self.mv.say(f"  cup: {({k: v for k, v in self.log[-1].items() if k not in ('t', 'look')})}")
        return True

    def _can_lie(self, o):
        """Whether a pod could be there: in the cup, or on the door, not in it. The lid is as blue as some pods, and as long."""
        s, d = wd.shape(), self.d
        i = self.m.body("dw_door_body").id
        D = d.xmat[i].reshape(3, 3)
        x, y, z = D.T @ (o.pos - d.xpos[i])
        up = np.abs(D.T @ o.R)[1] @ wd.POD  # half its height as it lies
        if abs(x) < wd.CUP_X - 0.008 and abs(z - s.cup_z) < wd.CUP_Z - 0.008:
            return y - up > s.inner - wd.CUP_DEPTH - 0.005
        return -0.005 < y - up - s.inner < 0.02

    def _note_pods(self, where, found):
        """For the log: how far each is from the nearest real one."""
        b = self.b
        P = b.d.xpos[b.hidden]
        off = []
        for o in found:
            p = bl.move(bl.inverse(b.E), o.pos)
            off.append(round(1e3 * float(np.linalg.norm(P - p, axis=1).min()), 1))
        self.log.append(dict(t=round(float(self.d.time), 1), look=where, pods=len(found), off_mm=off, score=[round(o.score, 2) for o in found]))
        if where == "bucket":
            self.mv.say(f"  {len(found)} pods seen, mm off: {list(zip(off, [round(o.score, 2) for o in found]))}")

    def room_beside(self, pos, R, half) -> int:
        """At how many places where the fingertips would go down beside a pod the picture shows another pod (or what could be one)."""
        from vision.pods import colour_map

        f, n = self.views[0], 0
        if getattr(self, "_cmap", (None,))[0] is not f:
            self._cmap = (f, colour_map(f.rgb))
        c = self._cmap[1]
        for side in (-1, 1):
            pts = [pos + TIP_Z * R[:, 2] + side * (half + e) * R[:, 1] + a * R[:, 0] for e in (0.008, 0.014) for a in (variants.FINGER_X - 0.008, variants.FINGER_X, variants.FINGER_X + 0.008)]
            uv = np.round(f.project(np.array(pts))).astype(int)
            ok = (uv >= 0).all(1) & (uv[:, 0] < c.shape[1]) & (uv[:, 1] < c.shape[0])
            n += int((c[uv[ok][:, 1], uv[ok][:, 0]] > 0).sum())
        return n

    # ---------------------------------------------------------------- with the hand
    def gap(self):
        """How far apart the fingers are, as the gripper's motor tells (m)."""
        a = self.mv.finger_adr["r"]
        return float(abs(self.d.qpos[a[0]]) + abs(self.d.qpos[a[1]]))

    def doubtful(self, name):
        """Found, but not so surely that it is worth reaching for."""
        return self.score.get(self.m.body(name).id, 1.0) < 0.47

    def find_cup(self):
        """From where the base stands, with an empty hand: where the cup is, by its rim. False if it can't be seen."""
        frames = self._views(self._cup()[0], heights=(0.22, 0.27, 0.32), stay=True)
        if frames is None:
            return False
        self._by_lid(frames[0])
        off, sure = self.pods.find_rim(frames[0], self._cup()[0], (wd.CUP_X, wd.CUP_Z), self._cup()[1], 0.02, more=self._lid_edges())
        if sure < 0.5:
            self.mv.say(f"  the cup doesn't show from here ({sure:.2f})")
            if os.environ.get("HOMEBOT_LOOKS"):
                import imageio.v2 as imageio

                imageio.imwrite(f"{os.environ['HOMEBOT_LOOKS']}/nocup_{scene.DISHWASHER}_{self.mv.variant}_{round(self.d.time)}.jpg", frames[0].rgb[::2, ::2])
            return False
        self._shift_door(self._cup()[1], off)
        self.mv.say(f"  found the cup {np.round(off * [1e3, 1e3, 57.3], 1).tolist()} mm, deg from where it had it ({sure:.2f}); now {(self.b.miss('dishwasher') * [1e3, 1e3, 57.3]).round(1).tolist()} off")
        return True

    def line_up_door(self):
        """With a pod in the hand over the cup: where the cup really is, by its rim. Returns whether it could tell;
        self.moved is what the plan has to be shifted by."""
        b, d, mv = self.b, self.d, self.mv
        self.lost = False
        self.ctrl.run(0.3)
        # the pod hides the middle of the picture: move aside until the cup shows beyond it
        f, (c, axes) = self.wrist.see(), self._cup()
        q0, base = d.qpos[self.ctrl.qadr["r"]].copy(), mv.base()
        u, v = (w / max(np.linalg.norm(w), 1e-6) for w in (-f.R[:, 1] * [1, 1, 0], f.R[:, 0] * [1, 1, 0]))
        h, w = f.rgb.shape[:2]
        rim = c + np.array([[i * wd.CUP_X, j * wd.CUP_Z] for i in (-1, 1) for j in (-1, 1)]) @ axes.T[:2]
        ways = []
        for up in (0.0, 0.03, 0.06, 0.10, 0.14):
            for far in np.arange(0.0, 0.17, 0.01):
                for aside in (0.0, 0.04, -0.04, 0.08, -0.08):
                    by = np.array([0, 0, up]) - u * far - v * aside
                    uv = f.project(rim - by)
                    if (uv[:, 1] > 15).all() and (uv[:, 1] < 0.33 * h).all() and (uv[:, 0] > 15).all() and (uv[:, 0] < w - 15).all():
                        ways.append((np.linalg.norm(by), tuple(by)))
        for _, by in sorted(ways)[:60:2]:
            q1, ok = mv.beside("r", np.r_[base, q0], by)
            if ok:
                break
        else:
            mv.say(f"  can't move to where the cup shows ({len(ways)} ways)")
            return False
        mv.follow("r", np.stack([base, base]), np.stack([q0, q1]), 1.0)
        self.ctrl.run(0.3)
        off, sure = self.pods.find_rim(frame := self.wrist.see(), c, (wd.CUP_X, wd.CUP_Z), axes, 0.02, more=self._lid_edges())
        if os.environ.get("HOMEBOT_LOOKS"):
            import imageio.v2 as imageio

            imageio.imwrite(f"{os.environ['HOMEBOT_LOOKS']}/over_{scene.DISHWASHER}_{mv.variant}_{round(d.time)}.jpg", frame.rgb)
        mv.follow("r", np.stack([base, base]), np.stack([q1, q0]), 1.0)
        if sure < 0.55:
            mv.say(f"  couldn't see the cup from there ({sure:.2f})")
            self.lost = True
            return False
        by = self._shift_door(axes, off)
        mv.say(f"  cup {np.round(1e3 * by[:2], 1).tolist()} mm from where it had it ({sure:.2f}); now {(b.miss('dishwasher')[:2] * 1e3).round(1).tolist()} off")
        return True

    def take_pod(self, name, grip_axis, flip):
        """The pod is between the fingers: from now on it is where it was seen, but in the middle between them and square to them."""
        b, k = self.b, self.m.body(name).id
        p, R = g.tcp_pose(self.m, self.d, "r")
        pos, Rp = R.T @ (self.d.xpos[k] - p), R.T @ self.d.xmat[k].reshape(3, 3)
        pos[1] = 0.0
        y = Rp[:, grip_axis] * flip
        T = _align(y, np.array([0, 1.0, 0]))
        b.pods[k] = ("r", pos, T @ Rp)
        b.refresh()
        P = b.d.xpos[b.hidden]  # for the log: where the real one is
        q = bl.move(bl.inverse(b.E), self.d.xpos[k])
        i = int(np.linalg.norm(P - q, axis=1).argmin())
        turn = np.degrees(np.arccos(np.clip(np.abs((self.d.xmat[k].reshape(3, 3) * bl.move(b.E, P[i], b.d.xmat[b.hidden[i]].reshape(3, 3))[1]).sum(0)).min(), 0, 1)))
        self.mv.say(f"  pod in the hand: {1e3 * np.linalg.norm(P[i] - q):.1f} mm and {turn:.0f} degrees from where it thinks")

    def forget_strays(self):
        """Before the door moves: pods it still has lying about won't be where they were."""
        b, keep = self.b, self.seen.pod_in_cup()
        at = self.d.xpos[self.m.body("pod_bucket").id]
        for k, p in list(b.pods.items()):
            if len(p) == 2 and self.m.body(k).name != keep and np.linalg.norm(p[0][:2] - at[:2]) > 0.15:
                del b.pods[k]
        b.refresh()

    def drop_pod(self, name):
        """It isn't in the hand any more; where it is will have to be seen."""
        self.b.pods.pop(self.m.body(name).id, None)
        self.b.refresh()

    def carry(self, pl, lid=False, hard=False):
        """until() for Mover.follow: while the hand moves a part, the part is where the hand has brought it. It stops early once the
        hand doesn't get on any more near the end of its way, unless hard."""
        b, d, ctrl = self.b, self.d, self.ctrl
        P = np.array([w.pos for w in pl.option.ways])
        t = np.linspace(0, 1, 20)[:, None]
        fine = np.concatenate([a + t * (c - a) for a, c in zip(P[:-1], P[1:])])
        s = np.concatenate([i + t[:, 0] for i in range(len(P) - 1)])
        keys = pl.option.ways[0].parts.keys()
        vals = {k: np.array([w.parts[k] for w in pl.option.ways]) for k in keys}
        site, state = self.m.site("r_tcp").id, dict(n=0, best=0.0, last=None, still=0.0, t0=d.time)

        def until():
            state["n"] += 1
            if state["n"] % 10:
                return False
            p = d.site_xpos[site]
            at = s[int(np.argmin(np.linalg.norm(fine - p, axis=1)))]
            state["best"] = max(state["best"], at)
            if keys:
                b.set_part(**{k: np.interp(state["best"], np.arange(len(P)), v) for k, v in vals.items()})
            if state["last"] is not None:
                dt = d.time - state["last"][1]
                slow = np.linalg.norm(p - state["last"][0]) < 0.004 * dt
                state["still"] = state["still"] + dt if slow else 0.0
            state["last"] = p.copy(), d.time
            return not hard and state["still"] > 0.3 and d.time > state["t0"] + 1.0 and state["best"] > 0.8 * (len(P) - 1)

        return until

    def pushing(self, axis, speed, least=9.0):
        """until() for Mover.follow: the hand presses with that many N along the axis, as the arm's motors tell. The button's spring
        takes 4 at most, so then it is all the way in. Moving the arm takes torque as well: what it
        takes before the hand gets there doesn't count. speed: m/s it is moved at."""
        m, d, ctrl, real = self.m, self.d, self.ctrl, self.b.d
        dof, site = ctrl.dadr["r"], m.site("r_tcp").id
        zero, n, J = real.qfrc_actuator[dof].copy(), [0, 0], np.zeros((3, m.nv))
        trail, steady = [(d.time, d.site_xpos[site].copy())], []

        def until():
            n[0] += 1
            if n[0] < 40 or n[0] % 4:
                return False
            mujoco.mj_jacSite(m, d, J, None, site)
            f = np.linalg.lstsq(J[:, dof].T, real.qfrc_actuator[dof] - zero, rcond=None)[0]
            trail.append((d.time, d.site_xpos[site].copy()))
            old = next((p for t, p in reversed(trail) if t < d.time - 0.06), None)
            far = (trail[-1][1] - trail[0][1]) @ axis
            if 0.002 < far < 0.006:
                steady.append(f @ axis)  # nothing is in the way yet: that is what moving takes
            push = f @ axis - (np.median(steady) if steady else 0.0)
            slow = old is not None and (trail[-1][1] - old) @ axis < 0.7 * speed * 0.06
            n[1] = n[1] + 1 if far > 0.006 and (push > 2 * least or push > least and slow) else 0
            if n[1] >= 3:
                self.mv.say(f"  stopped after {1e3 * (trail[-1][1] - trail[0][1]) @ axis:.1f} mm with {push:.0f} N, button {1e3 * real.qpos[m.joint('start_button').qposadr[0]]:.1f} mm in")
            return n[1] >= 3

        return until


TIP_Z = 0.010  # m beyond the TCP: near the fingertips


def _align(a, b):
    """The smallest turn that brings direction a to b."""
    v, c = np.cross(a, b), float(a @ b) / np.linalg.norm(a)
    n = np.linalg.norm(v)
    return np.eye(3) if n < 1e-9 else _rot(v / n * np.arccos(np.clip(c, -1, 1)))


def by_camera(m, d, variant, seed=0, planner_seed=0, on_step=None, log=print, setup=None, **kw):
    """(cycle.Cycle, Sight) for a robot that has to look for everything, in a scene built with scene.WORKING = True.
    setup(belief) may shift things about before the robot's first look."""
    from cycle import Cycle
    from motions import Controller, Mover
    from planning import ArmPlanner

    b = SeenBelief(m, d, seed=seed)
    if setup:
        setup(b)
    real = RealMachine(b)
    ctrl = Controller(b.bm, b.bd, on_step=on_step)
    ctrl.planner = ArmPlanner(ctrl, seed=planner_seed)
    real.attach(ctrl)
    mv = Mover(ctrl, Seen(b, real), variant, seed=planner_seed, log=log)
    sight = Sight(mv, b, seed)
    return Cycle(mv, sight=sight, **kw), sight
