"""The robot's own eyes for the cutlery: the camera on the low arm's wrist looks into the basket and
the open drawer from three places, and robot/vision/leaning.py finds the pieces and the slots.

Used by unload_cutlery(..., vision=True). Known beforehand, as on a real robot: the shapes of its
cutlery, where the basket is in the pulled-out rack, and where the organiser's slots are in the
drawer it opened. Not known: which pieces there are, where, which end is up, and what each slot is for.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np

import unload_onepost as uo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot"))
from dish_unloading.items import CUTLERY, ITEM_TYPES  # noqa: E402
from dish_unloading.perception import StorageMap  # noqa: E402
from vision import detector  # noqa: E402
from vision.camera import Camera, Frame, Mounting, _turn  # noqa: E402
from vision.fingers import HeldFinder, calibrate, mesh_edges, moved  # noqa: E402
from vision.leaning import Leaning, LeaningFinder, assign_margin, together  # noqa: E402

g, scene = uo.g, uo.scene
CAM = "r_wrist_cam"
WALL = 0.11  # height of the basket's walls


class CutleryEyes:
    def __init__(self, sc, u, robot, seed=0, log=print):
        self.sc, self.u, self.robot, self.log = sc, u, robot, log
        self.looks = []  # what each closer look gave, for the log: how sure, kind, mm moved
        self.m, self.d, self.ctrl = sc.model, sc.data, sc.ctrl
        self.finder = LeaningFinder({t: ITEM_TYPES[t].dims for t in CUTLERY})
        self.holds = HeldFinder({t: ITEM_TYPES[t].dims for t in CUTLERY})
        self.near = {}  # how well each kind fitted in the last closer look
        self.right = None  # what to put right in the camera's place on the hand, see calibrate()
        self.camera = Camera(self.m, CAM, seed=seed)
        # The camera sits a little differently on the hand than the robot believes. That error turns
        # with the hand, so it is added here rather than by Camera, which keeps it fixed in the room.
        self.camera.dp, self.camera.dr = np.zeros(3), np.zeros(3)
        self.rng = rng = np.random.default_rng(900 + seed)
        mt = Mounting()
        self.dp, self.dR = mt.pos * rng.standard_normal(3), _turn(mt.rot * rng.standard_normal(3))
        m, d = self.m, self.d
        cam, b = m.camera(CAM).id, m.body("link_r6").id
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.cam_quat[cam])
        p, Rt = g.tcp_pose(m, d, "r")
        R6 = d.xmat[b].reshape(3, 3)
        to_tcp = Rt.T @ R6  # the hand's axes, seen from link_r6
        self.c0 = to_tcp @ m.cam_pos[cam] + Rt.T @ (d.xpos[b] - p)
        self.c1 = to_tcp @ R.reshape(3, 3)

    def close(self):
        self.camera.close()

    # ------------------------------------------------------------ taking pictures
    def _hand(self, eye, look, up):
        z = -look / np.linalg.norm(look)
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1) @ self.c1.T
        return eye - R @ self.c0, R

    def _snap(self):
        f = self.camera.see(self.d)
        if os.environ.get("HOMEBOT_LOOKS"):  # a folder to keep every picture in
            import imageio.v2 as imageio

            Path(os.environ["HOMEBOT_LOOKS"]).mkdir(parents=True, exist_ok=True)
            imageio.imwrite(Path(os.environ["HOMEBOT_LOOKS"]) / f"{self.robot}_{round(self.d.time):05d}s.jpg", f.rgb)
        return Frame(f.rgb, f.depth * 0, f.f, f.pos + f.R @ self.dp, f.R @ self.dR)

    def pictures(self, target, height) -> list[Frame]:
        import unload_cutlery as uc

        ctrl, u = self.ctrl, self.u
        g.set_gripper(ctrl, "r", 0.115, 0.3)  # fingers out of the picture
        around = [(np.array([np.cos(a), np.sin(a), 0.0]), t) for a in np.radians(np.arange(0, 360, 30)) for t in np.radians((0, 15, 30))]
        frames = []
        if self.robot.startswith("tall"):  # three places from where it stands
            ways = []
            for k in (0.07, 0.045):
                for up, tilt in around:
                    look = -uo.Z * np.cos(tilt) + up * np.sin(tilt)
                    side = np.cross(look, up)
                    eyes = [target - look * height + k * (i * up + j * side) for i, j in ((-1, -1), (1, -1), (0, 1))]
                    ways.append([self._hand(e, target - e, up) for e in eyes])
            got = u._plan_any(ways, [], tries=400)
            if got:
                uc._to(ctrl, u, got[0])
                for i, q in enumerate(got[0].qs):
                    if i:
                        ctrl.move_joints("r", q, 1.0)
                        ctrl.run(0.3)
                    frames.append(self._snap())
                return frames
        for a in np.radians((0, 120, 240)):  # the pitch arm drives a little between them
            ways = []
            for up, tilt in around:
                eye = target - (-uo.Z * np.cos(tilt) + up * np.sin(tilt)) * height + 0.07 * np.array([np.cos(a), np.sin(a), 0])
                ways.append([self._hand(eye, target - eye, up)])
            got = u._plan_any(ways, [], tries=600)
            if got:
                uc._to(ctrl, u, got[0])
                frames.append(self._snap())
        return frames

    # ------------------------------------------------------------ what is in the hand
    def _fingers(self):
        """The two fingers' shapes and where they are in the hand's axes, as the gripper's motor tells:
        [(corners, triangles)]."""
        m, d = self.m, self.d
        p, R = g.tcp_pose(m, d, "r")
        out = []
        for i in range(m.ngeom):
            if m.body(m.geom_bodyid[i]).name in g.FINGERS["r"] and m.geom_group[i] == 2 and m.geom_dataid[i] >= 0:
                k = m.geom_dataid[i]
                V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                F = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
                Rg = R.T @ d.geom_xmat[i].reshape(3, 3)
                out.append((V @ Rg.T + R.T @ (d.geom_xpos[i] - p), F))
        return out

    def _in_hand(self):
        """A picture, with the camera's place in the hand's axes."""
        f = self._snap()
        p, R = g.tcp_pose(self.m, self.d, "r")
        return Frame(f.rgb, f.depth, f.f, R.T @ (f.pos - p), R.T @ f.R)

    def calibrate(self):
        """Look at the open fingers to learn where the camera really is on the hand."""
        frames, edges = [], []
        for o in (0.05, 0.02):
            g.set_gripper(self.ctrl, "r", o, 1.0)
            frames.append(self._in_hand())
            e = [mesh_edges(V, F) for V, F in self._fingers()]
            edges.append(tuple(np.concatenate(q) for q in zip(*e)))
        t, w, s = calibrate(frames, edges)
        self.right = (t, w) if s > 0.6 else False  # False: can't tell
        self.log(f"camera on the hand: {np.round(1000 * t, 1).tolist()} mm off, fingers match {s:.2f}")

    def held(self, kind, upper, stay=0.1):
        """What the piece in the fingers is, now that all of it shows. kind: what it was taken for, kept
        unless another fits better by `stay`, counting the last look before the grip too. upper: how far its upper end is above the fingertips."""
        if not self.right or scene.BASKET_SORTED:
            return kind
        p0, R0 = g.tcp_pose(self.m, self.d, "r")
        frames = []
        for x, up in ((0.0, 0.0), (0.04, 0.05), (-0.04, 0.03)):  # so that the background moves; never down
            if up:
                g.move_tcp_pose(self.ctrl, "r", p0 + x * R0[:, 0] + [0, 0, up], R0, seconds=0.8)
            self.ctrl.run(0.3)
            frames.append(moved(self._in_hand(), *self.right))
        self.holds.look(frames, [V[t] for V, F in self._fingers() for t in F])
        gap = sum(abs(self.d.qpos[self.m.joint(f"joint_r7{k}").qposadr[0]]) for k in "lr") + 0.0007 * self.rng.standard_normal()
        got = self.holds.find(upper, gap)
        self.looks.append(["in hand", {o.type: round(o.score, 2) for o in got}, {t: round(v, 2) for t, v in self.near.items()}])
        least = self.near.get(kind, 0.0) - 0.3  # a kind that look had ruled out
        both = {o.type: o.score + max(self.near.get(o.type, least), least) for o in got}
        best = max(both, key=both.get)
        if kind not in self.near:  # no last look to weigh it against
            stay += 0.2
        fits = next(o.score for o in got if o.type == best) > 1.1  # else it hardly made the piece out
        return best if fits and both[best] > both[kind] + stay else kind

    # ------------------------------------------------------------ the drawer
    def storage(self) -> StorageMap:
        """What each slot of the open drawer is for, and which way the pieces in it face."""
        o, R = self.sc.frame_pose("organiser")
        names = sorted(z for z in self.sc.zones if z.startswith("slot_"))
        slots = []
        for n in names:
            z = self.sc.zones[n]
            mid = np.array([(z.lo[0] + z.hi[0]) / 2, 0.0, scene.SLOT_FLOOR])
            slots.append((o + R @ mid, R @ np.array([0, 1.0, 0]), (z.hi[0] - z.lo[0]) / 2 - 0.003, z.hi[1]))
        frames = self.pictures(o + [0, 0, 0.02], 0.45)
        if len(frames) < 2:
            return StorageMap({}, {})
        finds = self.finder.lying(frames, slots)
        got, margin = assign_margin(finds)
        if margin < 0.25:  # two kinds could as well be the other way round: look again, from closer
            frames = self.pictures(o + [0, 0, 0.02], 0.40)
            if len(frames) > 1:
                finds = together(finds, self.finder.lying(frames, slots))
                got, after = assign_margin(finds)
                self.log(f"looked at the drawer twice: sure by {margin:.2f}, then {after:.2f}")
        detector.forget_boxes()  # not needed for the basket, and it holds a lot of memory
        t2z = {t: names[k] for t, (k, _) in got.items()}
        conv = {names[k]: "+y" if (R.T @ f.R[:, 0])[1] > 0 else "-y" for k, f in got.values()}
        return StorageMap(t2z, conv)

    # ------------------------------------------------------------ the basket
    def _cells(self):
        return scene.basket_cells()

    def _in(self, p, room=0.008):
        return np.stack([(p[:, 0] > a - room) & (p[:, 0] < b + room) & (p[:, 1] > c - room) & (p[:, 1] < e + room)
                         for a, b, c, e in self._cells()], 1)

    def stands(self, low, up, only=None):
        """Can a piece have its lower end here and point there: on the basket's floor, and through
        the top of the same compartment? only: in these compartments."""
        o, R = self.sc.frame_pose("cutlery_basket")
        a, b = (low - o) @ R, up @ R
        top = a + b * ((WALL - a[:, 2]) / np.maximum(b[:, 2], 0.05))[:, None]
        h = a[:, 2:] - [scene.basket_raise(k) for k in range(len(self._cells()))]
        ok = self._in(a) & self._in(top) & (h > -0.002) & (h < 0.045)
        return (ok if only is None else ok[:, only]).any(1)

    def cell(self, find) -> int:
        """Which compartment its lower end is in."""
        o, R = self.sc.frame_pose("cutlery_basket")
        up = np.sign(find.R[2, 0]) * find.R[:, 0]
        low = (find.pos - up * ITEM_TYPES[find.type].dims[0] / 2 - o) @ R
        return int(np.argmin([np.hypot(low[0] - (a + b) / 2, low[1] - (c + e) / 2) for a, b, c, e in self._cells()]))

    def _free(self, to, R) -> bool:
        """Can the hand go straight there: in the same posture, and touching nothing on the way?"""
        m, d, ctrl = self.m, self.d, self.ctrl
        d2 = mujoco.MjData(m)
        c2 = type(ctrl)(m, d2)
        d2.qpos[:] = d.qpos
        mujoco.mj_forward(m, d2)
        already = {b for _, b in g.robot_collisions(m, d2, tol=0.001)}
        q0, p0 = d.qpos[ctrl.qadr["r"]].copy(), g.tcp_pose(m, d, "r")[0]
        for f in (0.33, 0.67, 1.0):
            p = p0 + f * (to - p0)
            q, _ = c2._ik_once("r", p, False, 150, None, R)
            d2.qpos[c2.qadr["r"]] = q
            mujoco.mj_forward(m, d2)
            pq, Rq = g.tcp_pose(m, d2, "r")
            if np.linalg.norm(pq - p) > 0.008 or np.trace(Rq.T @ R) < 1 + 2 * np.cos(0.1) or np.abs(q[1:] - q0[1:]).max() > 0.7:
                return False
            if {b for _, b in g.robot_collisions(m, d2, tol=0.001)} - already:
                return False
        return True

    def closer(self, pos, R, seen, enough=1.1):
        """A second look from where the hand waits, 10 cm before the grip: three pictures a few cm
        apart, with the piece twice as near as in basket(). (type, position, rotation), or None."""
        frames = []
        for dx, dz in ((0.03, -0.03), (-0.03, -0.03), (0.0, 0.0)):
            # less far aside, or further back, where the arm would have to fold over or touch something
            for k, back in ((1, 0), (1, 0.03), (0.6, 0), (0.6, 0.03), (0.3, 0.05)) if dx else ((1, 0), (1, 0.03)):
                to = pos + R[:, 0] * dx * k + R[:, 2] * (dz - back)
                if self._free(to, R):
                    g.move_tcp_pose(self.ctrl, "r", to, R, seconds=0.6)
                    self.ctrl.run(0.2)
                    frames.append(self._snap())
                    break
        with self._only(seen[0] if scene.BASKET_SORTED else None):
            f = self.finder.again(frames, Leaning(*seen, 1.0, {}), stands=self.stands)
        ok = f is not None and f.sure > enough
        self.near = {t: a + b for t, (a, b) in f.scores.items()} if f else {}
        self.looks.append((round(float(f.sure), 2) if f else 0.0, f.type if f else "", round(1000 * np.linalg.norm(f.pos - seen[1])) if f else None))
        return (f.type, f.pos, f.R) if ok else None

    @contextmanager
    def _only(self, kind):
        """Look for just this kind (None: any), as in a compartment loaded with nothing else."""
        every = self.finder.cat
        self.finder.cat = every if kind is None else {kind: every[kind]}
        yield
        self.finder.cat = every

    def basket(self, empty=()) -> list:
        """The pieces it can make out in the basket, surest first. empty: wells with nothing left in them."""
        o, R = self.sc.frame_pose("cutlery_basket")
        bx, by = scene.BASKET_X, scene.BASKET_Y

        frames = self.pictures(o + R @ np.array([(bx[0] + bx[-1]) / 2, (by[0] + by[-1]) / 2, 0.14]), 0.36)
        if len(frames) < 2:
            return []
        c = o + np.array([[x, y, z] for x in (bx[0], bx[-1]) for y in (by[0], by[-1]) for z in (0, 0.12)]) @ R.T
        out = []
        if scene.BASKET_SORTED and scene.BASKET_WELLS:  # what each well may hold is known
            c = np.array(self._cells())
            c = np.array([o + R @ np.array([x, y, z]) for x in (c[:, 0].min(), c[:, 1].max())
                          for y in (c[:, 2].min(), c[:, 3].max()) for z in (0.03, 0.2)])
            wide = self.finder.look(frames, [c.min(0) - 0.02, c.max(0) + 0.02])
            for k, (x0, x1, y0, y1) in enumerate(self._cells()):
                if k not in empty:
                    low = o + R @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.012 + scene.basket_raise(k)])
                    ok = lambda *a, k=k: self.stands(*a, only=[k])  # noqa: E731
                    out.append(self.finder.standing(frames, scene.basket_kind(k), low, ok, wide=wide))
            return sorted((f for f in out if f), key=lambda f: -f.sure)
        for t in CUTLERY if scene.BASKET_SORTED else (None,):
            cells = [k for k in range(len(self._cells())) if scene.basket_kind(k) == t]
            h = scene.basket_raise(cells[0])
            with self._only(t):
                found = self.finder.find(frames, c.min(0) - [0.1, 0.1, 0], c.max(0) + [0.1, 0.1, 0.12], stands=lambda *a: self.stands(*a, only=cells))
                # Nearly every piece reaches the floor. One that seems to end above it is probably a longer kind.
                out += self.finder.confirm(found, n=8, doubt=lambda low: float(np.clip(20 * (((low - o) @ R)[2] - h - 0.016), 0, 0.3)))
        return sorted(out, key=lambda f: -f.sure)
