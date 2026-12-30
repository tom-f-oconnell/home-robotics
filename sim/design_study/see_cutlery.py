"""The robot's own eyes for the cutlery: the camera on the low arm's wrist looks into the basket and
the open drawer from three places, and robot/vision/leaning.py finds the pieces and the slots.

Used by unload_cutlery(..., vision=True). Known beforehand, as on a real robot: the shapes of its
cutlery, where the basket is in the pulled-out rack, and where the organiser's slots are in the
drawer it opened. Not known: which pieces there are, where, which end is up, and what each slot is for.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

import unload_onepost as uo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot"))
from dish_unloading.items import CUTLERY, ITEM_TYPES  # noqa: E402
from dish_unloading.perception import StorageMap  # noqa: E402
from vision import detector  # noqa: E402
from vision.camera import Camera, Frame, Mounting, _turn  # noqa: E402
from vision.leaning import Leaning, LeaningFinder, assign  # noqa: E402

g, scene = uo.g, uo.scene
CAM = "r_wrist_cam"
WALL = 0.11  # height of the basket's walls


class CutleryEyes:
    def __init__(self, sc, u, robot, seed=0, log=print):
        self.sc, self.u, self.robot, self.log = sc, u, robot, log
        self.looks = []  # what each closer look gave, for the log: how sure, kind, mm moved
        self.m, self.d, self.ctrl = sc.model, sc.data, sc.ctrl
        self.finder = LeaningFinder({t: ITEM_TYPES[t].dims for t in CUTLERY})
        self.camera = Camera(self.m, CAM, seed=seed)
        # The camera sits a little differently on the hand than the robot believes. That error turns
        # with the hand, so it is added here rather than by Camera, which keeps it fixed in the room.
        self.camera.dp, self.camera.dr = np.zeros(3), np.zeros(3)
        rng, mt = np.random.default_rng(900 + seed), Mounting()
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

    # ------------------------------------------------------------ the drawer
    def storage(self) -> StorageMap:
        """What each slot of the open drawer is for, and which way the pieces in it face."""
        o, R = self.sc.frame_pose("drawer")
        names = sorted(z for z in self.sc.zones if z.startswith("slot_"))
        slots = []
        for n in names:
            z = self.sc.zones[n]
            mid = np.array([(z.lo[0] + z.hi[0]) / 2, 0.0, scene.SLOT_FLOOR])
            slots.append((o + R @ mid, R @ np.array([0, 1.0, 0]), (z.hi[0] - z.lo[0]) / 2 - 0.003, z.hi[1]))
        frames = self.pictures(o + [0, 0, 0.02], 0.45)
        if len(frames) < 2:
            return StorageMap({}, {})
        got = assign(self.finder.lying(frames, slots))
        detector.forget_boxes()  # not needed for the basket, and it holds a lot of memory
        t2z = {t: names[k] for t, (k, _) in got.items()}
        conv = {names[k]: "+y" if (R.T @ f.R[:, 0])[1] > 0 else "-y" for k, f in got.values()}
        return StorageMap(t2z, conv)

    # ------------------------------------------------------------ the basket
    def _cells(self):
        bx, by = scene.BASKET_X, scene.BASKET_Y
        return [(x0, x1, y0, y1) for x0, x1 in zip(bx[:-1], bx[1:]) for y0, y1 in zip(by[:-1], by[1:])]

    def _in(self, p, room=0.008):
        return np.stack([(p[:, 0] > a - room) & (p[:, 0] < b + room) & (p[:, 1] > c - room) & (p[:, 1] < e + room)
                         for a, b, c, e in self._cells()], 1)

    def stands(self, low, up):
        """Can a piece have its lower end here and point there: on the basket's floor, and through
        the top of the same compartment?"""
        o, R = self.sc.frame_pose("cutlery_basket")
        a, b = (low - o) @ R, up @ R
        top = a + b * ((WALL - a[:, 2]) / np.maximum(b[:, 2], 0.05))[:, None]
        return (self._in(a) & self._in(top)).any(1) & (a[:, 2] > -0.002) & (a[:, 2] < 0.045)

    def cell(self, find) -> int:
        """Which compartment its lower end is in."""
        o, R = self.sc.frame_pose("cutlery_basket")
        up = np.sign(find.R[2, 0]) * find.R[:, 0]
        low = (find.pos - up * ITEM_TYPES[find.type].dims[0] / 2 - o) @ R
        return int(np.argmin([np.hypot(low[0] - (a + b) / 2, low[1] - (c + e) / 2) for a, b, c, e in self._cells()]))

    def closer(self, pos, R, seen, enough=1.1):
        """A second look from where the hand waits, 10 cm before the grip: three pictures a few cm
        apart, with the piece twice as near as in basket(). (type, position, rotation), or None."""
        frames = []
        for dx, dz in ((0.03, -0.03), (-0.03, -0.03), (0.0, 0.0)):
            g.move_tcp_pose(self.ctrl, "r", pos + R[:, 0] * dx + R[:, 2] * dz, R, seconds=0.6)
            self.ctrl.run(0.2)
            frames.append(self._snap())
        f = self.finder.again(frames, Leaning(*seen, 1.0, {}), stands=self.stands)
        ok = f is not None and f.sure > enough
        self.looks.append((round(float(f.sure), 2) if f else 0.0, f.type if f else "", round(1000 * np.linalg.norm(f.pos - seen[1])) if f else None))
        return (f.type, f.pos, f.R) if ok else None

    def basket(self) -> list:
        """The pieces it can make out in the basket, surest first."""
        o, R = self.sc.frame_pose("cutlery_basket")
        bx, by = scene.BASKET_X, scene.BASKET_Y

        frames = self.pictures(o + R @ np.array([(bx[0] + bx[-1]) / 2, (by[0] + by[-1]) / 2, 0.14]), 0.36)
        if len(frames) < 2:
            return []
        c = o + np.array([[x, y, z] for x in (bx[0], bx[-1]) for y in (by[0], by[-1]) for z in (0, 0.12)]) @ R.T
        found = self.finder.find(frames, c.min(0) - [0.1, 0.1, 0], c.max(0) + [0.1, 0.1, 0.12], stands=self.stands)
        # Nearly every piece reaches the floor. One that seems to end above it is probably a longer kind.
        return self.finder.confirm(found, n=8, doubt=lambda low: float(np.clip(20 * (((low - o) @ R)[2] - 0.016), 0, 0.3)))
