"""Scripted expert that unloads the dishwasher with the floating gripper.

It uses the storage map from perception.py, never the episode's ground truth.
Grasps are "assisted" (welds), and the gripper itself does not collide, so this
proves the scene, the placement targets and the success checks, not that a real
gripper could do it. Use it for smoke tests and as a source of rough demos.

Order: everything in the lower rack, push the lower rack in, pull the upper rack
out, everything in the upper rack.
"""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from . import scene
from .env import DishUnloadingEnv, quat_conj, quat_mul
from .items import CUTLERY, ITEM_TYPES
from .perception import StorageMap, infer_storage_map_vision

DOWN = np.array([1.0, 0, 0, 0])
STAGE_Y = -0.18  # y of the free corridor in front of the counter


def _slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if q0 @ q1 < 0:
        q1 = -q1
    dot = np.clip(q0 @ q1, -1, 1)
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(dot)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


class Oracle:
    def __init__(self, env: DishUnloadingEnv, storage: StorageMap | None = None,
                 speed: float = 0.6, on_frame: Callable | None = None, frame_every: int = 40):
        self.env = env
        self.storage = storage or infer_storage_map_vision(env)
        self.speed = speed
        self.on_frame = on_frame
        self.frame_every = frame_every
        self._k = 0

    # --------------------------------------------------------------- motion
    def _step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.env.model, self.env.data)
            self._k += 1
            if self.on_frame and self._k % self.frame_every == 0:
                self.on_frame(self.env)

    def move(self, pos, quat=None, speed=None):
        p0, q0 = self.env.gripper_pose
        quat = q0 if quat is None else np.asarray(quat, float)
        pos = np.asarray(pos, float)
        dist = np.linalg.norm(pos - p0)
        ang = 2 * np.arccos(min(1.0, abs(float(q0 @ quat))))
        dt = self.env.model.opt.timestep
        n = max(10, int(max(dist / (speed or self.speed), ang / 2.0) / dt))
        for i in range(1, n + 1):
            t = i / n
            t = t * t * (3 - 2 * t)
            self.env.set_gripper(p0 + t * (pos - p0), _slerp(q0, quat, t))
            self._step()
        self._step(60)

    def carry_to(self, item_pose_target, quat_item_target, rel):
        """Move so that the held item reaches the given pose. `rel` is the item's
        pose in the gripper frame (pos, quat)."""
        rp, rq = rel
        gq = quat_mul(quat_item_target, quat_conj(rq))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, gq)
        gp = item_pose_target - R.reshape(3, 3) @ rp
        self.move(gp, gq)

    def _rel(self, name):
        m, d = self.env.model, self.env.data
        eq = m.equality(f"grasp_{name}").id
        return m.eq_data[eq, 3:6].copy(), m.eq_data[eq, 6:10].copy()

    # ------------------------------------------------------------- targets
    def target_pose(self, name: str):
        """Where to put this item: (zone, world position of body origin, world quat)."""
        env = self.env
        t = env._item_type[name]
        spec = ITEM_TYPES[t]
        zname = self.storage.type_to_zone[t]
        if zname == "block":
            for k in range(len(scene.BLOCK_SLOTS_X)):
                z = env.zones[f"block_{k}"]
                if not [n for n in env.items_in_zone(z.name) if n != name]:
                    pos = scene.BLOCK_POS + [scene.BLOCK_SLOTS_X[k], 0, 0.035 + spec.dims[0] / 2 + 0.004]
                    return z.name, pos, scene.quat_from_axes(x=[0, 0, -1], z=[1, 0, 0])
            raise RuntimeError("knife block full")
        z = env.zones[zname]
        others = [n for n in env.items_in_zone(zname) if n != name]
        conv = self.storage.conventions.get(zname)
        if z.group == "shelf":
            cx = (z.lo[0] + z.hi[0]) / 2
            cy = (z.lo[1] + z.hi[1]) / 2 + 0.02
            floor = z.lo[2]
            if spec.kind == "plate":
                top = max([env.data.xpos[env.model.body(n).id][2] + spec.dims[1] / 2 for n in others] + [floor])
                return zname, np.array([cx, cy, top + spec.dims[1] / 2 + 0.004]), DOWN
            up = conv != "down"
            quat = DOWN if up else np.array([0, 1.0, 0, 0])
            if t == "bowl":
                zs = [env.data.xpos[env.model.body(n).id][2] for n in others]
                base = max(zs) + 0.024 if zs else floor + (0 if up else spec.dims[2]) + 0.002
                return zname, np.array([cx, cy, base + 0.004]), quat
            # mugs / glasses: first free spot on a grid, back row first
            spots = scene.shelf_spots(z, t)
            r = spots[1][0] - spots[0][0] if len(spots) > 1 else 0.1
            occ = [env.data.xpos[env.model.body(n).id][:2] for n in others]
            for x, y in spots:
                if all(np.linalg.norm(np.array([x, y]) - o) > 0.7 * r for o in occ):
                    zz = floor + (0 if up else spec.dims[2]) + 0.004
                    return zname, np.array([x, y, zz]), quat
            raise RuntimeError(f"no room on {zname}")
        # organiser slot (drawer frame -> world)
        o, R = env.frame_pose("organiser")
        cx = (z.lo[0] + z.hi[0]) / 2 + (0.012 if len(others) % 2 else -0.012)
        tops = [env.to_frame("organiser", env.data.xpos[env.model.body(n).id])[2] for n in others]
        zz = max(tops + [scene.SLOT_FLOOR]) + 0.012
        head = np.array([0, 1.0, 0]) if conv != "-y" else np.array([0, -1.0, 0])
        pos = o + R @ np.array([cx, 0.0, zz])
        return zname, pos, scene.quat_from_axes(x=R @ head, z=R @ np.array([0, 0, 1.0]))

    # ---------------------------------------------------------- behaviours
    def put_away(self, name: str):
        env = self.env
        c = env.item_center(name)
        # approach from above and grab at the centre of mass
        self.move([c[0], c[1], max(c[2] + 0.25, 1.0)], DOWN)
        self.move(c, DOWN, speed=0.3)
        env.grasp(name)
        self._step(50)
        rel = self._rel(name)
        p, q = env.gripper_pose
        self.move([p[0], p[1], 1.08], speed=0.3)  # lift clear of the rack
        zname, tpos, tquat = self.target_pose(name)
        rp, rq = rel
        if zname.startswith("shelf"):
            front = np.array([tpos[0], STAGE_Y, tpos[2] + 0.04])
            self.carry_to(front, tquat, rel)
            self.carry_to(tpos + [0, 0, 0.04], tquat, rel)
            self.carry_to(tpos, tquat, rel)
            env.release()
            self._step(150)
            p, _ = env.gripper_pose
            self.move([p[0], STAGE_Y, p[2] + 0.02])
        else:
            above = tpos + [0, 0, 0.30 if zname.startswith("block") else 0.15]
            self.carry_to(above, tquat, rel)
            self.carry_to(tpos, tquat, rel)
            env.release()
            self._step(150)
            p, _ = env.gripper_pose
            self.move([p[0], p[1], 1.25])

    def move_rack(self, rack: str, q_target: float):
        env = self.env
        h = env.data.geom_xpos[env.model.geom(f"{rack}_handle").id].copy()
        p, _ = env.gripper_pose
        self.move([h[0], STAGE_Y - 0.25, max(h[2] + 0.3, 0.9)], DOWN)
        self.move(h, DOWN, speed=0.3)
        env.grasp(rack)
        self._step(30)
        jid = env.model.joint(f"{rack}_slide").id
        q0 = env.data.qpos[env.model.jnt_qposadr[jid]]
        self.move(h + [0, q_target - q0, 0], speed=0.25)
        env.release()
        self._step(100)
        p, _ = env.gripper_pose
        self.move([p[0], min(p[1], STAGE_Y) - 0.2, p[2] + 0.2])

    def run(self) -> dict:
        lay = self.env.layout
        lower = [i.name for i in lay.to_unload if i.where == "dishwasher_lower"]
        upper = [i.name for i in lay.to_unload if i.where == "dishwasher_upper"]
        # cutlery first (sits in front), then plates from the front of each row
        lower.sort(key=lambda n: (n.split("_")[0] in ("dinner", "side"), -self.env.item_center(n)[0]))
        for n in lower:
            self.put_away(n)
        self.move_rack("lower_rack", 0.0)
        self.move_rack("upper_rack", scene.RACK_OUT_Q)
        for n in upper:
            self.put_away(n)
        self.move([0.3, -0.7, 1.3], DOWN)
        self._step(300)
        return self.env.summary()
