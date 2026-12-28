"""AhaRobot unloading the dishwasher with real (physics) grasps.

Uses the shared manipulation layer in robot/aharobot/grasping.py (base planning,
driving, contact grasps, carrying) and the unloading-specific grasp choices in
grasp_choices.py. Nothing is welded: if the fingers slip, the item drops.

Status (2026-12-28): cutlery from the basket into the drawer organiser only, since
that is what AhaRobot can reach as built. Works end to end for some pieces (2 of 26
over 4 layouts); most fail at the grasp or slip out while lifting or driving. See
the README. Cupboard items would need `lift_extra` (a hypothetical taller lift, see
robot.py) and are not attempted yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import scene
from .env import DishUnloadingEnv
from .grasp_choices import grasp_poses
from .items import CUTLERY, ITEM_TYPES
from .perception import StorageMap, infer_storage_map_vision
from .robot import CHASSIS_FRONT, CHASSIS_HALF_WIDTH, aharobot_controller, scene_with_aharobot

aharobot_controller()  # puts robot/aharobot on sys.path
import grasping as G  # noqa: E402
from aharobot_utils import Controller  # noqa: E402

HOME = np.array([0.8, 0.236, 0.863, 1.099, 0, 0, 0.03, -0.03,
                 0.8, -0.236, -0.864, 2.041, 0, 0, 0.03, -0.03])
START_BASE = (-0.7, -0.95, np.pi / 2)
CLEAR_Y = -1.15  # corridor in front of the open door and drawer
DRIVE_SPEED = 0.15  # m/s; faster swings thin cutlery out of the fingers
TRAVEL_LIFT = 1.18  # lift while the base moves: a hanging knife clears the open drawer (0.86 m)


class AhaRobotUnloadEnv(DishUnloadingEnv):
    """DishUnloadingEnv with AhaRobot instead of the floating gripper."""

    def __init__(self, *args, lift_extra: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.lift_extra = lift_extra

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._seed = seed
        self.layout = scene.sample_layout(self._seed, self.fill)
        self._seed += 1
        xml = scene.build_mjcf(self.layout, gripper=False)
        self.model = scene_with_aharobot(xml, lift_extra=self.lift_extra)
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        upper_out = bool(options and options.get("upper_rack_out"))
        rack = "upper_rack_slide" if upper_out else "lower_rack_slide"
        d.qpos[m.joint(rack).qposadr[0]] = scene.RACK_OUT_Q
        if upper_out:  # items were laid out for the upper rack pushed in
            off = np.array([0, scene.RACK_OUT_Q, 0])
            for it in self.layout.items:
                if it.where == "dishwasher_upper":
                    adr = m.joint(f"{it.name}_free").qposadr[0]
                    d.qpos[adr:adr + 3] += off
        d.qpos[m.joint("drawer_slide").qposadr[0]] = scene.DRAWER_OPEN_Q
        a = m.joint("joint_r1").qposadr[0]
        d.qpos[a:a + 16] = HOME
        for j, v in zip(("base_x", "base_y", "base_yaw"), START_BASE):
            d.qpos[m.joint(j).qposadr[0]] = v
        mujoco.mj_forward(m, d)
        self.grasped = None
        self._item_names = [i.name for i in self.layout.items]
        self._item_type = {i.name: i.type for i in self.layout.items}
        self._grasp_bodies = list(self._item_names)
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.ctrl = Controller(m, d)
        for s in "rl":
            self.ctrl.set(G.GRIPPER[s], 0.03)
        self.settle(800)
        return self._obs(), {}

    @property
    def gripper_pose(self):
        return G.tcp_pose(self.model, self.data, "r")

    def evaluate(self):
        res = super().evaluate()
        for r in res:  # an item still in a hand is not put away
            if any(G.holding(self.model, self.data, s, r.name) for s in "rl"):
                r.settled = r.success = False
        return res


@dataclass
class Attempt:
    item: str
    stage: str  # where it stopped: "plan_pick", "grasp", "lift", "plan_place", "placed"
    ok: bool
    note: str = ""


@dataclass
class UnloadReport:
    attempts: list[Attempt] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


class AhaRobotUnloader:
    """Scripted (not learned) unloading with AhaRobot's right arm."""

    def __init__(self, env: AhaRobotUnloadEnv, storage: StorageMap | None = None,
                 on_frame=None, frame_every: int = 50):
        self.env = env
        self.storage = storage or infer_storage_map_vision(env)
        self.side = "r"
        self.log = []
        self._k = 0
        self.on_frame = on_frame
        self.frame_every = frame_every
        if on_frame is not None:
            env.ctrl.on_step = self._frame

    def _frame(self, m, d):
        self._k += 1
        if self._k % self.frame_every == 0:
            self.on_frame(self.env)

    # -------------------------------------------------------------- skills
    def _footprint_blocked(self, bx, by, yaw, margin=0.06):
        """Chassis rectangle (grown by `margin`) overlapping the open drawer or the
        open dishwasher door. Contact checks alone let the base graze them."""
        e = self.env
        keep = []
        dq = e.data.qpos[e.model.joint("drawer_slide").qposadr[0]]
        if dq < -0.1:
            front = scene.DRAWER_CLOSED_Y + dq - 0.30
            keep.append((scene.DRAWER_X[0] - 0.01, scene.DRAWER_X[1] + 0.01, front, 0.0))
        keep.append((scene.DW_X[0] - 0.02, scene.DW_X[1] + 0.02, -0.64, 0.0))  # door, always open
        xs = np.linspace(-0.583 - margin, CHASSIS_FRONT + margin, 12)
        ys = np.linspace(-CHASSIS_HALF_WIDTH - margin, CHASSIS_HALF_WIDTH + margin, 8)
        c, sn = np.cos(yaw), np.sin(yaw)
        for lx in xs:
            for ly in ys:
                wx, wy = bx + c * lx - sn * ly, by + sn * lx + c * ly
                for x0, x1, y0, y1 in keep:
                    if x0 <= wx <= x1 and y0 <= wy <= y1:
                        return True
        return False

    def _path_blocked(self, bx, by, yaw, ignore=()):
        """drive_base comes in straight from (bx, CLEAR_Y) at the final yaw; veto base
        poses whose approach would sweep the chassis through a fixture (an open
        drawer gets shoved shut otherwise)."""
        e = self.env
        m = e.model
        d2 = mujoco.MjData(m)
        d2.qpos[:] = e.data.qpos
        for side in "rl":  # arms as they will be while driving
            a = e.ctrl.qadr[side][0]
            d2.qpos[a] = max(d2.qpos[a], TRAVEL_LIFT)
        for y in np.linspace(CLEAR_Y, by, 8):
            if self._footprint_blocked(bx, y, yaw):
                return True
            G._set_base(m, d2, bx, y, yaw)
            mujoco.mj_forward(m, d2)
            if [h for h in G.robot_collisions(m, d2, ignore) if not h[1].startswith(tuple(e._item_names))]:
                return True
        return False

    def _plan(self, poses, near, ignore):
        e = self.env
        return G.plan_base(e.model, e.data, self.side, poses, near=near, ignore=ignore,
                           keep_out=lambda x, y, yaw: self._path_blocked(x, y, yaw, ignore))

    def _travel_lift(self):
        """Raise both lifts so nothing on the arms is below drawer/counter height."""
        e = self.env
        for side in "rl":
            q = np.array([e.data.ctrl[a] for a in e.ctrl.aids[side]])
            if q[0] < TRAVEL_LIFT:
                q[0] = TRAVEL_LIFT
                e.ctrl.move_joints(side, q, 0.8)

    def _stow(self, name):
        """Bring a held item up and in close to the column before driving, so it
        swings less: TCP 30 cm ahead of the base at travel height."""
        e, s = self.env, self.side
        m, d = e.model, e.data
        bx, by, yaw = (d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw"))
        p, R = G.tcp_pose(m, d, s)
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        side_off = np.array([np.sin(yaw), -np.cos(yaw), 0.0]) * 0.15  # right of centre
        target = np.array([bx, by, 0.0]) + fwd * 0.30 + side_off
        target[2] = TRAVEL_LIFT + 0.227 - 0.087 - 0.19 + 0.05
        q, err = e.ctrl.ik_pose(s, target, R)
        if err < 0.02:
            e.ctrl.move_joints(s, q, 2.0)
        other = "l" if s == "r" else "r"
        qo = np.array([d.ctrl[a] for a in e.ctrl.aids[other]])
        qo[0] = max(qo[0], TRAVEL_LIFT)
        e.ctrl.move_joints(other, qo, 0.5)

    def _go(self, plan):
        e, s = self.env, self.side
        self._travel_lift()
        q = np.array(plan.qs[0], float)
        q[0] = max(q[0], TRAVEL_LIFT)
        e.ctrl.move_joints(s, q, 1.0)
        G.drive_base(e.ctrl, *plan.base, clear_y=CLEAR_Y, speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        e.ctrl.move_joints(s, plan.qs[0], 0.8)

    def pick(self, name: str) -> Attempt:
        e, s = self.env, self.side
        m, d = e.model, e.data
        b = m.body(name).id
        pos, R = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        failed = []
        for gname, tcp, Rt, opening in grasp_poses(e._item_type[name], pos, R):
            pre = (tcp - Rt[:, 2] * 0.10, Rt)
            # other dishwasher items may get nudged by the fingers; that's allowed
            loose = [i.name for i in e.layout.to_unload]
            plan = self._plan([pre, (tcp, Rt)], near=tcp[:2], ignore=loose)
            if plan is None:
                continue
            G.set_gripper(e.ctrl, s, opening, 0.3)
            self._go(plan)
            G.move_tcp_pose(e.ctrl, s, *pre, seconds=1.0)
            G.move_tcp_pose(e.ctrl, s, tcp, Rt, seconds=1.0)
            G.close_gripper(e.ctrl, s)
            if not G.holding(m, d, s, name):
                G.set_gripper(e.ctrl, s, opening, 0.3)
                G.move_tcp_pose(e.ctrl, s, *pre, seconds=0.8)
                failed.append(gname)
                continue
            p, Rnow = G.tcp_pose(m, d, s)
            G.move_tcp_pose(e.ctrl, s, p + [0, 0, 0.25], Rnow, seconds=2.0)
            if not G.holding(m, d, s, name):
                return Attempt(name, "lift", False, f"{gname}: dropped while lifting")
            return Attempt(name, "picked", True, gname)
        if failed:
            return Attempt(name, "grasp", False, f"fingers not both on the item ({', '.join(failed)})")
        return Attempt(name, "plan_pick", False, "no base pose reaches a grasp")

    def place_cutlery(self, name: str, tilt_deg: float = 40.0) -> Attempt:  # noqa: C901
        """Lay a piece of cutlery flat in its organiser slot, facing the slot's way.

        The piece hangs from the gripper by its upper end. Hold it tilted by
        `tilt_deg` from vertical, leaning along the slot, touch the far end down
        near the end of the slot and let go: it falls back flat with the free end
        where it touched. So the lean direction picks which way the head ends up.
        """
        e, s = self.env, self.side
        m, d = e.model, e.data
        t = e._item_type[name]
        L = ITEM_TYPES[t].dims[0]
        zone = self.storage.type_to_zone[t]
        head = self.storage.conventions.get(zone, "+y")
        self._stow(name)
        rel = G.grasp_transform(m, d, s, name)
        # which end is in the fingers? item x axis = handle -> head
        b = m.body(name).id
        held_is_head = d.xmat[b].reshape(3, 3)[2, 0] > 0  # head pointing up = head held
        o, Rd = e.frame_pose("drawer")
        h = Rd @ np.array([0, 1.0 if head == "+y" else -1.0, 0])
        lean = -h if held_is_head else h  # free end falls toward `lean`
        th = np.deg2rad(tilt_deg)
        free_dir = np.sin(th) * lean + np.cos(th) * np.array([0, 0, -1.0])  # from held to free end
        z = e.zones[zone]
        n_in = len(e.items_in_zone(zone))
        cx = (z.lo[0] + z.hi[0]) / 2 + 0.012 * (-1) ** n_in
        # free end touches down 4 cm short of the slot end it leans toward
        end_local = np.array([cx, 0.0, scene.SLOT_FLOOR + 0.025])
        end_local[1] += (z.hi[1] - 0.04) * np.sign((Rd.T @ lean)[1])
        free_end = o + Rd @ end_local
        centre = free_end - free_dir * L / 2
        # item x axis is handle -> head; if the head is held, the free end is the handle
        x_item = free_dir * (-1 if held_is_head else 1)
        best = None
        for roll in np.deg2rad([0, 90, 180, 270, 45, 135, 225, 315]):
            ref = G.rot_about(x_item, roll) @ np.cross(x_item, lean + [0, 0, 0.01])
            iR = np.stack([x_item, ref / np.linalg.norm(ref), np.cross(x_item, ref / np.linalg.norm(ref))], axis=1)
            place = G.tcp_for_item(rel, centre, iR)
            above = G.tcp_for_item(rel, centre + [0, 0, 0.12], iR)
            plan = self._plan([above, place], near=free_end[:2], ignore=[name])
            if plan is not None:
                best = (plan, above, place)
                break
        if best is None:
            return Attempt(name, "plan_place", False, "no base pose lowers it into the slot")
        plan, above, place = best
        self.log.append(("place_base", name, np.round(plan.base, 2).tolist()))
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while raising the arm")
        G.drive_base(e.ctrl, *plan.base, clear_y=CLEAR_Y, speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while driving")
        G.move_tcp_pose(e.ctrl, s, *above, seconds=1.5)
        G.move_tcp_pose(e.ctrl, s, *place, seconds=1.0)
        G.set_gripper(e.ctrl, s, 0.03, 0.6)
        pr, Rr = G.tcp_pose(m, d, s)
        G.move_tcp_pose(e.ctrl, s, pr - Rr[:, 2] * 0.06 + [0, 0, 0.10], Rr, seconds=0.8)
        e.ctrl.run(0.8)
        r = {x.name: x for x in e.evaluate()}[name]
        return Attempt(name, "placed", r.correct_zone, f"zone={r.zone} aligned={r.oriented}")

    def place_on_counter(self, name: str, xy=(-0.75, 0.30), drop: float = 0.01, flat: bool = False) -> Attempt:
        """Set a held item down on the bare left counter, in whatever orientation it is
        held, lowest point `drop` above the top, and let go. Cutlery hanging from
        the fingers falls flat ("tipping it out")."""
        e, s = self.env, self.side
        m, d = e.model, e.data
        self._stow(name)
        rel = G.grasp_transform(m, d, s, name)
        b = m.body(name).id
        iR = d.xmat[b].reshape(3, 3).copy()
        if flat:  # turn it to lie flat (plates): item z up, keep its heading
            z = np.array([0, 0, 1.0])
            x = iR[:, 0] - z * (iR[:, 0] @ z)
            x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-3 else np.array([1.0, 0, 0])
            iR = np.stack([x, np.cross(z, x), z], axis=1)
            # same rotation applied about the item origin, so recompute `low` from it
        # lowest point of the item below its body origin, from its geoms' AABBs
        Rnow = d.xmat[b].reshape(3, 3)
        low = 0.0
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b:
                continue
            # geom centre and orientation in the item frame, then in the target frame
            gc = Rnow.T @ (d.geom_xpos[g] - d.xpos[b])
            gR = iR @ (Rnow.T @ d.geom_xmat[g].reshape(3, 3))
            low = min(low, (iR @ gc)[2] - (np.abs(gR) @ m.geom_aabb[g, 3:])[2])
        ipos = np.array([xy[0], xy[1], scene.COUNTER_Z - low + drop])
        place = G.tcp_for_item(rel, ipos, iR)
        above = G.tcp_for_item(rel, ipos + [0, 0, 0.10], iR)
        plan = self._plan([above, place], near=ipos[:2], ignore=[name])
        if plan is None:
            return Attempt(name, "plan_place", False, "no base pose sets it on the counter")
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while stowing")
        G.drive_base(e.ctrl, *plan.base, clear_y=CLEAR_Y, speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while driving")
        G.move_tcp_pose(e.ctrl, s, *above, seconds=1.5)
        G.move_tcp_pose(e.ctrl, s, *place, seconds=1.0)
        G.set_gripper(e.ctrl, s, 0.04, 0.6)
        pr, Rr = G.tcp_pose(m, d, s)
        G.move_tcp_pose(e.ctrl, s, pr - Rr[:, 2] * 0.08, Rr, seconds=0.8)
        e.ctrl.run(1.0)
        on = abs(d.xipos[b][2] - scene.COUNTER_Z) < 0.15 and d.xipos[b][1] > 0
        return Attempt(name, "on_counter", bool(on), f"z={d.xipos[b][2]:.3f}")

    def run(self, types=CUTLERY) -> UnloadReport:
        rep = UnloadReport()
        todo = [i.name for i in self.env.layout.to_unload if i.type in types]
        for name in todo:
            a = self.pick(name)
            rep.attempts.append(a)
            if not a.ok:
                continue
            if self.env._item_type[name] in CUTLERY:
                rep.attempts.append(self.place_cutlery(name))
        res = [r for r in self.env.evaluate() if r.type in types]
        rep.summary = {
            "items": len(res),
            "put_away": sum(r.success for r in res),
            "aligned": sum(r.success and r.oriented for r in res),
        }
        return rep
