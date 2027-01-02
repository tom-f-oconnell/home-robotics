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
from .grasp_choices import grasp_poses, tight_grasp_poses
from .items import CUTLERY, ITEM_TYPES
from .perception import StorageMap, infer_storage_map_vision
from .robot import CHASSIS_BACK, CHASSIS_FRONT, CHASSIS_HALF_WIDTH, aharobot_controller, scene_with_aharobot

aharobot_controller()  # puts robot/aharobot on sys.path
import grasping as G  # noqa: E402
from aharobot_utils import Controller  # noqa: E402
from variants import ROBOTS  # noqa: E402

HOME = np.array([0.8, 0.236, 0.863, 1.099, 0, 0, 0.03, -0.03,
                 0.8, -0.236, -0.864, 2.041, 0, 0, 0.03, -0.03])
# HYPOTHETICAL pitch-shoulder arms (robot/aharobot/build_pitch_arm.py): arms folded up
HOME_PITCH = np.array([0.8, 0, -1.3, 2.5, 0.4, 0, 0.03, -0.03,
                       0.8, 0, -1.3, 2.5, 0.4, 0, 0.03, -0.03])
START_BASE = (-0.7, -0.95, np.pi / 2)


def clear_y() -> float:
    """Base y of the corridor in front of the open door and drawer."""
    return -1.15 + scene.DOOR_FRONT_Y + 0.62


DRIVE_SPEED = 0.15  # m/s; faster swings thin cutlery out of the fingers
TRAVEL_LIFT = 1.18  # lift while the base moves: a hanging knife clears the open drawer (0.86 m)


class AhaRobotUnloadEnv(DishUnloadingEnv):
    """DishUnloadingEnv with AhaRobot instead of the floating gripper."""

    def __init__(self, *args, lift_extra: float | None = None, gripper: str | None = None,
                 variant: str = "stock", noslip: int = 10, **kw):
        super().__init__(*args, **kw)
        self.lift_extra = lift_extra
        self.gripper = gripper
        self.variant = variant
        # MuJoCo's extra friction pass. At 0, held dishes creep out of closed fingers (a bowl held
        # by its foot drops within 3 s); with it on they stay put, but runs are several times slower.
        self.noslip = noslip

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._seed = seed
        self.layout = scene.sample_layout(self._seed, self.fill)
        self._seed += 1
        if options and options.get("only"):  # leave out everything else, for speed: "plates", "cutlery" or "upper"
            def group(i):
                return "upper" if i.where == "dishwasher_upper" else "plates" if "plate" in i.type else "cutlery"
            self.layout.items = [i for i in self.layout.to_unload if group(i) == options["only"]]
        xml = scene.build_mjcf(self.layout, gripper=False, removable_basket=True)
        self.model = scene_with_aharobot(xml, lift_extra=self.lift_extra, gripper=self.gripper,
                                         variant=self.variant)
        self.model.opt.noslip_iterations = self.noslip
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
        d.qpos[a:a + 16] = HOME if ROBOTS[self.variant].arms == "scara" else HOME_PITCH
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
    def _footprint_blocked(self, bx, by, yaw, margin=0.06, counter=False):
        """Chassis rectangle (grown by `margin`) overlapping the open drawer or the
        open dishwasher door. Contact checks alone let the base graze them."""
        e = self.env
        keep = []
        dq = e.data.qpos[e.model.joint("drawer_slide").qposadr[0]]
        if dq < -0.1:
            front = scene.DRAWER_CLOSED_Y + dq - 0.30
            keep.append((scene.DRAWER_X[0] - 0.01, scene.DRAWER_X[1] + 0.01, front, 0.0))
        keep.append((scene.DW_X[0] - 0.02, scene.DW_X[1] + 0.02, scene.DOOR_FRONT_Y - 0.02, 0.0))  # door, always open
        xs = np.linspace(CHASSIS_BACK - margin, CHASSIS_FRONT + margin, 12)
        ys = np.linspace(-CHASSIS_HALF_WIDTH - margin, CHASSIS_HALF_WIDTH + margin, 8)
        c, sn = np.cos(yaw), np.sin(yaw)
        lx, ly = (a.ravel() for a in np.meshgrid(xs, ys))
        wx, wy = bx + c * lx - sn * ly, by + sn * lx + c * ly
        if counter and wy.max() > margin - 0.01:  # the cabinets, all along y = 0
            return True
        return any(np.any((x0 <= wx) & (wx <= x1) & (y0 <= wy) & (wy <= y1)) for x0, x1, y0, y1 in keep)

    def _path_blocked(self, bx, by, yaw, ignore=()):
        """drive_base comes in straight from (bx, clear_y()) at the final yaw; veto base
        poses whose approach would sweep the chassis through a fixture (an open
        drawer gets shoved shut otherwise)."""
        e = self.env
        m = e.model
        d2 = mujoco.MjData(m)
        d2.qpos[:] = e.data.qpos
        for side in "rl":  # arms as they will be while driving
            a = e.ctrl.qadr[side][0]
            d2.qpos[a] = max(d2.qpos[a], TRAVEL_LIFT)
        for y in np.linspace(clear_y(), by, 8):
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

    def _plan_any(self, options, ignore, tries=1500, stats=None, **kw):
        """Base pose and arm targets for one of several ways to do something (each a list of TCP
        poses), base and arm solved together. Returns (plan, option index) or None."""
        e = self.env
        m, d = e.model, e.data
        x, y, yaw = (d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw"))
        if self._footprint_blocked(x, y, yaw, margin=0.02):  # closer to the door or drawer than planned
            # (nudged there while grasping): every drive would start blocked, so back straight out first
            self._travel_lift()
            G.drive_base(e.ctrl, x, clear_y(), yaw, clear_y=None, speed=DRIVE_SPEED)
        start = [d.qpos[m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw")]

        def no_way(x, y, yaw):  # the drive there, as _go will do it
            return G.base_path(start, x, y, yaw, clear_y(),
                               lambda *b: self._footprint_blocked(*b, margin=0.02)) is None

        return G.solve_base(m, d, self.side, options, ignore=ignore, tries=tries, stats=stats, path_blocked=no_way,
                            keep_out=lambda *b: self._footprint_blocked(*b, margin=0.03, counter=True), **kw)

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
        now = d.qpos[e.ctrl.qadr[s]].copy()
        for out in (0.0, 0.08, 0.16, -0.06):
            q, err = e.ctrl.ik_pose(s, target + out * fwd, R)
            if err < 0.02:
                break
        else:  # at least above the counter and the open drawer: what hangs low would shove that shut
            q = now.copy()
            q[0] = min(now[0] + max(0.0, target[2] - p[2]), m.jnt_range[m.jnt_qposadr.tolist().index(e.ctrl.qadr[s][0])][1])
        up = now.copy()
        up[0] = max(now[0], q[0])
        e.ctrl.move_joints(s, up, max(0.5, (up[0] - now[0]) / 0.25))  # clear of the basket first
        turn = np.abs(q[1:] - now[1:]).max()
        e.ctrl.move_joints(s, q, max(2.0, turn / 0.6))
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
        G.drive_base(e.ctrl, *plan.base, clear_y=clear_y(), speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        e.ctrl.move_joints(s, plan.qs[0], 0.8)

    def pick(self, name: str, seen=None, skip=(), closer=None) -> Attempt:
        """seen: (type, position, rotation) as found by the robot's own camera. Without it the
        pose comes from the simulator. `name` is then only the piece nearest to it, and the
        Attempt names the piece that is really in the fingers. skip: grasps not to try again; those
        tried are in self.tried afterwards. closer(hand position, rotation, seen): a second look from
        where the hand waits before the grip, giving the corrected `seen`, or None if unsure; the last
        one is in self.seen afterwards."""
        e, s = self.env, self.side
        self.seen = seen
        kind = seen[0] if seen else e._item_type[name]
        m, d = e.model, e.data
        b = m.body(name).id
        failed = []

        def look(tight=False):
            pose = seen[1:] if seen else (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy())
            if tight:
                w = tight_grasp_poses(kind, *pose)
                return w + [(n, p, Rw @ np.diag([-1.0, -1.0, 1.0]), o) for n, p, Rw, o in w]
            w = grasp_poses(kind, *pose,
                            max_open=0.18 if e.gripper == "wide_flat_pads" else 0.12)
            if seen:  # the camera is up to 1 cm off: also with the fingers further apart
                w = [(n + "_wide", p, Rw, o + 0.014) for n, p, Rw, o in w] + w
            # the same grasps with the hand rolled half a turn
            return w + [(n, p, Rw @ np.diag([-1.0, -1.0, 1.0]), o) for n, p, Rw, o in w]

        used, blocked, replans = set(skip), set(), 0
        self.tried = used
        knife_or_fork = kind in CUTLERY + ("chef_knife",)
        # other dishwasher items may get nudged by the fingers; that's allowed
        loose = [i.name for i in e.layout.to_unload]
        # a missed grasp moves the piece: by camera, go back for a full look soon
        while len(failed) < ((4 if closer else 2) if seen else 5 if knife_or_fork else 3):
            seen_at = d.xpos[b].copy()
            ways = [w for w in look() if w[0] not in used and w[0] not in blocked]
            if knife_or_fork:
                ways = [w for w in ways if self._nothing_between(b, *w[1:])]
                if kind in CUTLERY:  # where the hand has room, or else would only nudge other pieces
                    standing = abs((seen[2] if seen else d.xmat[b].reshape(3, 3))[2, 0]) > 0.4
                    tight = [w for w in look(tight=True) if w[0] not in used and w[0] not in blocked
                             and self._nothing_between(b, *w[1:])] if standing else []
                    # last, with a finger sliding down a wall that the piece leans on, or, by camera, up to
                    # 6 mm into it: that far off can be the camera, and the second look comes before the grip
                    ways = next((r for spare in (0.001, -0.002, -0.006)[:3 if closer else 2] for some in (ways, tight)
                                 if (r := self._room_for_hand(some, name, kind, loose, spare))), [])
            if not ways:
                break
            groups = [ways]
            if knife_or_fork:
                edges = [w for w in ways if w[0].startswith("cutlery_edges")]
                turned = [w for w in ways if w[0].startswith("cutlery_turned")]
                firm = [w for w in turned if int(w[0].split("_")[2]) >= 30]
                turned = [w for w in turned if int(w[0].split("_")[2]) < 30]
                deep = [w for w in edges if int(w[0].split("_")[2]) >= 30]  # held by the very end, it slips when turned
                shallow = [w for w in edges if int(w[0].split("_")[2]) < 30]
                rest = [w for w in ways if not w[0].startswith(("cutlery_edges", "cutlery_turned"))]
                # chef knife: hand leaning toward the blade first; the other way it ends up pointing
                # back at the robot when the knife is laid down with its handle toward the robot
                away = [w for w in rest if w[0].startswith("cutlery_flat_") and w[0].split("_")[3:4] and w[0].split("_")[3].startswith("-")]
                rest = [w for w in rest if not any(w is x for x in away)]
                # and near its balance point rather than by the end, so that it stays level
                rest.sort(key=lambda w: int(w[0].split("_")[2]) if w[0].split("_")[2:3] and w[0].split("_")[2].isdigit() else 0)
                groups = [g for g in (deep, firm, shallow, turned, rest, away) if g]  # squarest and firmest grip first
                if seen:
                    groups = [[w for w in g if w[0].endswith("_wide") == wide] for g in groups for wide in (True, False)]
                    groups = [g for g in groups if g]
            # First without touching any other dish, and with the fingers clear of the basket: a hand
            # resting on a neighbour or on the basket's handle stops short of the item.
            for clean in ((True, False) if knife_or_fork else (False,)):
                for ways in groups:
                    kw = dict(openings=[w[3] for w in ways])
                    kw.update(dict(ignore=[name], tries=max(600, 16 * len(ways))) if clean else dict(ignore=loose))
                    if knife_or_fork and not ways[0][0].startswith("cutlery_flat"):
                        kw["touch_ok"] = ()
                    got = self._plan_any([[(p - Rw[:, 2] * 0.10, Rw), (p, Rw)] for _, p, Rw, _ in ways], **kw)
                    if got:
                        break
                if got:
                    break
            if not got:
                break
            plan, k = got
            gname, tcp, Rt, opening = ways[k]
            G.set_gripper(e.ctrl, s, opening, 0.3)
            self._go(plan)
            # Look again from up close: loosely leaning cutlery slides a few cm while the robot
            # drives. Moved a lot: plan again. A little: same grasp, nearest to the planned hand pose.
            moved = 0.0 if seen else np.linalg.norm(d.xpos[b] - seen_at)
            if moved > 0.008 and replans < 2:
                replans += 1
                continue
            if closer:
                new = closer(tcp - Rt[:, 2] * 0.10, Rt, seen)
                if new is None and failed:
                    break  # it has moved, and can't be made out from here
                if new is not None:
                    c0, c1 = (q[1] + q[2][:, 0] * ((tcp - q[1]) @ q[2][:, 0]) for q in (seen, new))
                    moved, changed = np.linalg.norm(c1 - c0), new[0] != kind
                    seen, kind = new, new[0]
                    self.seen = seen
                    if (moved > 0.015 or changed) and replans < 2:
                        replans += 1
                        continue
                # A few mm further, a finger may land on the basket's wall and never close
                near = sorted((w for w in look() + (look(tight=True) if "tight" in gname else []) if w[0] not in used and w[0] not in blocked),
                              key=lambda w: (w[0] != gname, -np.trace(w[2].T @ Rt)))
                way = self._fits_here(near, name, loose)
                if way is None and kind in CUTLERY and abs(seen[2][2, 0]) > 0.4:
                    more = [w for w in look(tight=True) if w[0] not in used and w[0] not in blocked]
                    more = self._room_for_hand(more, name, kind, loose, 0.0)
                    # near the way the hand points now, which the arm can surely do
                    way = self._fits_here(sorted(more, key=lambda w: -np.trace(w[2].T @ Rt)), name, loose)
                if way is None:
                    blocked.add(gname)
                    if replans < 4:
                        replans += 1
                        continue
                    break
                (gname, tcp, Rt, opening), checked = way
                G.set_gripper(e.ctrl, s, opening, 0.3)
            used.add(gname)
            if moved > 0.003 and not closer:
                same = [w for w in look() if w[0] == gname]
                if same:
                    _, tcp, Rt, opening = max(same, key=lambda w: np.trace(w[2].T @ Rt))
            pre = (tcp - Rt[:, 2] * 0.10, Rt)
            if closer:  # just as it was checked
                for q, t in zip(checked, (1.0, 0.5, 0.4, 0.4)):
                    e.ctrl.move_joints(s, q, t, transit=False)
            else:
                G.move_tcp_pose(e.ctrl, s, *pre, seconds=1.0)
                G.move_tcp_pose(e.ctrl, s, tcp, Rt, seconds=1.0)
            if seen:  # how far its upper end is above the fingertips
                self.upper = ITEM_TYPES[kind].dims[0] / 2 - abs((G.tcp_pose(m, d, s)[0] - seen[1]) @ seen[2][:, 0])
            G.close_gripper(e.ctrl, s)
            if seen and not G.holding(m, d, s, name):  # it may be the piece next to it
                name = next((n for n in loose if G.holding(m, d, s, n)), name)
            if not G.holding(m, d, s, name):
                G.set_gripper(e.ctrl, s, opening, 0.3)
                G.move_tcp_pose(e.ctrl, s, *pre, seconds=0.8)
                failed.append(gname)
                if closer:  # where is it now?
                    new = closer(*pre, seen)
                    if new is None:
                        break
                    seen, kind = new, new[0]
                    self.seen = seen
                continue
            p, Rnow = G.tcp_pose(m, d, s)
            if kind in CUTLERY:
                before = e.frame_pose("cutlery_basket")[0][2]
                G.move_tcp_pose(e.ctrl, s, p + [0, 0, 0.04], Rnow, seconds=0.6)
                if e.frame_pose("cutlery_basket")[0][2] > before + 0.01:  # it hangs on too: put it back
                    G.move_tcp_pose(e.ctrl, s, p, Rnow, seconds=0.8)
                    G.set_gripper(e.ctrl, s, opening, 0.3)
                    G.move_tcp_pose(e.ctrl, s, *pre, seconds=0.8)
                    failed.append(f"{gname} lifted the basket")
                    if closer:
                        break
                    continue
            G.move_tcp_pose(e.ctrl, s, p + [0, 0, 0.25], Rnow, seconds=2.0)
            if not G.holding(m, d, s, name):
                failed.append(f"{gname} dropped it")
                if not knife_or_fork:
                    return Attempt(name, "lift", False, f"{gname}: dropped while lifting")
                G.set_gripper(e.ctrl, s, opening, 0.3)  # it falls back into the basket: try again
                if closer:
                    break  # anywhere in the basket: a full look
                continue
            return Attempt(name, "picked", True, gname)
        if failed:
            return Attempt(name, "grasp", False, f"no grasp held ({', '.join(failed)})")
        return Attempt(name, "plan_pick", False, "no base pose reaches a grasp")

    def _room_for_hand(self, ways, name, kind, loose, spare=0.001):
        """Those of these grasps where the hand, open and while it closes, stays `spare` (m) clear of everything
        but the piece, wherever the arm comes from; if there are none, those that only touch pieces in `loose`."""
        m, d, s = self.env.model, self.env.data, self.side
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        half = ITEM_TYPES[kind].dims[1] / 2
        hand = {m.body(f"link_{s}6").id, *(m.body(f).id for f in G.FINGERS[s])}
        solid = [k for k in range(m.ngeom) if m.geom_contype[k] or m.geom_conaffinity[k]]
        mine = [k for k in solid if m.geom_bodyid[k] in hand]
        robot, own = G.robot_bodies(m), G.subtree(m, name)
        if not ways:
            return []
        near = ways[0][1]
        mujoco.mj_forward(m, d2)
        others = [k for k in solid if m.geom_bodyid[k] not in robot and m.geom_bodyid[k] not in own
                  and (m.geom_rbound[k] == 0 or np.linalg.norm(d2.geom_xpos[k] - near) < m.geom_rbound[k] + 0.25)]
        shapes = {}  # finger opening -> the hand's geoms, seen from the TCP

        def shape(gap):
            if gap not in shapes:
                G.open_fingers(m, d2, s, gap)
                mujoco.mj_kinematics(m, d2)
                p, R = G.tcp_pose(m, d2, s)
                shapes[gap] = [(k, R.T @ (d2.geom_xpos[k] - p), R.T @ d2.geom_xmat[k].reshape(3, 3)) for k in mine]
            return shapes[gap]

        line = np.zeros(6)
        clean, nudge = [], []
        for way in ways:
            _, tcp, Rt, opening = way
            hit = set()
            for gap in (opening, *np.arange(opening - 0.004, half + 0.002, -0.004)):
                for k, p, R in shape(round(float(gap), 4)):
                    d2.geom_xpos[k], d2.geom_xmat[k] = tcp + Rt @ p, (Rt @ R).ravel()
                    for o in others:
                        if m.geom_rbound[o] and np.linalg.norm(d2.geom_xpos[k] - d2.geom_xpos[o]) > m.geom_rbound[k] + m.geom_rbound[o] + spare:
                            continue
                        if mujoco.mj_geomDistance(m, d2, k, o, 0.002, line) < spare:
                            hit.add(m.body(m.geom_bodyid[o]).name)
                if hit - set(loose):
                    break
            if not hit:
                clean.append(way)
            elif hit <= set(loose):
                nudge.append(way)
        return clean or nudge

    def _fits_here(self, ways, name, loose):
        """The first of these grasps that the arm reaches from where the base stands, with the open
        fingers clear of everything on the last 5 cm, or if there is none, only of what can't be nudged.
        Returns (grasp, arm joints on the way in), or None."""
        e, s = self.env, self.side
        m, d = e.model, e.data
        d2 = mujoco.MjData(m)
        ctrl = type(e.ctrl)(m, d2)
        half = ITEM_TYPES[self.seen[0]].dims[1] / 2  # of its handle
        good = []
        for way in ways[:60]:
            _, tcp, Rt, opening = way
            if not self._nothing_between(m.body(name).id, *way[1:]):
                continue
            d2.qpos[:] = d.qpos
            G.open_fingers(m, d2, s, opening)
            hits, qs = [], []
            for back in (0.10, 0.05, 0.02, 0.0):
                p = tcp - Rt[:, 2] * back
                q, _ = ctrl._ik_once(s, p, False, 150, None, Rt)
                d2.qpos[ctrl.qadr[s]] = q
                mujoco.mj_forward(m, d2)
                pq, Rq = G.tcp_pose(m, d2, s)
                if np.linalg.norm(pq - p) > 0.004 or np.trace(Rq.T @ Rt) < 1 + 2 * np.cos(0.1):
                    hits = ["no reach"]
                    break
                hits += [b for _, b in G.robot_collisions(m, d2, [name], tol=0.002) if back < 0.06 or b not in loose]
                qs.append(q)
            if not hits or set(hits) <= set(loose):  # and nothing in the way of the fingers while they close
                for gap in np.arange(opening - 0.004, half + 0.002, -0.004):
                    G.open_fingers(m, d2, s, gap)
                    mujoco.mj_forward(m, d2)
                    hits += [b for _, b in G.robot_collisions(m, d2, [name], tol=0.002)]
            if not hits:
                return way, qs
            if set(hits) <= set(loose):
                good.append((way, qs))
        return good[0] if good else None

    def _nothing_between(self, body, tcp, Rt, opening) -> bool:
        """No wall or other piece between the open fingers and the item: closing, a finger would stop there."""
        m, d = self.env.model, self.env.data
        hit = np.zeros(1, np.int32)
        for up in (0.0, 0.008):  # at the fingertips and a little above
            for along in (-0.006, 0.0, 0.006):  # over the width of the pads
                for side in (1, -1):
                    v = side * Rt[:, 1]
                    p, left = tcp - up * Rt[:, 2] + along * Rt[:, 0], opening
                    while left > 0:
                        x = mujoco.mj_ray(m, d, p, v, None, 1, body, hit)
                        if x < 0 or x > left:
                            break
                        other = m.body(m.geom_bodyid[hit[0]]).name
                        if m.geom_contype[hit[0]] and not other.startswith(("link_", "base")):
                            return False
                        p, left = p + (x + 1e-4) * v, left - x - 1e-4
        return True

    def place_cutlery(self, name: str, tilts=(40.0, 30.0, 50.0), kind=None) -> Attempt:
        """Lay a piece of cutlery flat in its organiser slot, facing the slot's way.

        The piece hangs from the gripper by its upper end. Hold it tilted from
        vertical, leaning along the slot, touch the far end down near the end of
        the slot and let go: it falls back flat with the free end where it
        touched. So the lean direction picks which way the head ends up.
        """
        e, s = self.env, self.side
        m, d = e.model, e.data
        t = kind or e._item_type[name]  # kind: what the robot takes it for
        L = ITEM_TYPES[t].dims[0]
        zone = self.storage.type_to_zone.get(t)
        if zone is None:
            return Attempt(name, "plan_place", False, f"no slot known for a {t}")
        head = self.storage.conventions.get(zone, "+y")
        self._stow(name)
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while raising the arm")
        rel = G.grasp_transform(m, d, s, name)
        # which end is in the fingers? item x axis = handle -> head
        b = m.body(name).id
        tcp = G.tcp_pose(m, d, s)[0]
        held_is_head = (tcp - d.xpos[b]) @ d.xmat[b].reshape(3, 3)[:, 0] > 0
        o, Rd = e.frame_pose("organiser")
        h = Rd @ np.array([0, 1.0 if head == "+y" else -1.0, 0])
        lean = -h if held_is_head else h  # free end falls toward `lean`
        z = e.zones[zone]
        inside = [n for n in e.items_in_zone(zone) if n != name]
        top = max([e.to_frame("organiser", d.xpos[m.body(n).id])[2] - scene.SLOT_FLOOR for n in inside] + [0.0])
        ways = []
        along = abs(G.tcp_pose(m, d, s)[1][:, 2] @ d.xmat[b].reshape(3, 3)[:, 0])  # 1: hangs from the fingers, 0: held flat
        if along < 0.6:  # lay it down flat as it is held, whichever face is up
            for up in (1, -1):
                for dx in (0.0, 0.012, -0.012):
                    iR = np.stack([h, np.cross([0, 0, up], h), [0, 0, up]], axis=1)
                    at = o + Rd @ np.array([(z.lo[0] + z.hi[0]) / 2 + dx, 0.0, scene.SLOT_FLOOR + 0.012 + top])
                    ways.append([G.tcp_for_item(rel, at + [0, 0, 0.12], iR), G.tcp_for_item(rel, at, iR)])
        for tilt in tilts if along > 0.4 else ():
            th = np.deg2rad(tilt)
            free_dir = np.sin(th) * lean + np.cos(th) * np.array([0, 0, -1.0])  # from held to free end
            # item x axis is handle -> head; if the head is held, the free end is the handle
            x_item = free_dir * (-1 if held_is_head else 1)
            for dx in (0.0, 0.012, -0.012):
                # free end touches down 4 cm short of the slot end it leans toward
                end_local = np.array([(z.lo[0] + z.hi[0]) / 2 + dx, 0.0, scene.SLOT_FLOOR + 0.015 + top])
                end_local[1] += (z.hi[1] - 0.04) * np.sign((Rd.T @ lean)[1])
                centre = o + Rd @ end_local - free_dir * L / 2
                for roll in np.deg2rad(np.arange(0, 360, 30)):
                    ref = G.rot_about(x_item, roll) @ np.cross(x_item, lean + [0, 0, 0.01])
                    ref /= np.linalg.norm(ref)
                    iR = np.stack([x_item, ref, np.cross(x_item, ref)], axis=1)
                    ways.append([G.tcp_for_item(rel, centre + [0, 0, 0.12], iR), G.tcp_for_item(rel, centre, iR)])
        got = self._plan_any(ways, [name, *inside], tries=2500, stats=(stats := {}), touch_ok=())
        if not got:
            hits = sorted(stats.pop("hits", {}).items(), key=lambda kv: -kv[1])[:3]
            return Attempt(name, "plan_place", False, f"no base pose lowers it into the slot {stats} {hits}")
        plan = got[0]
        self.log.append(("place_base", name, np.round(plan.base, 2).tolist()))
        G.drive_base(e.ctrl, *plan.base, clear_y=clear_y(), speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while driving")
        q = np.array(plan.qs[0], float)
        q[0] = max(q[0], TRAVEL_LIFT)
        turn = np.abs(q[1:] - d.qpos[e.ctrl.qadr[s]][1:]).max()
        e.ctrl.move_joints(s, q, max(2.0, turn / 0.5))  # above the drawer first, then straight down
        e.ctrl.move_joints(s, plan.qs[0], 1.2)
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while turning it above the drawer")
        e.ctrl.move_joints(s, plan.qs[1], 1.0)
        G.set_gripper(e.ctrl, s, 0.03, 0.6)
        e.ctrl.move_joints(s, plan.qs[0], 1.0)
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
        # that spot, or others near it, with the item turned any way about the vertical
        ways = []
        shifts = ((0, 0), (0, -0.10), (0.15, 0), (0.15, -0.10), (-0.10, 0))
        plate = ITEM_TYPES[e._item_type[name]].kind == "plate" if name in e._item_type else False
        if flat and plate:  # rim hanging 8 cm over the counter's front edge, so the lower finger has room
            shifts = [(dx, ITEM_TYPES[e._item_type[name]].dims[0] - 0.08 - xy[1]) for dx in (0, 0.12, 0.2, -0.08)]
        for dx, dy in shifts:
            ipos = np.array([xy[0] + dx, xy[1] + dy, scene.COUNTER_Z - low + drop])
            for spin in np.arange(8) * np.pi / 4:
                Rs = G.rot_about(np.array([0, 0, 1.0]), spin) @ iR
                ways.append([G.tcp_for_item(rel, ipos + [0, 0, 0.10], Rs), G.tcp_for_item(rel, ipos, Rs)])
        got = self._plan_any(ways, [name])
        plan = got and got[0]
        if got:
            above, place = ways[got[1]]
        if plan is None:
            return Attempt(name, "plan_place", False, "no base pose sets it on the counter")
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while stowing")
        G.drive_base(e.ctrl, *plan.base, clear_y=clear_y(), speed=DRIVE_SPEED,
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
        if plate:  # not left standing on its edge
            on = on and abs(d.xmat[b][8]) > 0.9
        return Attempt(name, "on_counter", bool(on), f"z={d.xipos[b][2]:.3f}")

    # ------------------------------------------------- cutlery via the basket
    def dump_basket(self, tip_spots=((-0.55, 0.18), (-0.55, 0.25), (-0.60, 0.30)),
                    tip_angles=(0, 20, 40, 60, 80, 100, 120, 140, 160), method: str = "tip") -> Attempt:
        """Lift the cutlery basket out by its handle tab and empty it onto the bare
        counter, then leave it there upright.

        method "tip": set it on the counter and tip it over its far bottom edge.
        method "pour": turn the wrist with the basket held over the counter. With the
        stock curved fingers the basket swings in the grip; it needs flat pads
        (gripper="flat_pads", a hypothetical change)."""
        e, s = self.env, self.side
        m, d = e.model, e.data
        name = "cutlery_basket"
        g = m.geom("basket_handle").id
        top = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ [0, 0, m.geom_size[g][2]]
        Rb = d.xmat[m.body(name).id].reshape(3, 3)
        Rt = G.tcp_frame([0, 0, -1.0], Rb[:, 0])
        tcp = top - [0, 0, 0.04]
        pre = (tcp + [0, 0, 0.12], Rt)
        loose = [name] + [i.name for i in e.layout.to_unload]
        plan = self._plan([pre, (tcp, Rt)], near=tcp[:2], ignore=loose)
        if plan is None:
            return Attempt(name, "plan_pick", False, "no base pose reaches the basket handle")
        G.set_gripper(e.ctrl, s, 0.025, 0.3)
        self._go(plan)
        G.move_tcp_pose(e.ctrl, s, *pre, seconds=1.0)
        G.move_tcp_pose(e.ctrl, s, tcp, Rt, seconds=1.0)
        G.close_gripper(e.ctrl, s)
        if not G.holding(m, d, s, name):
            return Attempt(name, "grasp", False, "fingers not both on the basket handle")
        p, Rn = G.tcp_pose(m, d, s)
        G.move_tcp_pose(e.ctrl, s, p + [0, 0, 0.30], Rn, seconds=2.5)  # slowly: cutlery sticks up
        if not G.holding(m, d, s, name):
            return Attempt(name, "lift", False, "basket slipped while lifting")
        self._travel_lift()
        rel = G.grasp_transform(m, d, s, name)
        bR = d.xmat[m.body(name).id].reshape(3, 3).copy()
        if method == "pour":
            return self._pour_in_air(name, loose)
        # The fingers touch the flat tab along a line, so the basket swings freely
        # about it and turning the wrist cannot pour it (tried: it stays level).
        # Instead set it on the counter and tip it over its far bottom edge, the
        # pinch riding on a circle about that edge, like lifting a crate by one side.
        yaw_x = bR[:, 0] - np.array([0, 0, 1.0]) * bR[2, 0]
        yaw_x /= np.linalg.norm(yaw_x)
        iR = np.stack([yaw_x, np.cross([0, 0, 1.0], yaw_x), [0, 0, 1.0]], axis=1)
        ptcp, Rdown = G.tcp_pose(m, d, s)
        pinch = bR.T @ (ptcp - d.xpos[m.body(name).id])  # in the basket frame
        bx, by = scene.BASKET_X, scene.BASKET_Y
        plan = None
        for cx, cy in tip_spots:
            ipos = np.array([cx, cy, scene.COUNTER_Z + 0.001]) - iR @ [(bx[0] + bx[-1]) / 2, (by[0] + by[-1]) / 2, 0.0]
            edge = ipos + iR @ [bx[0], 0.0, 0.004]
            axis = iR[:, 1]
            for top, k, nx in [(t, k, nx) for t in range(len(tip_angles), 4, -1)
                               for k, nx in ((0.5, -0.25), (0.75, -0.25), (1.0, -0.25), (0.5, -0.35), (0.25, -0.25))]:
                way = []
                for phi in tip_angles[:top]:
                    # the pinch point is what stays fixed on the basket (it swings
                    # about it), so move that on a circle about the far edge, and
                    # choose how far the wrist turns with it
                    rot = G.rot_about(axis, -np.deg2rad(phi))
                    p_ = edge + rot @ (ipos + iR @ pinch - edge)
                    way.append((p_, G.rot_about(axis, -k * np.deg2rad(phi)) @ Rdown))
                above = (way[0][0] + [0, 0, 0.08], way[0][1])
                # the base has to stay clear of the open dishwasher, so aim it left of the basket
                plan = self._plan([above] + way, near=(cx + nx, cy), ignore=loose)
                if plan is not None:
                    break
            if plan is not None:
                break
        if plan is None:
            return Attempt(name, "plan_place", False, "no base pose tips the basket over on the counter")
        self.log.append(("tip", (cx, cy), k, tip_angles[top - 1]))
        G.drive_base(e.ctrl, *plan.base, clear_y=clear_y(), speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "basket dropped while driving")
        G.move_tcp_pose(e.ctrl, s, *above, seconds=1.5)
        G.move_tcp_pose(e.ctrl, s, *way[0], seconds=1.5)
        for pose in way[1:]:
            G.move_tcp_pose(e.ctrl, s, *pose, seconds=2.0)
        e.ctrl.run(1.5)
        for pose in way[-2::-1]:
            G.move_tcp_pose(e.ctrl, s, *pose, seconds=1.0)
        G.set_gripper(e.ctrl, s, 0.04, 0.6)
        p, Rn = G.tcp_pose(m, d, s)
        G.move_tcp_pose(e.ctrl, s, p + [0, 0, 0.10], Rn, seconds=1.0)
        e.ctrl.run(1.0)
        still_in = [n for n in self._cutlery() if self._in_basket(n)]
        on_counter = [n for n in self._cutlery() if not self._in_basket(n)
                      and abs(e.item_center(n)[2] - scene.COUNTER_Z) < 0.05]
        return Attempt(name, "tipped", not still_in,
                       f"{len(on_counter)} pieces on the counter, {len(still_in)} left in the basket")

    def _pour_in_air(self, name, loose, spots=((-0.55, 0.30), (-0.55, 0.20), (-0.65, 0.30)),
                     angles=(30.0, 60.0, 90.0, 120.0, 150.0)) -> Attempt:
        e, s = self.env, self.side
        m, d = e.model, e.data
        _, Rh = G.tcp_pose(m, d, s)
        plan = None
        for z in (0.30, 0.25, 0.35):
            for pxy in spots:
                for ax in (0, 1):
                    for sgn in (-1, 1):
                        for n in range(len(angles), 2, -1):
                            p0 = np.array([pxy[0], pxy[1], scene.COUNTER_Z + z])
                            way = [(p0, G.rot_about(Rh[:, ax], sgn * np.deg2rad(a)) @ Rh) for a in angles[:n]]
                            plan = self._plan(way, near=(pxy[0] - 0.2, pxy[1]), ignore=loose)
                            if plan is not None:
                                break
                        if plan is not None:
                            break
                    if plan is not None:
                        break
                if plan is not None:
                    break
            if plan is not None:
                break
        if plan is None:
            return Attempt(name, "plan_place", False, "no base pose pours over the counter")
        self.log.append(("pour", pxy, z, ax, sgn, angles[n - 1]))
        G.drive_base(e.ctrl, *plan.base, clear_y=clear_y(), speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "basket dropped while driving")
        for pose in way:
            G.move_tcp_pose(e.ctrl, s, *pose, seconds=1.5)
        e.ctrl.run(1.5)
        for pose in way[-2::-1]:
            G.move_tcp_pose(e.ctrl, s, *pose, seconds=1.0)
        still_in = [n_ for n_ in self._cutlery() if self._in_basket(n_)]
        on_counter = [n_ for n_ in self._cutlery() if not self._in_basket(n_)
                      and abs(e.item_center(n_)[2] - scene.COUNTER_Z) < 0.05]
        b = self.place_on_counter(name, xy=(-0.85, 0.45))
        return Attempt(name, "poured", not still_in,
                       f"{len(on_counter)} pieces on the counter, {len(still_in)} left in the basket; "
                       f"basket set down: {b.ok}")

    def _cutlery(self):
        return [i.name for i in self.env.layout.to_unload if i.type in CUTLERY and i.where == "dishwasher_lower"]

    def _in_basket(self, n):
        e = self.env
        p = e.to_frame("cutlery_basket", e.item_center(n))
        bx, by = scene.BASKET_X, scene.BASKET_Y
        return bool(bx[0] - 0.01 < p[0] < bx[-1] + 0.01 and by[0] - 0.01 < p[1] < by[-1] + 0.01 and 0.0 < p[2] < 0.25)

    def place_flat_in_drawer(self, name: str) -> Attempt:
        """Lay a piece held flat (picked off the counter) in its slot, head the slot's way."""
        e, s = self.env, self.side
        m, d = e.model, e.data
        t = e._item_type[name]
        zone = self.storage.type_to_zone[t]
        conv = self.storage.conventions.get(zone, "+y")
        self._travel_lift()
        rel = G.grasp_transform(m, d, s, name)
        o, Rd = e.frame_pose("organiser")
        head = Rd @ np.array([0, 1.0 if conv == "+y" else -1.0, 0])
        b = m.body(name).id
        up = np.array([0, 0, 1.0]) * (1 if d.xmat[b].reshape(3, 3)[2, 2] >= 0 else -1)
        iR = np.stack([head, np.cross(up, head), up], axis=1)
        z = e.zones[zone]
        others = [n for n in e.items_in_zone(zone) if n != name]
        tops = [e.to_frame("organiser", d.xpos[m.body(n).id])[2] for n in others]
        cx = (z.lo[0] + z.hi[0]) / 2 + 0.012 * (-1) ** len(others)
        ipos = o + Rd @ np.array([cx, 0.0, max(tops + [scene.SLOT_FLOOR]) + 0.014])
        place = G.tcp_for_item(rel, ipos, iR)
        above = G.tcp_for_item(rel, ipos + [0, 0, 0.10], iR)
        plan = self._plan([above, place], near=ipos[:2], ignore=[name] + others)
        if plan is None:
            return Attempt(name, "plan_place", False, "no base pose lays it in its slot")
        G.drive_base(e.ctrl, *plan.base, clear_y=clear_y(), speed=DRIVE_SPEED,
                     keep_out=lambda x, y, yaw: self._footprint_blocked(x, y, yaw, margin=0.02))
        if not G.holding(m, d, s, name):
            return Attempt(name, "carry", False, "dropped while driving")
        G.move_tcp_pose(e.ctrl, s, *above, seconds=1.5)
        G.move_tcp_pose(e.ctrl, s, *place, seconds=1.0)
        G.set_gripper(e.ctrl, s, 0.03, 0.5)
        pr, Rr = G.tcp_pose(m, d, s)
        G.move_tcp_pose(e.ctrl, s, pr + [0, 0, 0.10], Rr, seconds=0.8)
        e.ctrl.run(0.8)
        r = {x.name: x for x in e.evaluate()}[name]
        return Attempt(name, "placed", r.correct_zone, f"zone={r.zone} aligned={r.oriented}")

    def run_cutlery(self, tries: int = 2) -> UnloadReport:
        """Basket out, pour onto the counter, then each piece flat into its slot."""
        rep = UnloadReport()
        rep.attempts.append(self.dump_basket())
        for name in self._cutlery():
            for _ in range(tries):
                if self.env.zone_of_point(self.env.item_center(name)) is not None:
                    break
                c = self.env.item_center(name)
                if not (c[1] > 0 and abs(c[2] - scene.COUNTER_Z) < 0.1):
                    rep.attempts.append(Attempt(name, "find", False, f"not on the counter: {np.round(c, 2)}"))
                    break
                a = self.pick(name)
                rep.attempts.append(a)
                if not a.ok:
                    continue
                rep.attempts.append(self.place_flat_in_drawer(name))
        res = [r for r in self.env.evaluate() if r.type in CUTLERY]
        rep.summary = {"items": len(res), "put_away": sum(r.success for r in res),
                       "aligned": sum(r.success and r.oriented for r in res)}
        return rep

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
