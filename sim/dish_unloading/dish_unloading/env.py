"""Dishwasher unloading environment (MuJoCo).

The robot starts in front of an open dishwasher with the lower rack pulled out.
It has to put every clean item where items of that kind are already kept: dishes
on the right cupboard shelf, cutlery in the right organiser slot, chef knives in
the knife block. Where things live changes every episode, so it has to be
worked out by looking at the cupboard, drawer and block (see perception.py).

Embodiment: for now a floating gripper on a mocap body with an "assisted grasp"
(a weld turned on when the gripper closes near an item). That keeps the task,
the scene and the success checks testable before the AhaRobot model exists.
Swap it out with `robot_xml` once robot/aharobot/ is ready.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from . import scene
from .items import CUTLERY, ITEM_TYPES

CAMERAS = ("overview", "dishwasher_cam", "cupboard_cam", "drawer_cam", "block_cam")


def body_pose(m, d, name):
    b = m.body(name).id
    return d.xpos[b].copy(), d.xquat[b].copy()


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


@dataclass
class ItemResult:
    name: str
    type: str
    zone: str | None  # zone the item ended up in (None = nowhere / still in dishwasher)
    target_zone: str
    correct_zone: bool
    settled: bool
    oriented: bool  # orientation rule for that kind of item (see evaluate())
    success: bool


class DishUnloadingEnv(gym.Env):
    """Gymnasium env. Actions move the floating gripper.

    action = [dx, dy, dz, drx, dry, drz, grip]  (metres / radians per step, grip > 0 closes)
    Each env step runs `substeps` physics steps (default 25 -> 20 Hz control).
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, seed: int = 0, fill: float = 1.0, image_obs: bool = False,
                 image_size=(240, 320), substeps: int = 25, robot_xml: str = ""):
        self.fill = fill
        self.image_obs = image_obs
        self.image_size = image_size
        self.substeps = substeps
        self.robot_xml = robot_xml
        self._seed = seed
        self.zones = scene.make_zones()
        self.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        self.max_delta = np.array([0.02] * 3 + [0.08] * 3)
        self.model = None
        self._renderer = None
        self.observation_space = gym.spaces.Dict({
            "gripper_pos": gym.spaces.Box(-np.inf, np.inf, (3,)),
            "gripper_quat": gym.spaces.Box(-1, 1, (4,)),
            "grasping": gym.spaces.Box(0, 1, (1,)),
        })

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None, options=None):
        if seed is not None:
            self._seed = seed
        self.layout = scene.sample_layout(self._seed, self.fill)
        self._seed += 1
        xml = scene.build_mjcf(self.layout, self.robot_xml)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        d.qpos[m.jnt_qposadr[m.joint("lower_rack_slide").id]] = scene.RACK_OUT_Q
        d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]] = scene.DRAWER_OPEN_Q
        mujoco.mj_forward(m, d)
        self.grasped: str | None = None
        self._item_names = [i.name for i in self.layout.items]
        self._item_type = {i.name: i.type for i in self.layout.items}
        self._grasp_bodies = self._item_names + ["lower_rack", "upper_rack", "drawer"]
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.settle(800)
        return self._obs(), {}

    def settle(self, n: int = 200):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    # -------------------------------------------------------------- gripper
    @property
    def gripper_pose(self):
        return self.data.mocap_pos[0].copy(), self.data.mocap_quat[0].copy()

    def set_gripper(self, pos, quat):
        self.data.mocap_pos[0] = pos
        self.data.mocap_quat[0] = quat

    def grasp(self, body: str | None = None, max_dist: float = 0.05) -> str | None:
        """Assisted grasp: weld `body` (or the nearest graspable body) to the gripper."""
        m, d = self.model, self.data
        if self.grasped is not None:
            return self.grasped
        gpos, gquat = self.gripper_pose
        if body is None:
            best, bd = None, max_dist
            for name in self._item_names:
                p = d.xipos[m.body(name).id]
                dist = np.linalg.norm(p - gpos)
                if dist < bd:
                    best, bd = name, dist
            for name, site in (("lower_rack", "lower_rack_handle"), ("upper_rack", "upper_rack_handle"),
                               ("drawer", "drawer_handle")):
                p = d.geom_xpos[m.geom(site).id]
                dist = np.linalg.norm(p - gpos)
                if dist < bd:
                    best, bd = name, dist
            body = best
        if body is None:
            return None
        bpos, bquat = body_pose(m, d, body)
        R1 = quat_to_mat(gquat)
        eq = m.equality(f"grasp_{body}").id
        m.eq_data[eq, 0:3] = 0
        m.eq_data[eq, 3:6] = R1.T @ (bpos - gpos)
        m.eq_data[eq, 6:10] = quat_mul(quat_conj(gquat), bquat)
        d.eq_active[eq] = 1
        self.grasped = body
        return body

    def release(self):
        if self.grasped is None:
            return
        eq = self.model.equality(f"grasp_{self.grasped}").id
        self.data.eq_active[eq] = 0
        self.grasped = None

    # ------------------------------------------------------------- gym API
    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        delta = action[:6] * self.max_delta
        pos, quat = self.gripper_pose
        dq = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, delta[3:] / (np.linalg.norm(delta[3:]) + 1e-12),
                                  np.linalg.norm(delta[3:]))
        self.set_gripper(pos + delta[:3], quat_mul(dq, quat))
        if action[6] > 0 and self.grasped is None:
            self.grasp()
        elif action[6] <= 0 and self.grasped is not None:
            self.release()
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        res = self.evaluate()
        reward = float(np.mean([r.success for r in res]))
        terminated = all(r.success for r in res)
        return self._obs(), reward, terminated, False, {"items": res}

    def _obs(self):
        pos, quat = self.gripper_pose
        obs = {"gripper_pos": pos, "gripper_quat": quat,
               "grasping": np.array([float(self.grasped is not None)])}
        if self.image_obs:
            for c in CAMERAS:
                obs[c] = self.render(c, *self.image_size)
        return obs

    def render(self, camera: str = "overview", height: int = 480, width: int = 640):
        if self._renderer is None or (self._renderer.height, self._renderer.width) != (height, width):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    # ---------------------------------------------------------- zones/eval
    def frame_pose(self, frame: str):
        if frame == "world":
            return np.zeros(3), np.eye(3)
        b = self.model.body(frame).id
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def to_frame(self, frame: str, p_world):
        o, R = self.frame_pose(frame)
        return R.T @ (np.asarray(p_world) - o)

    def zone_of_point(self, p_world) -> str | None:
        for z in self.zones.values():
            p = self.to_frame(z.frame, p_world)
            if np.all(p >= z.lo) and np.all(p <= z.hi):
                return z.name
        return None

    def item_center(self, name: str) -> np.ndarray:
        return self.data.xipos[self.model.body(name).id].copy()

    def items_in_zone(self, zone: str) -> list[str]:
        return [n for n in self._item_names if self.zone_of_point(self.item_center(n)) == zone]

    def target_zone(self, item_type: str) -> str:
        return self.layout.type_to_zone[item_type]

    def evaluate(self) -> list[ItemResult]:
        """Score every item that started in the dishwasher.

        An item counts as put away when its centre of mass is inside the right
        zone, it has stopped moving, it is not held, and:
          * plates lie flat,
          * bowls, mugs and glasses face the same way (up or down) as the ones
            already on that shelf,
          * chef knives are in a block slot, blade down.
        Cutlery facing the same way as the rest of its slot is scored separately
        (`cutlery_aligned` in summary()), since it matters less.
        """
        m, d = self.model, self.data
        out = []
        for it in self.layout.to_unload:
            b = m.body(it.name).id
            c = d.xipos[b]
            zone = self.zone_of_point(c)
            tz = self.target_zone(it.type)
            correct = zone is not None and (zone == tz or (tz == "block" and zone.startswith("block_")))
            settled = self.is_settled(it.name) and self.grasped != it.name
            R = d.xmat[b].reshape(3, 3)
            kind = ITEM_TYPES[it.type].kind
            if kind == "plate":
                oriented = abs(R[2, 2]) > 0.9
            elif kind == "hollow":
                want = self.layout.conventions[tz]
                oriented = R[2, 2] > 0.8 if want == "up" else R[2, 2] < -0.8
            elif it.type == "chef_knife":
                oriented = R[2, 0] < -0.8
            else:
                oriented = self.cutlery_aligned(it.name, tz)
            must_orient = it.type not in CUTLERY
            out.append(ItemResult(it.name, it.type, zone, tz, bool(correct), bool(settled),
                                  bool(oriented), bool(correct and settled and (oriented or not must_orient))))
        return out

    def is_settled(self, name: str, lin_tol: float = 0.01, ang_tol: float = 0.5) -> bool:
        """Centre of mass still (cm/s level). Thin stacked cutlery can keep a tiny
        rocking jitter in MuJoCo, so angular speed gets a looser bound."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self.model.body(name).id, v, 0)
        return bool(np.linalg.norm(v[3:]) < lin_tol and np.linalg.norm(v[:3]) < ang_tol)

    def cutlery_aligned(self, name: str, zone: str) -> bool:
        b = self.model.body(name).id
        head = self.data.xmat[b].reshape(3, 3)[:, 0]
        head_drawer = self.frame_pose("organiser")[1].T @ head
        want = 1.0 if self.layout.conventions.get(zone) == "+y" else -1.0
        return bool(head_drawer[1] * want > 0.8 and abs(head_drawer[2]) < 0.4)

    def summary(self) -> dict:
        res = self.evaluate()
        cut = [r for r in res if r.type in CUTLERY]
        return {
            "n_items": len(res),
            "put_away": sum(r.success for r in res),
            "success_rate": float(np.mean([r.success for r in res])) if res else 1.0,
            "all_put_away": all(r.success for r in res),
            "cutlery_aligned": (sum(r.oriented and r.correct_zone for r in cut), len(cut)),
            "failures": [(r.name, r.zone, r.target_zone, r.settled, r.oriented) for r in res if not r.success],
        }
