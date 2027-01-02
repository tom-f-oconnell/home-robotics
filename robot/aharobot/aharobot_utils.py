"""Helpers for the simulated AhaRobot in MuJoCo: names, base driving, and a simple
scripted controller (damped least-squares IK on the TCP sites) for demos and tests.

This is not a policy. It is enough to script pick-and-place for checking scenes and to
generate rough demonstrations.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from belief import of as belief_of
from self_check import SelfCheck
import failures

MODEL_DIR = Path(__file__).resolve().parent
ROBOT_XML = MODEL_DIR / "aharobot.xml"
SCENE_XML = MODEL_DIR / "scene.xml"
ROBOT_URDF = MODEL_DIR / "aharobot.urdf"

ARM_JOINTS = {s: [f"joint_{s}{k}" for k in "123456"] for s in "rl"}  # lift + 5 arm joints
ARM_ACTUATORS = {s: [f"{s}{k}" for k in "123456"] for s in "rl"}
GRIPPER = {s: f"{s}_gripper" for s in "rl"}
GRIPPER_OPEN = 0.06  # metres per finger; 120 mm max opening (paper, Table II)
CAMERAS = ("head_cam", "r_wrist_cam", "l_wrist_cam")  # the model also has base_cam (assumed); real robot: 640x360 @ 30 Hz


def use_robot(name: str, gripper: str | None = None):
    """Point SCENE_XML and ROBOT_URDF at one of the robots in variants.py, for the scripts
    that load files (sim/laundry_folding). Call it before anything reads them.
    gripper: other hands than the robot's own, such as "wide_low" (variants.GRIPPERS)."""
    global SCENE_XML, ROBOT_URDF
    import variants

    if gripper:
        SCENE_XML = variants.write_scene(name, gripper=gripper)
        ROBOT_URDF = variants.write_urdf(name, spec=variants.make_spec(name, gripper=gripper))
    elif name != "stock":
        SCENE_XML, ROBOT_URDF = variants.write_scene(name), variants.write_urdf(name)


def base_velocity_ctrl(d: mujoco.MjData, m: mujoco.MjModel, forward: float, yaw_rate: float) -> np.ndarray:
    """Differential-drive command -> the planar base's world-frame velocity actuators.

    The sim base can slide sideways but the real one cannot, so policies should only use
    this (forward speed in m/s, yaw rate in rad/s).
    """
    yaw = d.qpos[m.joint("base_yaw").qposadr[0]]
    return np.array([forward * np.cos(yaw), forward * np.sin(yaw), yaw_rate])


def cross(a, b):
    """np.cross for two 3-vectors, about 20 times faster (IK spends most of its time here)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _turn(Rc, R):
    """0.5 * the sum of Rc[:, i] x R[:, i]: the rotation error from Rc to R (rad for small angles)."""
    (a, b, c), (d, e, f), (g, h, i) = Rc.tolist()
    (p, q, r), (s, t, u), (v, w, x) = R.tolist()
    return 0.5 * np.array([(0 + (d * v - g * s)) + (e * w - h * t) + (f * x - i * u),
                           (0 + (g * p - a * v)) + (h * q - b * w) + (i * r - c * x),
                           (0 + (a * s - d * p)) + (b * t - e * q) + (c * u - f * r)])


HOLD_N = 150.0  # N a parked base holds against; homebot/limits.py has the same


class Controller:
    """Scripted joint-space interpolation with IK targets for the TCP sites."""

    link = None  # homebot.control.Link while the phone app's hub is listening: it can pause the script

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, on_step=None):
        self.m, self.d = m, d
        self.on_step = on_step
        self.belief = belief_of(d)
        self.safety = None  # set to a safe_stop.SafeStop to slow down near people and stop chores safely
        self.planner = None  # set to a planning.ArmPlanner to plan big moves around obstacles
        self.jids = {s: [m.joint(j).id for j in ARM_JOINTS[s]] for s in "rl"}
        self.qadr = {s: [m.jnt_qposadr[j] for j in self.jids[s]] for s in "rl"}
        self.dadr = {s: [m.jnt_dofadr[j] for j in self.jids[s]] for s in "rl"}
        self.aids = {s: [m.actuator(a).id for a in ARM_ACTUATORS[s]] for s in "rl"}
        # The pitch-arm variant (build_pitch_arm.py) has more elbow-up/down local minima, so
        # IK also tries a few whole-arm starting poses (joints 2-6, absolute; yaw mirrored).
        self.pitch_arm = bool(np.allclose(m.jnt_axis[m.joint("joint_r3").id], [0, 1, 0]))
        self.seed_poses = [] if not self.pitch_arm else [
            (0.0, 0.3, 0.9, 0.4, 0.0), (0.0, -0.4, 1.4, 0.6, 0.0), (0.0, 0.0, 0.4, 1.2, 0.0),
            (0.0, -0.8, 1.6, -0.8, 0.0), (0.0, -0.2, 0.3, -0.1, 0.0), (0.0, 0.6, 1.4, -0.4, 0.0),
            (0.5, -0.3, 1.2, 0.6, 0.0), (-0.5, -0.3, 1.2, 0.6, 0.0), (0.0, -1.2, 2.2, 0.6, 0.0),
        ]
        # hold whatever pose we start in
        for s in "rl":
            for a, q in zip(self.aids[s], self.qadr[s]):
                d.ctrl[a] = d.qpos[q]
        bases = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in ("base_x", "base_y", "base_yaw")]
        self._wheels = None if min(bases) < 0 else (bases, [m.joint(j).dofadr[0] for j in ("base_x", "base_y", "base_yaw")])
        self._told, self._held = float(d.time), None
        self.plan = None  # the whole of docs/safety.md, with HOMEBOT_PLAN=1 (plan.py)
        self.guard = None  # a CatGuard, which the plan asks where the cat is
        self._planned = os.environ.get("HOMEBOT_PLAN", "0") not in ("", "0")
        self._self_check = None

    def set(self, actuator: str, value: float):
        self.d.ctrl[self.m.actuator(actuator).id] = value

    def run(self, seconds: float):
        n = int(seconds / self.m.opt.timestep)
        for k in range(n):
            self.step(k == n - 1)

    def step(self, last=True):
        """One step of the simulation. If m and d are a robot's belief (belief.py), the real one behind it
        is stepped; last=False then skips bringing everything but positions up to date."""
        if self.link is not None:
            self.link.step(self, last)
        else:
            self._step(last)

    def _step(self, last=True):
        if self.safety is not None:
            self.safety.step(last)
        else:
            self._move(last)

    def _move(self, last=True):
        if self._planned:
            if self.plan is None:  # only now: many a Controller just works out joint angles and never moves
                from plan import Plan
                self.plan = Plan(self)
            self.plan.guard = self.guard
            self.plan.step(last)
        else:
            self._advance(last)

    def _park(self):
        """A parked base holds its position, as motors do that are told to hold an angle: after 0.3 s of being told to stand still it gives
        way to nothing under HOLD_N, like dry friction. With a commanded speed of zero alone it crept away from any steady push,
        10 cm while a fold was laid in a drawer."""
        d, a = self.d, self._wheels[0]
        if abs(d.ctrl[a[0]]) > 0.002 or abs(d.ctrl[a[1]]) > 0.002 or abs(d.ctrl[a[2]]) > 0.002 or d.time < self._told:
            self._told = d.time
        hold = d.time - self._told > 0.3
        if hold != self._held:
            self._held = hold
            m = self.m if self.belief is None else self.belief.m
            m.dof_solimp[self._wheels[1], :2] = 0.9999  # stiff: with the usual 0.9 it gives way by 4 mm/s under 100 N
            m.dof_frictionloss[self._wheels[1]] = (HOLD_N, HOLD_N, HOLD_N * 0.24) if hold else 0.0

    @property
    def self_check(self) -> SelfCheck:
        """What touched or came too close to what on the robot itself. Made at the first step: many a Controller never moves."""
        if self._self_check is None:
            self._self_check = SelfCheck(self)
        return self._self_check

    def _advance(self, last=True):
        self.self_check.before()
        if self._wheels and self.plan is None:  # the plan does this itself
            self._park()
        if self.belief is None:
            mujoco.mj_step(self.m, self.d)
        else:
            self.belief.step(last)
        real = (self.m, self.d) if self.belief is None else (self.belief.m, self.belief.d)
        failures.track(*real)  # does nothing unless a batch asks for it
        self.self_check.after(*real)
        if self.on_step:
            self.on_step(*real)

    def ik(self, side: str, pos, down: bool = False, iters: int = 200, tol: float = 2e-3) -> np.ndarray:
        """Joint targets putting `{side}_tcp` at `pos` (and pointing down if `down`).

        Starts from the current pose; if that lands in a local minimum (more than `tol`
        metres off), retries from a few elbow-up/down seeds and keeps the best.
        """
        return self._ik_search(side, pos, None, iters, tol, down=down)[0]

    # The two fingers are interchangeable, so by default a hand turned half round counts as
    # the pose asked for. True: it doesn't, for when what the hand holds has to turn over.
    EXACT_ROLL = False

    def ik_pose(self, side: str, pos, R, iters: int = 300, tol: float = 2e-3):
        """Joint targets putting `{side}_tcp` at `pos` with orientation `R` (3x3, columns
        are the TCP x/y/z axes in world: z = approach, y = finger opening direction).

        Returns (q, err) where err = position error (m) + 0.05 * orientation error (rad-ish).
        """
        return self._ik_search(side, pos, np.asarray(R, float), iters, tol)

    def _pitch_seeds(self, side, pos, R, down):
        """Closed-form starting poses for the pitch-arm variant: lift + yaw + planar
        2-link arm + wrist pitch + roll, shoulder kept near the target height. DLS then
        polishes them (the arm has 5 joints after the lift, so not every 6D pose is
        exactly reachable from a given base pose)."""
        m = self.m
        d2 = mujoco.MjData(m)
        d2.qpos[:] = self.d.qpos
        adr = self.qadr[side]
        lo = m.jnt_range[self.jids[side], 0]
        hi = m.jnt_range[self.jids[side], 1]
        d2.qpos[adr] = 0.0
        mujoco.mj_kinematics(m, d2)
        S0 = d2.xpos[m.body(f"link_{side}2").id].copy()  # shoulder at lift 0
        Rb = d2.xmat[m.body(f"link_{side}2").id].reshape(3, 3).copy()  # base heading frame
        pos = np.asarray(pos, float)
        L1 = m.body_pos[m.body(f"link_{side}4").id][0]
        L2 = m.body_pos[m.body(f"link_{side}5").id][0]
        Lg = m.body_pos[m.body(f"link_{side}5r").id][0] + 0.19
        if R is not None:
            approaches = [R[:, 2]]
        elif down:
            approaches = [np.array([0, 0, -1.0])]
        else:
            approaches = None
        seeds = []
        h_pref = pos[2] + 0.10 - S0[2]
        hs = sorted(np.linspace(lo[0], hi[0], 13), key=lambda h: abs(h - h_pref))
        for h in hs:
            S = S0 + np.array([0, 0, h])
            for a in (approaches if approaches is not None else
                      [np.array([*(pos - S)[:2] / max(np.linalg.norm((pos - S)[:2]), 1e-6), 0.0]) * np.cos(t)
                       + np.array([0, 0, -np.sin(t)]) for t in (0.0, 0.6, 1.2, 1.57)]):
                W = pos - Lg * a
                v = Rb.T @ (W - S)  # in the base heading frame
                ab = Rb.T @ a
                yaw_opts = [np.arctan2(v[1], v[0])]
                if np.hypot(ab[0], ab[1]) > 0.2:
                    yaw_opts.append(np.arctan2(ab[1], ab[0]))
                for yaw in yaw_opts:
                    c, s_ = np.cos(yaw), np.sin(yaw)
                    rr = c * v[0] + s_ * v[1]
                    zz = v[2]
                    dist = np.hypot(rr, zz)
                    if dist > L1 + L2 - 1e-4 or dist < abs(L1 - L2) + 1e-4:
                        continue
                    ar = c * ab[0] + s_ * ab[1]
                    pitch_a = np.arctan2(ab[2], ar)  # approach elevation in the arm plane
                    base_ang = np.arctan2(zz, rr)
                    k = np.arccos(np.clip((L1 ** 2 + dist ** 2 - L2 ** 2) / (2 * L1 * dist), -1, 1))
                    for sgn in (1, -1):  # elbow up / down
                        e1 = base_ang + sgn * k  # upper arm elevation
                        e2 = np.arctan2(zz - L1 * np.sin(e1), rr - L1 * np.cos(e1))  # forearm elevation
                        q3, q4, q5 = -e1, -(e2 - e1), -(pitch_a - e2)
                        q5 = (q5 + np.pi) % (2 * np.pi) - np.pi
                        q = np.array([h, yaw, q3, q4, q5, 0.0])
                        if np.any(q[:5] < lo[:5]) or np.any(q[:5] > hi[:5]):
                            continue
                        seeds.append(q)
                if len(seeds) >= 6:
                    return seeds
        return seeds

    def _ik_search(self, side, pos, R, iters, tol, down=False):
        best = None
        if self.pitch_arm:
            sols = []
            for q0 in self._pitch_seeds(side, pos, R, down):
                q, err = self._ik_once(side, pos, down, iters, ("full", q0), R)
                sols.append((q, err))
                if best is None or err < best[1]:
                    best = (q, err)
            # Prefer the elbow bent the same way as STOW (elbow joint > 0): a pose on the
            # other branch makes every fold/unfold swing the arm straight down through
            # the counter (it pushed a dinner plate 8 cm before the grasp).
            good = [s_ for s_ in sols if s_[1] < max(tol, 0.005)]
            same = [s_ for s_ in good if s_[0][3] > 0]
            if same:
                return min(same, key=lambda s_: s_[1])
            # else the shoulder-near-target-height solution unless it's clearly off
            if best is not None and best[1] < max(tol, 0.005):
                return best
        rng = np.random.default_rng(0)
        seeds = [None] + [("abs", p) for p in self.seed_poses] + [rng.uniform(-1, 1, 5) for _ in range(8)]
        for seed in seeds:
            q, err = self._ik_once(side, pos, down, iters, seed, R)
            if best is None or err < best[1]:
                best = (q, err)
            if err < tol:
                break
        return best

    def _ik_once(self, side, pos, down, iters, seed, R=None):
        m = self.m
        d2 = mujoco.MjData(m)
        d2.qpos[:] = self.d.qpos
        if isinstance(seed, tuple) and seed[0] == "full":
            d2.qpos[self.qadr[side]] = seed[1]
            if R is not None:  # roll: turn the TCP x axis onto the target's about the approach
                mujoco.mj_kinematics(m, d2)
                Rc = d2.site_xmat[m.site(f"{side}_tcp").id].reshape(3, 3)
                a = Rc[:, 2]
                phi = np.arctan2(np.cross(Rc[:, 0], R[:, 0]) @ a, Rc[:, 0] @ R[:, 0])
                jr = self.jids[side][5]
                lim = m.jnt_range[jr]
                if not lim[0] <= phi <= lim[1] and not Controller.EXACT_ROLL:
                    phi = phi - np.sign(phi) * np.pi  # fingers are symmetric: half a turn is the same grip
                d2.qpos[self.qadr[side][5]] = np.clip(phi, *lim)
        elif isinstance(seed, tuple) and seed[0] == "cmd":  # from these joint values, as they are
            d2.qpos[self.qadr[side]] = seed[1]
        elif isinstance(seed, tuple) and seed[0] == "abs":
            v = np.array(seed[1], float)
            if side == "l":
                v[0] = -v[0]
            d2.qpos[self.qadr[side][1:]] = v
        elif seed is not None:
            adr = self.qadr[side][1:]
            lo = m.jnt_range[self.jids[side][1:], 0]
            hi = m.jnt_range[self.jids[side][1:], 1]
            d2.qpos[adr] = np.clip(d2.qpos[adr] + seed * 0.5 * (hi - lo), lo, hi)
        site = m.site(f"{side}_tcp").id
        jac_p = np.zeros((3, m.nv))
        jac_r = np.zeros((3, m.nv))
        cols = self.dadr[side]
        lo = m.jnt_range[self.jids[side], 0]
        hi = m.jnt_range[self.jids[side], 1]
        for _ in range(iters):
            mujoco.mj_kinematics(m, d2)
            mujoco.mj_comPos(m, d2)
            err = np.asarray(pos) - d2.site_xpos[site]
            rows = [err]
            mujoco.mj_jacSite(m, d2, jac_p, jac_r, site)
            jacs = [jac_p[:, cols]]
            if R is not None:
                Rc = d2.site_xmat[site].reshape(3, 3)
                rows.append(0.3 * _turn(Rc, R))
                jacs.append(0.3 * jac_r[:, cols])
            elif down:
                z = d2.site_xmat[site].reshape(3, 3)[:, 2]
                rows.append(0.3 * cross(z, [0, 0, -1.0]))
                jacs.append(0.3 * jac_r[:, cols])
            e = np.concatenate(rows)
            if np.linalg.norm(e) < 1e-4:
                break
            J = np.vstack(jacs)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(J.shape[0]), e)
            q = d2.qpos[self.qadr[side]] + np.clip(dq, -0.2, 0.2)
            d2.qpos[self.qadr[side]] = np.clip(q, lo, hi)
        mujoco.mj_kinematics(m, d2)
        err = np.linalg.norm(np.asarray(pos) - d2.site_xpos[site])
        if R is not None:
            Rc = d2.site_xmat[site].reshape(3, 3)
            err += 0.05 * np.linalg.norm(_turn(Rc, R))
            if Rc[:, 2] @ R[:, 2] < 0.5:  # _turn is also zero with the hand pointing backwards
                err += 1.0
            if Controller.EXACT_ROLL and np.trace(Rc.T @ R) < 1:  # over 90 degrees off
                err += 1.0
        elif down:
            err += 0.05 * np.linalg.norm(np.cross(d2.site_xmat[site].reshape(3, 3)[:, 2], [0, 0, -1.0]))
        return d2.qpos[self.qadr[side]].copy(), err

    STOW = (0.0, -1.3, 2.5, 0.4)  # pitch variant: yaw, shoulder, elbow, wrist pitch, arm folded up
    CLEAR = 0.30  # pitch variant: how far above the goal big moves unfold (m)

    def _short_of_itself(self, side, q_target):
        """q_target, or the last place on the straight joint way there before the arm would touch the robot itself."""
        import grasping as g

        q0 = self.d.qpos[self.qadr[side]].copy()
        way = q0 + np.linspace(0, 1, 21)[1:, None] * (q_target - q0)
        k = g.own_way(self.m, self.d, side, way)
        return q_target if k == len(way) else way[k - 1] if k else q0

    def is_big_move(self, side: str, q_target) -> bool:
        """Whether a move goes through free space, as against the short straight ones that
        end in contact: the hand travels NEAR or further, or turns by more than 20 degrees."""
        m, site = self.m, self.m.site(f"{side}_tcp").id
        dg = mujoco.MjData(m)
        dg.qpos[:] = self.d.qpos
        dg.qpos[self.qadr[side]] = q_target
        mujoco.mj_kinematics(m, dg)
        turn = np.trace(dg.site_xmat[site].reshape(3, 3).T @ self.d.site_xmat[site].reshape(3, 3))
        far = np.linalg.norm(dg.site_xpos[site] - self.d.site_xpos[site]) >= self.NEAR
        return bool(far or turn < 1 + 2 * np.cos(0.35))

    NEAR = 0.35  # m

    def move_joints(self, side: str, q_target, seconds: float, transit: bool = True):
        if self.planner is not None and transit:
            q_target = np.asarray(q_target, float)
            if (self.planner.move(side, q_target) if self.is_big_move(side, q_target)
                    else self.planner.line(side, q_target, seconds)):
                return
        if self.pitch_arm and transit:
            q0 = np.array([self.d.ctrl[a] for a in self.aids[side]])
            qt = np.asarray(q_target, float)
            # where the goal pose is near, go along a straight line in Cartesian space
            # (approaches, pushes); scripts written for the SCARA arm expect that
            m, site = self.m, self.m.site(f"{side}_tcp").id
            dg = mujoco.MjData(m)
            dg.qpos[:] = self.d.qpos
            dg.qpos[self.qadr[side]] = qt
            mujoco.mj_kinematics(m, dg)
            p_goal, R_goal = dg.site_xpos[site].copy(), dg.site_xmat[site].reshape(3, 3).copy()
            p_now = self.d.site_xpos[site].copy()
            R_now = self.d.site_xmat[site].reshape(3, 3)
            dist = np.linalg.norm(p_goal - p_now)
            same_R = np.trace(R_goal.T @ R_now) > 1 + 2 * np.cos(0.35)
            if 0.01 < dist < 0.35 and same_R and np.max(np.abs(qt[2:5] - q0[2:5])) > 0.15:
                n = int(np.clip(dist / 0.03, 2, 12))
                for k in range(1, n):
                    qk, err = self._ik_once(side, p_now + (p_goal - p_now) * k / n, False, 100, None, R_goal)
                    if err > 0.02:
                        break
                    self.move_joints(side, qk, seconds / n, transit=False)
                return self.move_joints(side, qt, seconds / n, transit=False)
            if np.max(np.abs(qt[2:5] - q0[2:5])) > 0.8:
                # A joint-space move of a pitch arm sweeps the hand through a big vertical
                # arc, which knocks dishes over (it pushed a dinner plate 7 cm with 15 cm of
                # clearance). For big moves: raise, fold the arm, turn, unfold at least
                # CLEAR above the goal, then come straight down onto it.
                hi = self.m.jnt_range[self.jids[side][0], 1]
                up = min(max(q0[0], qt[0]) + self.CLEAR, hi)
                q1 = q0.copy(); q1[0] = up
                q2 = q1.copy(); q2[2:5] = self.STOW[1:]
                q3 = q2.copy(); q3[1] = qt[1]; q3[5] = qt[5]
                q4 = qt.copy(); q4[0] = up
                if up - qt[0] < self.CLEAR - 1e-6:
                    # the lift can't rise far enough: unfold over the goal with another arm
                    # pose, then follow a straight vertical line down
                    qa, err = self._ik_once(side, p_goal + [0, 0, self.CLEAR], False, 200, ("full", q4), R_goal)
                    if err < 0.02:
                        q4 = qa
                for qq, t in ((q1, 0.25), (q2, 0.25), (q3, 0.15), (q4, 0.25)):
                    self.move_joints(side, qq, max(0.4, seconds * t), transit=False)
                if q4[0] - qt[0] >= self.CLEAR - 1e-6 or np.allclose(q4[1:], qt[1:]):
                    return self.move_joints(side, qt, max(0.4, seconds * 0.3), transit=False)
                p4 = self.d.site_xpos[site].copy()
                n = int(np.clip(np.linalg.norm(p_goal - p4) / 0.03, 2, 12))
                for k in range(1, n):
                    qk, err = self._ik_once(side, p4 + (p_goal - p4) * k / n, False, 100, None, R_goal)
                    if err > 0.02:
                        break
                    self.move_joints(side, qk, max(0.1, seconds * 0.3 / n), transit=False)
                return self.move_joints(side, qt, max(0.2, seconds * 0.3 / n), transit=False)
        q0 = np.array([self.d.ctrl[a] for a in self.aids[side]])
        q_target = self._short_of_itself(side, np.asarray(q_target, float))
        n = max(1, int(seconds / self.m.opt.timestep))
        for i in range(n):
            a = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)  # smooth start/stop
            for aid, v in zip(self.aids[side], q0 + a * (np.asarray(q_target) - q0)):
                self.d.ctrl[aid] = v
            self.step()
        if self.pitch_arm:
            # the belt lift tops out near 0.4 m/s in the sim; wait for it (up to 2 s)
            # rather than starting the next move from a pose the arm hasn't reached
            for _ in range(int(2.0 / self.m.opt.timestep)):
                if np.max(np.abs(self.d.qpos[self.qadr[side]] - np.asarray(q_target))) < 0.01:
                    break
                self.step()

    def move_tcp(self, side: str, pos, down: bool = False, seconds: float = 1.5):
        self.move_joints(side, self.ik(side, pos, down=down), seconds)
