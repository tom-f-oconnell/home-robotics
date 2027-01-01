"""Pushing and pulling things that move on hinges and slides, with base and arm together.

A motion is written as what the *thing* does: a list of `Way`points, each with the door angle
or rack position at that moment and where the hand has to be then. `find` looks for a base
pose and arm poses that follow all of them without hitting anything, with joint torques the arm
has for the force the job needs, and `run` carries it out. Either the base stands still
and the arm does the moving, or (base_moves) the base drives toward or away from the counter with the
hand, which is how the stock arms get enough force: their shoulder and elbow give up at 6.8 N*m.
"""

from __future__ import annotations

import copy
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "sim" / "dish_unloading", REPO / "robot" / "aharobot"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import grasping as g  # noqa: E402
import hands  # noqa: E402
import together  # noqa: E402
import variants  # noqa: E402
from aharobot_utils import Controller, _turn  # noqa: E402
from compute import as_done, farm, job  # noqa: E402
from dish_unloading import scene  # noqa: E402
from dish_unloading import working_dishwasher as wd  # noqa: E402

X, Y, Z = np.eye(3)
CHASSIS = ((-0.583, 0.069), (-0.276, 0.276))
TIP = 0.015  # m the fingertips reach beyond the TCP
LID_ROOM = 0.012  # m
FIXED_BASE = 0.8  # share of tries that stay on the base position picked at random
STEP = 0.03  # m of hand travel between checked poses
TORQUE_SHARE = 0.8  # of a joint's limit that a planned push may use
BASE = ("base_x", "base_y", "base_yaw")


@dataclass
class Way:
    pos: np.ndarray
    R: np.ndarray
    parts: dict = field(default_factory=dict)  # {"door": rad, "lower": m, "upper": m}, where not as now
    force: np.ndarray | None = None  # N the hand has to push with here (world)


@dataclass
class Option:
    ways: list  # of Way, from first contact to the end
    touch: tuple = ()  # bodies the fingers (only) may press on
    before: np.ndarray = None  # where the hand comes from, as an offset from the first way (m)
    after: np.ndarray = None  # where it goes afterwards, as an offset from the last
    base_moves: bool = False
    near_ok: tuple = ()  # bodies anything of the hand may brush, such as pods in the bucket
    through: tuple = ()  # bodies the hand may push out of its way
    grip: float | None = None  # finger position during the motion, if not as now


@dataclass
class Plan:
    option: Option
    index: int
    base: np.ndarray  # x, y, yaw at each way (n, 3)
    qs: np.ndarray  # arm (n, 6)
    q_in: np.ndarray  # arm poses from before the first contact to it (k, 6)
    q_out: np.ndarray  # and from the last contact back off it
    b_in: np.ndarray  # where the base stands at each of q_in (k, 3)
    b_out: np.ndarray  # and of q_out
    load: float  # largest share of a joint's torque limit

    @property
    def q_before(self):
        return self.q_in[0]

    @property
    def base_before(self):
        return self.b_in[0]


class Mover:
    """Plans and runs motions for one robot in one scene. `machine` is a wd.Machine."""

    def __init__(self, ctrl: Controller, machine: wd.Machine, variant: str, seed: int = 0, log=print):
        self.ctrl, self.m, self.d, self.machine = ctrl, ctrl.m, ctrl.d, machine
        self.variant = variant
        self.rng = np.random.default_rng(seed)
        self.say = log
        m = self.m
        self.badr = [m.joint(j).qposadr[0] for j in BASE]
        self.bdof = [m.joint(j).dofadr[0] for j in BASE]
        self.bact = [m.actuator(j).id for j in BASE]
        # inverse kinematics on the robot alone, which is many times quicker than on the kitchen
        self.rm = variants.make_spec(variant).compile()
        self.rd = mujoco.MjData(self.rm)
        self.radr = {s: np.array([self.rm.joint(j).qposadr[0] for j in (*BASE, *(f"joint_{s}{k}" for k in range(1, 7)))]) for s in "rl"}
        self.rdof = {s: np.array([self.rm.joint(j).dofadr[0] for j in (*BASE, *(f"joint_{s}{k}" for k in range(1, 7)))]) for s in "rl"}
        self.lim = {s: np.array([self.rm.joint(f"joint_{s}{k}").range for k in range(1, 7)]).T for s in "rl"}
        self.max_tau = {s: np.array([m.actuator(f"{s}{k}").forcerange[1] for k in range(1, 7)]) for s in "rl"}
        self.pitch = ctrl.pitch_arm
        # collision checks: the robot against everything, nothing else
        self.robot = g.robot_bodies(m)
        pm = self.pm = copy.copy(m)
        solid = (m.geom_contype | m.geom_conaffinity) > 0
        mine = np.isin(m.geom_bodyid, list(self.robot))
        pm.geom_contype[:] = np.where(solid & mine, 1, 0)
        pm.geom_conaffinity[:] = np.where(solid, 1, 0)
        # the open lid is easily dragged shut in passing: racks are moved with some room to it
        self.fixed = {m.body("pod_bucket").id} if scene.BUCKET else set()
        self.lid = m.body("pod_lid").id
        pm.geom_margin[m.geom_bodyid == self.lid] = LID_ROOM
        self.pd = mujoco.MjData(pm)
        self.hand = {s: g.subtree(m, f"link_{s}6") for s in "rl"}
        self.fingers = {s: {m.body(f).id for f in g.FINGERS[s]} for s in "rl"}
        self.finger_adr = {s: [m.joint(f"joint_{s}7{f}").qposadr[0] for f in "rl"] for s in "rl"}
        self.all_fingers = self.fingers["r"] | self.fingers["l"]
        self.home = {s: np.array([variants.home(variant).get(f"joint_{s}{k}", 0.0) for k in range(1, 7)]) for s in "rl"}
        # arms folded and high enough to pass over the counter and the open door
        for s in "rl":
            self.home[s][0] = min(1.0, self.lim[s][1, 0])

    # ------------------------------------------------------------------- where things are
    def base(self):
        return self.d.qpos[self.badr].copy()

    def lane(self) -> float:
        """Base y at which the robot can turn and drive sideways, in front of the open door."""
        return scene.DOOR_FRONT_Y - 0.72

    def base_blocked(self, x, y, yaw, door=None) -> bool:
        c, s = np.cos(yaw), np.sin(yaw)
        a, b = (v.ravel() for v in np.meshgrid(np.linspace(*CHASSIS[0], 8), np.linspace(*CHASSIS[1], 6)))
        px, py = x + c * a - s * b, y + s * a + c * b
        if (py > -0.015).any():
            return True
        q = self.machine.angle() if door is None else door
        sh = wd.shape()
        ends = [wd.door_point(q, 0, sh.handle[0], sh.height, sh)[1], wd.door_point(q, 0, sh.handle[0], sh.handle[1], sh)[1]]
        return bool(((np.abs(px) < 0.34) & (py > min(ends) - 0.02)).any())

    # ------------------------------------------------------------------------ kinematics
    def _ik(self, side, q, pos, R, free, iters=60, tol=0.0015):
        """Damped least squares over the joints marked in `free` (base x, y, yaw, then the arm)."""
        m, d = self.rm, self.rd
        adr, dof = self.radr[side], self.rdof[side]
        site = m.site(f"{side}_tcp").id
        lo, hi = self.lim[side]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q = np.array(q, float)
        cols = dof[free]
        for k in range(iters + 1):
            d.qpos[adr] = q
            mujoco.mj_kinematics(m, d)
            e = np.r_[pos - d.site_xpos[site], 0.3 * _turn(d.site_xmat[site].reshape(3, 3), R)]
            if np.linalg.norm(e) < 3e-4 or k == iters:
                break
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jp, jr, site)
            J = np.vstack([jp[:, cols], 0.3 * jr[:, cols]])
            dq = J.T @ np.linalg.solve(J @ J.T + 5e-4 * np.eye(6), e)
            q[free] += np.clip(dq, -0.25, 0.25)
            q[3:] = np.clip(q[3:], lo, hi)
        Rc = d.site_xmat[site].reshape(3, 3)
        off = np.linalg.norm(pos - d.site_xpos[site])
        ang = np.arccos(np.clip((np.sum(Rc * R) - 1) / 2, -1, 1))
        return q, off < max(tol, 0.0015) * 2 and ang < 0.06

    def _load(self, side, force) -> float:
        """Share of the joint torque limits a force at the hand takes, for the pose last solved."""
        m, d = self.rm, self.rd
        jp = np.zeros((3, m.nv))
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, jp, None, m.site(f"{side}_tcp").id)
        tau = jp[:, self.rdof[side][3:]].T @ force
        return float((np.abs(tau) / self.max_tau[side]).max())

    # ------------------------------------------------------------------------ collisions
    def place_parts(self, d2, parts):
        """Put door and racks where `parts` says, in a scratch copy of the scene."""
        if "door" in parts:
            d2.qpos[self.machine.q["door_hinge"]] = parts["door"]
        for r in ("lower", "upper"):
            if r in parts:
                wd.move_rack(self.m, d2, r, parts[r], self.dishes[r])

    def hits(self, side, q9, parts, touch=(), near_ok=(), held=None, through=(), grip=None) -> str | None:
        """What the robot would hit standing at base q9[:3] with the arm at q9[3:], or None."""
        m, pm, pd = self.m, self.pm, self.pd
        pd.qpos[:] = self.d.qpos
        o = "l" if side == "r" else "r"
        pd.qpos[self.ctrl.qadr[o]] = self.home[o]
        pd.qpos[self.badr] = q9[:3]
        pd.qpos[self.ctrl.qadr[side]] = q9[3:]
        if grip is not None:
            pd.qpos[self.finger_adr[side]] = grip, -grip
        self.place_parts(pd, parts)
        mujoco.mj_kinematics(pm, pd)
        mujoco.mj_comPos(pm, pd)
        mujoco.mj_collision(pm, pd)
        touch = {m.body(t).id for t in touch}
        near = {m.body(t).id for t in near_ok}
        through = {m.body(t).id for t in through}
        room = LID_ROOM if any(m.body(t).name.endswith("_rack") for t in touch) else 0.0
        for (a, b), dist in zip(pm.geom_bodyid[pd.contact.geom[: pd.ncon]].tolist(), pd.contact.dist[: pd.ncon].tolist()):
            if a in self.robot and b in self.robot:
                if dist < -0.003 and not (a in self.all_fingers and b in self.all_fingers):
                    return f"{m.body(a).name} on {m.body(b).name}"
                continue
            mine, other = (a, b) if a in self.robot else (b, a)
            if other == held or other in through:
                continue
            allowed = 0.0
            if mine in self.fingers[side] and other in touch:
                allowed = 0.02
            elif mine in self.hand[side] and other in near:
                allowed = 0.008  # loose things, they give way
            elif other == self.lid:
                allowed = -room
            if dist < -allowed:
                return f"{m.body(mine).name} on {m.body(other).name}"
        return None

    def hand_room(self, side, op: Option, grips, tries=6) -> float | None:
        """How deep the hand alone would be in something at the option's first way (m, 0 = clear), wherever the
        robot stands, at the worst of the given finger positions; None if it can't be held that way at all.
        Sorts out hopeless options quickly."""
        w, m, pm, pd = op.ways[0], self.m, self.pm, self.pd
        self.dishes = {r: [] for r in ("lower", "upper")}
        for _ in range(tries):
            q, ok = self._ik(side, self._random_start(side, w, False), w.pos, w.R, np.ones(9, bool), 100)
            if ok:
                break
        else:
            return None
        touch, depth = {m.body(t).id for t in op.touch}, 0.0
        for grip in grips:
            self.hits(side, q, w.parts, grip=grip)
            for (a, b), dist in zip(pm.geom_bodyid[pd.contact.geom[: pd.ncon]].tolist(), pd.contact.dist[: pd.ncon].tolist()):
                mine, other = (a, b) if a in self.hand[side] else (b, a)
                if mine in self.hand[side] and other not in self.robot and not (mine in self.fingers[side] and other in touch):
                    # only loose things give way
                    depth = max(depth, -dist if m.body_dofnum[other] == 6 and other not in self.fixed else 1.0 if dist < 0 else 0.0)
        return depth

    # -------------------------------------------------------------------------- planning
    def find(self, side, options, seconds=20.0, keep=3, held=None, max_load=TORQUE_SHARE, stats=None, stay=False) -> Plan | None:
        """A base pose and arm poses for one of the options; the least loaded of the first few found.
        stay: only from where the robot stands now."""
        stats = {} if stats is None else stats
        if not farm.helper:
            return self._find(side, options, seconds, keep, held, max_load, stats, stay)
        # several searches at once, each for one, until there are enough
        packed = pickle.dumps(options, 5)  # once: there can be thousands
        todo = [_find_there.soon(self.m, self.d, self.variant, self.home, self.rng.integers(2**31), side, packed, seconds, held, max_load, stay)
                for _ in range(max(farm.workers, keep))]
        found = []
        for j in as_done(todo):
            pl, st = j.result()
            for k, v in st.items():
                stats[k] = stats.get(k, 0) + v
            if pl is not None:
                pl.option = options[pl.index]
                found.append(pl)
                if len(found) == keep:
                    break
        for j in todo:
            j.drop()
        return min(found, key=lambda p: p.load) if found else None

    def _find(self, side, options, seconds, keep, held, max_load, stats, stay):
        import time

        self.dishes = {r: wd.dishes_in(self.m, self.d, r) for r in ("lower", "upper")}
        found, t0, k = [], time.time(), 0

        # options that keep failing at the first hurdle are tried less and less
        got, n = np.full(len(options), 1.0), np.full(len(options), 1.0)

        def no(why):
            stats[why] = stats.get(why, 0) + 1
            got[i] += 0.0 if why == "no reach" else 0.1 if why.startswith("base blocked") else 0.5

        seconds *= farm.slow
        while time.time() - t0 < seconds and len(found) < keep:
            if k % 50 == 0:
                share = np.cumsum((got / n) ** 2)
            i = min(int(np.searchsorted(share, self.rng.random() * share[-1])), len(options) - 1)
            k += 1
            n[i] += 1
            pl = self._try(side, options[i], no, held, max_load, stay)
            if pl is not None:
                pl.index = i
                if self._way_there(side, pl, held):
                    found.append(pl)
                else:
                    no("no clear way to the first pose")
        stats["tries"] = k
        return min(found, key=lambda p: p.load) if found else None

    def _try(self, side, op: Option, no, held, max_load, stay=False):
        ways, rng = op.ways, self.rng
        n = len(ways)
        # the end of a push and the start of a pull are the furthest in: solve one of those first
        a = 0 if rng.random() < 0.5 else n - 1
        w = ways[a]
        q = self._random_start(side, w, op.base_moves)
        free = np.ones(9, bool)
        if stay:
            q[:3] = self.base()
        free[2] = not op.base_moves  # facing the counter, so that driving straight is a push or a pull
        if op.base_moves:  # stay on the spot picked, which is a possible one, or move from it along y, or anywhere
            free[:2] = [(False, False), (False, True), (False, True), (True, True)][rng.integers(4)]
        elif stay:
            free[:3] = False
        elif rng.random() < FIXED_BASE:  # the same: solving for the base too tends to end inside the counter
            free[:2] = False
        q, ok = self._ik(side, q, w.pos, w.R, free, 150)
        if not ok:
            return no("no reach")
        if self.pitch and q[6] < 0:
            return no("elbow the other way")
        if not stay and self.base_blocked(*q[:3], w.parts.get("door")):  # stand as near as allowed, reach the rest
            for _ in range(25):
                q[1] -= 0.02
                if not self.base_blocked(*q[:3], w.parts.get("door")):
                    break
            free[1] = False
            q, ok = self._ik(side, q, w.pos, w.R, free, 80)
            if not ok or self.base_blocked(*q[:3], w.parts.get("door")):
                return no("base blocked")
        out = [None] * n
        out[a] = q
        arm = np.r_[[False] * 3, [True] * 6]
        load = 0.0
        for order in (range(a, n), range(a, -1, -1)):
            prev = q
            for i in order:
                w = ways[i]
                if i != a:
                    q0 = prev.copy()
                    if op.base_moves:
                        q0[1] += w.pos[1] - ways[i - 1 if order.step > 0 else i + 1].pos[1]
                    qi, ok = self._ik(side, q0, w.pos, w.R, arm, 60)
                    if not ok or np.abs(qi[4:] - prev[4:]).max() > 0.6:
                        return no(f"can't follow to {i / max(n - 1, 1):.1f}")
                    prev = out[i] = qi
                    if op.base_moves and self.base_blocked(*qi[:3], w.parts.get("door")):
                        return no("base blocked on the way")
                else:
                    self._ik(side, q, w.pos, w.R, arm, 0)
                if w.force is not None:
                    load = max(load, self._load(side, w.force))
                    if load > max_load:
                        return no("too much torque")
                if h := self.hits(side, out[i], w.parts, op.touch, op.near_ok, held, op.through, op.grip):
                    return no(h)
        ends = []
        for off, i in ((op.before, 0), (op.after, n - 1)):
            why = None
            # with the arm, or if it can't and the base may move, by driving
            for drives in (False, True) if op.base_moves else (False,):
                line, why = self._line(side, out[i], ways[i], off, drives, op, held)
                if why is None:
                    break
            if why:
                return no(why)
            ends.append(np.array(line))
        ends[0] = ends[0][::-1]
        return Plan(op, 0, np.array([o[:3] for o in out]), np.array([o[3:] for o in out]),
                    ends[0][:, 3:], ends[1][:, 3:], ends[0][:, :3], ends[1][:, :3], load)

    def _line(self, side, q, way: Way, off, drives, op: Option, held):
        """Straight away from a way by the offset `off`: ([base and arm poses], None), or (None, why not)."""
        line = [q]
        arm = np.r_[[False] * 3, [True] * 6]
        steps = 0 if off is None else max(1, int(np.ceil(np.linalg.norm(off) / STEP)))
        for s in range(1, steps + 1):
            q0 = line[-1].copy()
            if drives:
                q0[1] += off[1] / steps
            qi, ok = self._ik(side, q0, way.pos + np.asarray(off) * s / steps, way.R, arm, 60)
            if not ok or np.abs(qi[4:] - q0[4:]).max() > 0.6:
                return None, "can't back off"
            if drives and self.base_blocked(*qi[:3], way.parts.get("door")):
                return None, "base blocked backing off"
            if h := self.hits(side, qi, way.parts, op.touch, op.near_ok, held, op.through, op.grip):
                return None, "backing off: " + h
            line.append(qi)
        return line, None

    def _random_start(self, side, w: Way, facing):
        rng = self.rng
        lo, hi = self.lim[side]
        z, down = w.pos[2], -w.R[2, 2]
        for _ in range(200):
            if w.pos[1] > 0 and z > 0.85 and rng.random() < 0.7:  # at the counter
                yaw = np.pi / 2 if facing else np.pi / 2 + rng.normal(0, 0.6)
                b = np.array([w.pos[0] + rng.uniform(-0.6, 0.6), -0.11 - rng.exponential(0.12), yaw])
                if self.base_blocked(*b, w.parts.get("door")):
                    continue
                break
            if facing and abs(w.R[0, 2]) > 0.75:  # reaching sideways, over the wheels' line of travel
                b = np.array([w.pos[0] - np.sign(w.R[0, 2]) * rng.uniform(0.3, 0.9), w.pos[1] + rng.uniform(-0.45, 0.25), np.pi / 2])
                if self.base_blocked(*b, w.parts.get("door")):
                    continue
                break
            if facing and rng.random() < 0.6:  # beside the open door, facing the counter
                b = np.array([rng.choice([-1, 1]) * (0.622 + rng.exponential(0.03)), w.pos[1] - rng.uniform(0.2, 0.85), np.pi / 2])
                if self.base_blocked(*b, w.parts.get("door")):
                    continue
                break
            if rng.random() < 0.35:  # right up against the front of the open door, facing it
                reach = min(wd.door_point(w.parts.get("door", self.machine.angle()), 0, 0, wd.shape().height)[1], 0.0)
                b = np.array([w.pos[0] + rng.uniform(-0.45, 0.45), reach - 0.09 - rng.exponential(0.06), np.pi / 2])
                break
            yaw = np.pi / 2 if facing else rng.uniform(-np.pi, np.pi)
            ang, dist = rng.uniform(-np.pi, np.pi), rng.uniform(0.25, 0.95)
            b = np.array([w.pos[0] + dist * np.cos(ang), w.pos[1] + dist * np.sin(ang), yaw])
            if not self.base_blocked(*b, w.parts.get("door")):
                break
        q = np.r_[b, rng.uniform(lo, hi)]
        rise = 0.45 if side in variants.ROBOTS[self.variant].riser_arms and variants.ROBOTS[self.variant].riser else 0.0
        q[3] = np.clip(z - rise - 0.07 + rng.uniform(-0.1, 0.45), lo[0], hi[0])
        if self.pitch:
            sh, el = rng.uniform(-1.4, 0.6), rng.uniform(0.3, 2.4)
            want = np.arcsin(np.clip(down, -1, 1))  # how far down the hand points
            q[4:] = rng.uniform(-1.2, 1.2), sh, el, want - sh - el, rng.choice([-1.57, 0.0, 1.57])
            q[4:] = np.clip(q[4:], lo[1:], hi[1:])
        return q

    def _planner(self, d2):
        from planning import ArmPlanner

        return ArmPlanner(Controller(self.m, d2), timeout=0.4)

    def _way_there(self, side, pl: Plan, held) -> bool:
        """Whether the arm finds a way from its folded pose to the first one, once the base stands there."""
        d2 = mujoco.MjData(self.m)
        d2.qpos[:] = self.d.qpos
        d2.qpos[self.badr] = pl.base_before
        for s in "rl":
            d2.qpos[self.ctrl.qadr[s]] = self.home[s]
        if held is not None:  # move it along, in the hand as it is now
            rel = g.grasp_transform(self.m, self.d, side, self.m.body(held).name)
            mujoco.mj_kinematics(self.m, d2)
            p, R = g.tcp_pose(self.m, d2, side)
            a = self.m.jnt_qposadr[self.m.body_jntadr[held]]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (R @ rel[1]).ravel())
            d2.qpos[a:a + 7] = [*(p + R @ rel[0]), *quat]
        mujoco.mj_forward(self.m, d2)
        return self._planner(d2).plan(side, pl.q_before, q_start=self.home[side], held=held) is not None

    # ------------------------------------------------------------------------- execution
    def arm_to(self, side, q, held=None) -> bool:
        """Big move of one arm through free space, planned around whatever is there."""
        if self.ctrl.planner is not None and self.ctrl.planner.move(side, q):
            self._wait_lift(side, q[0])
            return True
        q1 = np.array([self.d.ctrl[a] for a in self.ctrl.aids[side]])
        q1[0] = max(q1[0], q[0], self.home[side][0])
        self.ctrl.move_joints(side, q1, 2.0, transit=False)  # lift first
        self._wait_lift(side, q1[0])
        self.ctrl.move_joints(side, np.r_[q1[0], q[1:]], 2.0, transit=False)
        self.ctrl.move_joints(side, q, 2.0, transit=False)
        self._wait_lift(side, q[0])
        return False

    def _wait_lift(self, side, z):
        for _ in range(40):
            if abs(self.d.qpos[self.ctrl.qadr[side][0]] - z) < 0.006:
                return
            self.ctrl.run(0.2)

    def fold(self, sides="rl"):
        for s in sides:
            if np.abs(self.d.qpos[self.ctrl.qadr[s]] - self.home[s]).max() > 0.03:
                self.arm_to(s, self.home[s])

    def drive(self, x, y, yaw):
        """Back out to the lane if needed, turn and drive there, and in. Arms should be folded."""
        lane = min(self.lane(), y)
        if together.ON and together.go(self.ctrl, (x, y, yaw), self.base_blocked, settle=0.2):
            return
        g.drive_base(self.ctrl, x, y, yaw, clear_y=lane, speed=0.3, keep_out=self.base_blocked)
        if self.ctrl.path_blocked:
            self.say("  no clear way to drive there; went the default way")

    def go_to_start(self, side, pl: Plan):
        """Fold, drive to where the plan stands, bring the hand to just before the first contact."""
        off = self.base() - pl.base_before
        off[2] = (off[2] + np.pi) % (2 * np.pi) - np.pi
        if np.abs(off).max() > 0.01:
            self.fold()
            self.drive(*pl.base_before)
        self.arm_to(side, pl.q_before)
        self.settle_base(pl.base_before)

    def shifted(self, side, pl: Plan, by=0.0, rolled=None) -> Plan:
        """The plan with the hand moved by `by` (m, room) all the way, by the arm alone; for a few mm or cm.
        rolled: the base has turned out to stand elsewhere than it took itself to when the plan was made: compose(rolled, pose)."""
        from dataclasses import replace

        from belief import compose

        arm, site = np.r_[[False] * 3, [True] * 6], self.rm.site(f"{side}_tcp").id
        there = (lambda b: np.array([compose(rolled, x) for x in b])) if rolled is not None else (lambda b: b)

        def move(bases, qs):
            out = []
            for b, c, q in zip(bases, there(bases), qs):
                self._ik(side, np.r_[b, q], np.zeros(3), np.eye(3), arm, 0)
                p, R = self.rd.site_xpos[site].copy(), self.rd.site_xmat[site].reshape(3, 3).copy()
                out.append(self._ik(side, np.r_[c, q], p + by, R, arm, 60)[0][3:])
            return np.array(out)

        return replace(pl, qs=move(pl.base, pl.qs), q_in=move(pl.b_in, pl.q_in), q_out=move(pl.b_out, pl.q_out),
                       base=there(pl.base), b_in=there(pl.b_in), b_out=there(pl.b_out))

    def tip_at(self, side, base, q):
        """Where the hand (TCP) is for a base pose and arm pose, with exact motors."""
        self._ik(side, np.r_[base, q], np.zeros(3), np.eye(3), np.r_[[False] * 3, [True] * 6], 0)
        return self.rd.site_xpos[self.rm.site(f"{side}_tcp").id].copy()

    def beside(self, side, q9, by):
        """(arm pose, whether it can be used) for the hand moved by `by`, turned as it is and the base standing still."""
        arm, site = np.r_[[False] * 3, [True] * 6], self.rm.site(f"{side}_tcp").id
        self._ik(side, q9, np.zeros(3), np.eye(3), arm, 0)
        p, R = self.rd.site_xpos[site].copy(), self.rd.site_xmat[site].reshape(3, 3).copy()
        q = np.array(q9, float)
        for s in np.linspace(0, 1, 6)[1:]:
            q, ok = self._ik(side, q, p + np.asarray(by) * s, R, arm, 60)
            if not ok or self.hits(side, q, {}, near_ok=()) is not None:
                return q[3:], False
        return q[3:], True

    def settle_base(self, b, seconds=0.4):
        self.follow(None, np.tile(b, (2, 1)), None, seconds)

    def follow(self, side, base, qs, seconds, until=None, limit=1.0):
        """Base and arm along the given poses (n, 3) and (n, 6), evenly spread over `seconds`. The arm's
        commands gather up what the joints lag behind, as the integral part of a servo does;
        until() -> True stops it early. Returns whether it did."""
        m, d, ctrl = self.m, self.d, self.ctrl
        dt = m.opt.timestep
        n = max(2, int(seconds / dt))
        base = np.array(base, float)  # the same heading, counted from where the wheels are now
        base[:, 2] += 2 * np.pi * np.round((d.qpos[self.badr[2]] - base[0, 2]) / (2 * np.pi))
        ts = np.linspace(0, 1, n)
        smooth = 0.5 - 0.5 * np.cos(np.pi * ts)
        grid = np.linspace(0, 1, len(base))
        B = np.stack([np.interp(smooth, grid, base[:, i]) for i in range(3)], 1)
        A = None if qs is None else np.stack([np.interp(smooth, grid, qs[:, i]) for i in range(6)], 1)
        vb = np.gradient(B, dt, axis=0)
        H = hands.of(m)
        if hands.RULE and np.abs(B - B[0]).max() > 0.01:  # no faster than a low hand may go over the floor
            d2, v, last = mujoco.MjData(m), 0.0, None
            d2.qpos[:] = d.qpos
            for k in np.unique(np.linspace(0, n - 1, 25).astype(int)):
                d2.qpos[self.badr] = B[k]
                if side:
                    d2.qpos[ctrl.qadr[side]] = A[k]
                mujoco.mj_kinematics(m, d2)
                p = H.corners(d2).reshape(-1, 3)
                bad = H.is_out(p, B[k])
                if last is not None and (bad | last[2]).any():
                    v = max(v, float(np.hypot(*(p - last[1])[bad | last[2], :2].T).max()) / ((k - last[0]) * dt))
                last = k, p, bad
            if v > 1.02 * hands.lim.HAND_OUT:
                return self.follow(side, base, qs, seconds * v / hands.lim.HAND_OUT, until, limit)
        if side:
            aids, adr = ctrl.aids[side], ctrl.qadr[side]
            lag = np.array([d.ctrl[a] for a in aids]) - d.qpos[adr]
            cap = np.array([0.02, 0.35, 0.35, 0.35, 0.35, 0.35]) * limit
            lo, hi = m.actuator_ctrlrange[aids].T
        done = False
        for k in range(n):
            err = B[k] - d.qpos[self.badr]
            d.ctrl[self.bact] = np.clip(vb[k] + 4.0 * err, -0.4, 0.4)
            if side:
                lag = np.clip(lag + 4.0 * dt * (A[k] - d.qpos[adr]), -cap, cap)
                d.ctrl[aids] = np.clip(A[k] + lag, lo, hi)
            ctrl.step()
            if until is not None and until():
                done = True
                break
        d.ctrl[self.bact] = 0.0
        return done

    def run(self, side, pl: Plan, speed=0.12, until=None, name="", over=0.0):
        """First contact to last pose. `over` (m) keeps pushing that much further along the last bit."""
        base, qs = pl.base, pl.qs
        self.approach(side, pl, 1.0)
        length = sum(np.linalg.norm(b.pos - a.pos) for a, b in zip(pl.option.ways[:-1], pl.option.ways[1:]))
        done = False
        if len(qs) > 1:
            done = self.follow(side, base, qs, max(0.5, length / speed), until)
        if until is not None and not done:
            b, q = base[-1], qs[-1]
            if over:  # lean on it a little more with the base
                b2 = b + [0, over, 0]
                done = self.follow(side, np.stack([b, b2]), np.stack([q, q]), max(0.6, abs(over) / 0.03), until)
            if not done:
                done = self.follow(side, np.stack([b, b]) + [0, over, 0], np.stack([q, q]), 0.8, until)
        return done

    def nudge(self, side, by):
        """Shift the commanded hand position by a few tenths of a millimetre."""
        q0 = np.r_[self.base(), self.d.qpos[self.ctrl.qadr[side]]]
        self._ik(side, q0, np.zeros(3), np.eye(3), np.ones(9, bool), 0)
        m, d = self.rm, self.rd
        mujoco.mj_comPos(m, d)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, m.site(f"{side}_tcp").id)
        J = np.vstack([jp, 0.3 * jr])[:, self.rdof[side][3:]]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[by, 0, 0, 0])
        self.d.ctrl[self.ctrl.aids[side]] += np.clip(dq, -0.01, 0.01)

    def approach(self, side, pl: Plan, seconds):
        """From before the first contact straight to it."""
        self.follow(side, pl.b_in, pl.q_in, seconds)

    def back_off(self, side, pl: Plan):
        if len(pl.q_out) < 2:
            return
        # from where the arm really is (it may have stopped early), easing into the planned way out
        off = self.d.qpos[self.ctrl.qadr[side]] - pl.q_out[0]
        qs = pl.q_out + off * np.linspace(1, 0, len(pl.q_out))[:, None]
        self.follow(side, self.base() + pl.b_out - pl.b_out[0], qs, 1.0)


def along(fn, n):
    """n Ways from fn(s), s from 0 to 1."""
    return [fn(s) for s in np.linspace(0, 1, n)]


def hand(tilt=0.0, yaw=0.0, roll=0.0) -> np.ndarray:
    """Hand pointing at the counter (+y), tilted down by `tilt` and turned by `yaw` (rad). roll 0: the
    fingers open sideways, pi/2: up and down."""
    a = np.array([-np.sin(yaw) * np.cos(tilt), np.cos(yaw) * np.cos(tilt), -np.sin(tilt)])
    side = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return g.tcp_frame(a, g.rot_about(a, roll) @ side)


@job()
def _find_there(m, d, variant, home, seed, side, packed, seconds, held, max_load, stay):
    """Mover.find, in another process or on another computer. Returns (the plan, why the tries failed)."""
    global _last
    if _last is None or _last[0] is not m:
        _last = m, Mover(Controller(m, d), wd.Machine(m, d), variant)
    mv, st = _last[1], {}
    mv.d = mv.ctrl.d = mv.machine.d = d
    mv.home, mv.rng = home, np.random.default_rng(seed)
    return mv._find(side, pickle.loads(packed), seconds, 1, held, max_load, st, stay), st


_last = None
