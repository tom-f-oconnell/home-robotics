"""What the robot believes, kept apart from what is so.

The scripts for the chores read positions from a MuJoCo model and data. With `Belief`, the ones they get
are a copy that holds only what the robot thinks: its base where its wheels say it is, the furniture where
its map says it is, and a dish in its hand where the hand thinks it is. The real simulation runs behind it.
Plans made from the copy then miss as a real robot's would, until a look with a camera (robot/vision/
landmarks.py) corrects the copy.

    b = Belief(m, d, seed=0)
    ctrl = Controller(b.bm, b.bd)      # steps the real one, see Controller.step
    b.off()                            # how wrong it is now: x, y (m) and turn (rad). For scoring only

Still passed on as it is: the arms' joints (a real robot measures them), which finger touches what, how
far door, drawer and racks have moved, and where a dish slides or falls that isn't in the hand. A dish that touches the
dishwasher and isn't in the hand is where it is relative to the racks, as if the robot had looked at it there: with only the hand's
word for it, dishes stood some mm inside the racks' wires on the robot's map, and it found no room for the next ones.
"""

from __future__ import annotations

import copy
import os
import weakref
from dataclasses import dataclass

import mujoco
import numpy as np

_BY_DATA: "weakref.WeakValueDictionary[int, Belief]" = weakref.WeakValueDictionary()
_BY_MODEL: "weakref.WeakValueDictionary[int, Belief]" = weakref.WeakValueDictionary()


def of(d) -> "Belief | None":
    """The Belief whose copy `d` (data or model) is, if any."""
    return _BY_DATA.get(id(d)) or _BY_MODEL.get(id(d))


def compose(a, b):
    """Level poses (x, y, turn): first b, then a."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


def inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


def move(a, p, R=None):
    """A point, and a rotation, moved by the level pose a."""
    c, s = np.cos(a[2]), np.sin(a[2])
    Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    q = Z @ np.asarray(p) + [a[0], a[1], 0]
    return q if R is None else (q, Z @ R)


def kinematics(m, d):
    """mj_kinematics for everything. With `sleep` on, MuJoCo leaves out what sleeps and what never moves."""
    bit, was = int(mujoco.mjtEnableBit.mjENBL_SLEEP), m.opt.enableflags
    m.opt.enableflags = was & ~bit
    mujoco.mj_kinematics(m, d)
    m.opt.enableflags = was


@dataclass
class Wheels:
    """How wrong the wheels are about the way driven. Assumptions, for a small indoor base whose wheel size
    and track have been calibrated; nothing here was measured on a real AhaRobot."""
    scale: float = 0.01  # share of the way, 1 sigma, drawn once per run and axis
    turn: float = 0.01  # share of the angle turned, 1 sigma, once per run
    slip: float = 0.005  # m after 1 m, 1 sigma, grows with the root of the way (floor joints, slip)
    slip_turn: float = np.radians(0.4)  # rad after 1 m, the same way
    pivot: float = np.radians(0.5)  # rad after a turn of 1 rad, grows with the root of the angle
    start: tuple = (0.02, 0.02, np.radians(1.5))  # where it thinks it starts: m, m, rad, 1 sigma


class Belief:
    BASE = ("base_x", "base_y", "base_yaw")

    def __init__(self, m, d, wheels: Wheels | None = None, seed=0, perfect=False):
        self.m, self.d, self.w = m, d, wheels or Wheels()
        self.bm, self.bd = copy.copy(m), None
        self.bd = mujoco.MjData(self.bm)
        self.rng = np.random.default_rng(7700 + seed)
        k = self.k = 0.0 if perfect else 1.0
        self.scale = 1 + k * self.w.scale * self.rng.standard_normal(2)
        self.turn = 1 + k * self.w.turn * self.rng.standard_normal()
        self.base = [int(m.joint(j).qposadr[0]) for j in self.BASE]
        self.vel = [m.actuator(j).id for j in self.BASE]
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.bodies = [int(m.jnt_bodyid[j]) for j in free]
        self.adr = np.array([int(m.jnt_qposadr[j]) for j in free], int)
        self.err = np.zeros((len(free), 3))  # believed place of a loose thing = this, applied to the real one
        self.nth = {b: k for k, b in enumerate(self.bodies)}
        self.fingers = {s: [m.body(f"link_{s}7{e}").id for e in "lr"] for s in "rl"}
        self.held = {}  # nth -> side
        self.rack = next((b for b in range(m.nbody) if m.body(b).name == "dishwasher"), None)
        self.stands = set()  # nth of what stands or lies in the dishwasher
        self.last = d.qpos[self.base].copy()
        self.at = self.last + k * np.array(self.w.start) * self.rng.standard_normal(3)
        self.unsure = np.array(self.w.start, float)  # its own idea of how far off it may be, 1 sigma
        self.since = 0.0  # m driven, and turned as if on a circle of 1 m, since it last made sure
        self.driven = 0.0  # m, in all
        self.mounts, self.learned = {}, {}  # per camera: how wrong it is about where that sits, and what it has worked out about it
        self.hang = {}  # side -> f(arm's six joints) -> m the hand hangs because its mount gives; from vision/arm_calibration.py
        self._arm, self._hung, self._hung_at = {}, {}, {}
        self.seed = seed
        self.eyes = None  # called on arrival by grasping.drive_base: eyes(ctrl), see vision/landmarks.py
        self.looking = False
        self.looks = []  # corrections made, for the log
        _BY_DATA[id(self.bd)] = self
        _BY_MODEL[id(self.bm)] = self
        self.bd.ctrl[:] = d.ctrl
        self.bd.qfrc_applied[:] = d.qfrc_applied
        self.bd.xfrc_applied[:] = d.xfrc_applied
        self.pushed = d.qfrc_applied.copy(), d.xfrc_applied.copy()  # as both sides last had them
        if os.environ.get("HOMEBOT_ARM") and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "joint_r1") >= 0:
            from vision import arm_calibration  # what the robot has found out about its arms

            arm_calibration.use(arm_calibration.load(os.environ["HOMEBOT_ARM"]), self)
        self.refresh()

    # ------------------------------------------------------------------ the robot's own place
    @property
    def E(self):
        """Believed base pose = E applied to the real one."""
        return compose(self.at, inverse(self.d.qpos[self.base]))

    def off(self):
        """How far the believed base is from the real one: x, y (m), turn (rad)."""
        e = self.at - self.d.qpos[self.base]
        e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
        return e

    def mount(self, name, pos, rot):
        """How wrong the robot is about where this camera sits (m and rad, 1 sigma each): one error per run, whoever looks."""
        if name not in self.mounts:
            rng = np.random.default_rng([8800 + self.seed, *name.encode()])
            self.mounts[name] = pos * rng.standard_normal(3), rot * rng.standard_normal(3)
        return self.mounts[name]

    def set_base(self, x, y, turn, why=""):
        """The robot has worked out where it stands."""
        before = self.off()
        self.at = np.array([x, y, self.at[2] + (turn - self.at[2] + np.pi) % (2 * np.pi) - np.pi])
        self.unsure, self.since = np.array([0.003, 0.003, np.radians(0.25)]), 0.0
        self.looks.append((why, round(float(self.d.time), 1), before, self.off()))
        self.refresh()

    def _roll(self):
        now = self.d.qpos[self.base]
        step = compose(inverse(self.last), now)
        way, ang = float(np.hypot(step[0], step[1])), abs(float(step[2]))
        if way < 1e-9 and ang < 1e-9:
            return
        self.last = now.copy()
        step[:2] *= self.scale
        step[2] *= self.turn
        n = self.rng.standard_normal(3) * self.k
        r = np.sqrt(way)
        step += [n[0] * self.w.slip * r, n[1] * self.w.slip * r,
                 n[2] * np.hypot(self.w.slip_turn * r, self.w.pivot * np.sqrt(ang))]
        self.since += way + ang
        self.driven += way
        w, u = self.w, self.unsure
        grow = np.hypot(w.scale * 2 * way, w.slip * r) * np.hypot(way, 1e-9) + u[2] * way
        self.unsure = u + [grow, grow, (w.slip_turn * way + w.pivot * ang) * 1.0]
        self.at = compose(self.at, step)

    # ------------------------------------------------------------------ stepping
    def step(self, last=True):
        """One step of the real simulation, with the motor commands given to the copy."""
        m, d, bm, bd = self.m, self.d, self.bm, self.bd
        m.actuator_ctrlrange[:] = bm.actuator_ctrlrange
        m.actuator_forcerange[:] = bm.actuator_forcerange
        m.opt.enableflags = bm.opt.enableflags
        d.ctrl[:] = bd.ctrl
        # the wheels drive along the robot's own axes, so an error in its heading turns the way it goes
        a = -self.E[2]
        c, s = np.cos(a), np.sin(a)
        vx, vy = bd.ctrl[self.vel[0]], bd.ctrl[self.vel[1]]
        d.ctrl[self.vel[0]], d.ctrl[self.vel[1]] = c * vx - s * vy, s * vx + c * vy
        for s_ in self.hang:  # the lift makes up for what the hand hangs
            d.ctrl[self._arms(s_)[1]] -= self._hangs(s_)
        self._push()
        mujoco.mj_step(m, d)
        self._roll()
        if last:
            self.refresh()
        else:
            self._places()

    def _arms(self, s):
        """(where the six joints of the arm on side s are in qpos, the number of its lift's motor)"""
        if s not in self._arm:
            m = self.m
            self._arm[s] = np.array([m.joint(f"joint_{s}{k}").qposadr[0] for k in range(1, 7)]), m.actuator(f"{s}1").id
        return self._arm[s]

    def _hangs(self, s):
        """m the hand on side s is higher than its lift and joints say. Worked out again when the arm has moved by half a degree."""
        q = self.d.qpos[self._arms(s)[0]]
        if s not in self._hung or np.abs(q - self._hung_at[s]).max() > 0.01:
            self._hung[s], self._hung_at[s] = self.hang[s](q), q.copy()
        return self._hung[s]

    def _push(self):
        """Hand on the outside forces a script changed on the copy. All others stay as the real
        simulation has them, so a thing in the scene that pushes itself (a cat, a dragged lid) can
        write its force to the real data alone."""
        for real, own, was in ((self.d.qfrc_applied, self.bd.qfrc_applied, self.pushed[0]),
                               (self.d.xfrc_applied, self.bd.xfrc_applied, self.pushed[1])):
            new = own != was
            real[new] = own[new]
            was[:] = own

    def refresh(self):
        """Bring the whole copy up to date, contacts and forces too."""
        self._push()
        ctrl = self.bd.ctrl.copy()
        mujoco.mj_copyData(self.bd, self.bm, self.d)
        self.bd.ctrl[:] = ctrl
        self.pushed[0][:], self.pushed[1][:] = self.bd.qfrc_applied, self.bd.xfrc_applied
        self._grips()
        self._places()

    def _grips(self):
        touch = {}
        d, m = self.d, self.m
        if d.ncon:
            pairs = m.geom_bodyid[d.contact.geom[: d.ncon]]
            for s, two in self.fingers.items():
                for f, b in enumerate(two):
                    for k in (0, 1):
                        for o in np.unique(pairs[pairs[:, k] == b, 1 - k]):
                            root = int(m.body_rootid[o])
                            if root in self.nth:
                                touch.setdefault(self.nth[root], set()).add((s, f))
        E = self.E
        for k in list(self.held):
            self.err[k] = E  # what was let go stays where the hand thought it left it
        self.held = {k: s for k, t in touch.items() for s in "rl" if {(s, 0), (s, 1)} <= t}
        self.stands -= set(self.held)
        if self.rack is not None:
            if d.ncon:
                root = m.body_rootid[pairs]
                for k in (0, 1):
                    for o in np.unique(root[root[:, k] == self.rack, 1 - k]):
                        if int(o) in self.nth and self.nth[int(o)] not in self.held:
                            self.stands.add(self.nth[int(o)])
            for k in self.stands:
                self.err[k] = self._shifted(self.rack)

    def _shifted(self, b):
        """Believed place of a piece of furniture that stands on the floor = this, applied to the real one."""
        def at(m):
            w, _, _, z = m.body_quat[b]
            return np.r_[m.body_pos[b][:2], 2 * np.arctan2(z, w)]
        return compose(at(self.bm), inverse(at(self.m)))

    def _places(self):
        d, bd = self.d, self.bd
        bd.qpos[:] = d.qpos
        bd.qvel[:] = d.qvel
        bd.time = d.time
        bd.qpos[self.base] = self.at
        for s_ in self.hang:
            bd.qpos[self._arms(s_)[0][0]] += self._hangs(s_)
        if len(self.adr):
            e = self.err.copy()
            if self.held:
                e[list(self.held)] = self.E
            c, s = np.cos(e[:, 2]), np.sin(e[:, 2])
            x, y = d.qpos[self.adr], d.qpos[self.adr + 1]
            bd.qpos[self.adr] = e[:, 0] + c * x - s * y
            bd.qpos[self.adr + 1] = e[:, 1] + s * x + c * y
            ch, sh = np.cos(e[:, 2] / 2), np.sin(e[:, 2] / 2)
            w, i, j, k = (d.qpos[self.adr + n] for n in (3, 4, 5, 6))
            for n, v in zip((3, 4, 5, 6), (ch * w - sh * k, ch * i - sh * j, ch * j + sh * i, ch * k + sh * w)):
                bd.qpos[self.adr + n] = v
        kinematics(self.bm, bd)
        mujoco.mj_comPos(self.bm, bd)
        mujoco.mj_camlight(self.bm, bd)

    def take(self):
        """Set the real scene to what a script has just written into the copy: door, racks, loose things and
        friction, but not the robot's place. For setting up."""
        m, d, bm, bd = self.m, self.d, self.bm, self.bd
        m.geom_condim[:], m.geom_friction[:] = bm.geom_condim, bm.geom_friction
        m.opt.sleep_tolerance = bm.opt.sleep_tolerance
        q = bd.qpos.copy()
        q[self.base] = d.qpos[self.base]
        for s_ in self.hang:
            q[self._arms(s_)[0][0]] -= self._hangs(s_)
        t = np.zeros(4)
        for k, r in enumerate(self.adr):
            e = inverse(self.err[k])
            q[r:r + 3] = move(e, bd.qpos[r:r + 3])
            mujoco.mju_mulQuat(t, np.array([np.cos(e[2] / 2), 0, 0, np.sin(e[2] / 2)]), bd.qpos[r + 3:r + 7].copy())
            q[r + 3:r + 7] = t
        d.qpos[:], d.qvel[:] = q, bd.qvel
        kinematics(m, d)
        mujoco.mj_forward(m, d)
        self.refresh()

    # ------------------------------------------------------------------ things
    def shift_real(self, body, dx, dy, turn, along=()):
        """Move a piece of furniture for real, turned about its own origin, and the loose things `along` with
        it; the robot isn't told. For setting up a scene."""
        m, d = self.m, self.d
        b = m.body(body).id
        o = d.xpos[b].copy()  # the body it hangs on, if any, isn't turned itself
        a = compose((o[0] + dx, o[1] + dy, turn), inverse((o[0], o[1], 0)))
        q = np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)])
        m.body_pos[b] += [dx, dy, 0]
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, m.body_quat[b])
        m.body_quat[b] = out
        for n in along:
            k = self.nth[m.body(n).id]
            r = self.adr[k]
            d.qpos[r:r + 3] = move(a, d.qpos[r:r + 3])
            mujoco.mju_mulQuat(out, q, d.qpos[r + 3:r + 7].copy())
            d.qpos[r + 3:r + 7] = out
            self.err[k] = inverse(a)  # the robot still has it where it was
        kinematics(m, d)
        mujoco.mj_forward(m, d)
        self.refresh()
        return a

    def believe(self, body, dx, dy, turn, along=()):
        """The robot has worked out that a piece of furniture, or a loose thing, is this far from where it had it, and with it
        the loose things `along`. Turned about its own origin, as in shift_real."""
        b = self.bm.body(body).id
        o = self.bd.xpos[b].copy()
        a = compose((o[0] + dx, o[1] + dy, turn), inverse((o[0], o[1], 0)))
        if b in self.nth:
            along = (*along, body)
        else:
            self.bm.body_pos[b] += [dx, dy, 0]
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)]), self.bm.body_quat[b].copy())
            self.bm.body_quat[b] = out
        for n in along:
            k = self.nth[self.m.body(n).id]
            self.err[k] = compose(a, self.err[k])
        self._places()

    def off_body(self, body):
        """How far a piece of furniture is from where the robot has it: x, y (m), turn (rad). For scoring."""
        b = self.m.body(body).id
        A, B = self.d.xmat[b].reshape(3, 3), self.bd.xmat[b].reshape(3, 3)
        R = B @ A.T
        return np.r_[(self.bd.xpos[b] - self.d.xpos[b])[:2], np.arctan2(R[1, 0], R[0, 0])]

    def summary(self):
        """What the looks round did, for a run's log."""
        log = [l for l in self.eyes.log if "at" in l]
        d = {k: np.array([np.hypot(*l[k][:2]) for l in log] or [0]) for k in ("before", "after")}
        return dict(looks=len(log), unsure=sum(not l["sure"] for l in log), looked_round=sum(l.get("pictures", 1) > 3 for l in log),
                    worst=sorted(log, key=lambda l: -np.hypot(*l["after"][:2]))[:3], driven_m=round(self.driven, 1)) | {
            f"off_mm_{k}_median_max": [round(float(v), 1) for v in (np.median(e), e.max())] for k, e in d.items()}

    def miss(self, body):
        """How far beside the thing the robot's hand would come if it reached for it from here: x, y (m), turn."""
        b = self.m.body(body).id
        e = self.off_body(body)
        q = move(self.E, self.d.xpos[b]) - self.bd.xpos[b]
        return np.r_[-q[:2], e[2] - self.off()[2]]
