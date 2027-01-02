"""Does the robot touch itself? Watched in every chore, because Controller._advance calls this at every step.

    ctrl.self_check.touched      # {(link, link): {...}}: two parts of the robot that touched, when, for how long, how hard. Any entry fails a run
    ctrl.self_check.refused      # arm targets that would have brought two parts too close
    ctrl.self_check.pressed      # what else the robot's links, and what it holds, pressed on. Only reported: a chore decides what is allowed

**Touching.** At every physics step, all contact between two parts of the real (simulated) robot, except the two fingers of one hand on each other,
and what WRISTS below adds. Exceptions need a name and a reason: see ALLOWED.

**Too close.** Every LOOK seconds, if an arm was told something new: where the commanded joints would put the robot's parts. Targets that leave less than
GUARD between two parts, and less than there was, are refused.

$HOMEBOT_SELF_CHECK says what happens then:

    record   (default)  both are only noted, and the run goes on. For finding out more about a failure, too
    stop     the first touch ends the run: TouchedItself is raised, at every later step again. failures.py gets the reason and the motion
    refuse   like stop, and targets that are too close raise TooClose instead of being sent: the arms hold their last good ones, the base stops
    off      nothing is looked at

**For a chore's script:** judge(row) takes a result, and fails it if the robot touched itself since the last judge(). It also notes why a row failed
in the common form of failures.py.

A chore's log: with $HOMEBOT_CONTACT_LOG=FILE every controller that moved a robot adds one line of JSON to FILE when the program ends.
"""

from __future__ import annotations

import atexit
import json
import multiprocessing
import os
import sys
from multiprocessing import util

import mujoco
import numpy as np

import failures

GUARD = 0.004  # m kept between two parts of the robot, as homebot.robot.SELF_GUARD
LOOK = 0.02  # s between looks at the commanded pose
SEE = 0.03  # m up to which distances are worked out; further apart reads as this
OTHER_EVERY = 5  # physics steps between looks at what else is touched
ALLOWED: dict[frozenset, str] = {  # {frozenset((link, link)): why}: pairs that may touch
    frozenset((f"link_r7{f}", "used_rags")): "the right hand lifts the rag tub off the robot's tray by its handle" for f in "rl"}
# The model leaves the gripper's base and the wrist's housing (links 4 and 6) out of collision, because their simplified shapes overlap where the real
# parts don't. The detailed meshes do cross when the wrist is bent and turned towards one corner: bend - turn of 105 degrees or more, with the bend 30
# or more (checked every 15 degrees; nothing crosses elsewhere). So that pair goes by its two angles.
WRISTS = {"r": -1, "l": 1}  # side: which way joint 5 bends towards the housing
WRIST_BEND, WRIST_TOUCH, WRIST_GUARD = np.radians(25), np.radians(103), np.radians(98)


class TooClose(RuntimeError):
    """Arm targets that would bring two parts of the robot too close to each other."""


class TouchedItself(RuntimeError):
    """Two parts of the robot touched: the run has failed, and there is no point in going on."""


def hides_wrist(m) -> bool:
    """Whether the model leaves the gripper's base and the wrist's housing out of collision, so that WRISTS has to stand in for it."""
    a, b = m.body("link_r4").id, m.body("link_r6").id
    return any({int(x) >> 16, int(x) & 0xFFFF} == {a, b} for x in m.exclude_signature)


def wrist_angle(bend, turn) -> float:
    """How far a wrist is towards the corner where its gripper meets the housing (rad); 0 where it can't."""
    return bend - turn if bend > WRIST_BEND else 0.0


class SelfCheck:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.mode = os.environ.get("HOMEBOT_SELF_CHECK", "record")
        if self.mode not in ("record", "stop", "refuse", "off"):
            raise ValueError(f"HOMEBOT_SELF_CHECK={self.mode!r}: record, stop, refuse or off")
        self.step = None  # what the chore is doing, if it says so: goes with a failure
        self.over = None
        self.touched, self.refused, self.pressed = {}, [], {}
        self.steps, self.looked, self.floor, self.good = 0, -1.0, None, None
        self._seen = {}  # key -> the last step it was noted in
        self.scratch = None
        m = ctrl.m
        self.stock = not ctrl.pitch_arm and hides_wrist(m)  # WRISTS is measured on the stock arm
        self.mine = self._robot(m)
        self.part = [m.body(b).name for b in range(m.nbody)]
        self.hand = {m.body(f"link_{s}7{f}").id: s for s in "rl" for f in "rl"}
        self.fingers = [m.jnt_qposadr[m.joint(f"joint_{s}7{f}").id] for s in "rl" for f in "rl"]
        self.grips = [m.actuator(f"{s}_gripper").id for s in "rl"]
        self.arms = [a for s in "rl" for a in ctrl.aids[s]]
        self.joints = [q for s in "rl" for q in ctrl.qadr[s]]
        self.wheels = ctrl._wheels[0] if ctrl._wheels else []
        self._pairs(m)

    @staticmethod
    def _robot(m):
        """Which bodies are the robot: a yes or no for each."""
        root, mine = m.body("base_link").id, np.zeros(m.nbody, bool)
        for b in range(1, m.nbody):  # parents come first
            mine[b] = b == root or mine[m.body_parentid[b]]
        return mine

    def _pairs(self, m):
        """The pairs of shapes that the simulation lets collide, one of each on two parts of the robot."""
        skip = {(int(x) >> 16, int(x) & 0xFFFF) for x in m.exclude_signature}
        geoms = [g for g in range(m.ngeom) if self.mine[m.geom_bodyid[g]] and (m.geom_contype[g] or m.geom_conaffinity[g])]
        weld, above = m.body_weldid, lambda b: m.body_weldid[m.body_parentid[m.body_weldid[b]]]
        out = []
        for i, a in enumerate(geoms):
            for b in geoms[i + 1:]:
                p, q = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
                if weld[p] == weld[q] or above(p) == weld[q] or above(q) == weld[p] or (min(p, q), max(p, q)) in skip or (max(p, q), min(p, q)) in skip:
                    continue
                if not (m.geom_contype[a] & m.geom_conaffinity[b] or m.geom_contype[b] & m.geom_conaffinity[a]):
                    continue
                if p in self.hand and self.hand[p] == self.hand.get(q) or frozenset((self.part[p], self.part[q])) in ALLOWED:
                    continue
                out.append((a, b))
        self.a, self.b = np.array(out).T
        self.reach = m.geom_rbound[self.a] + m.geom_rbound[self.b]

    # ---- too close
    def gap(self, d):
        """(m between the two parts of the robot that are nearest to each other, which two), for the joints in d. d must be scratch data."""
        m = self.ctrl.m
        mujoco.mj_kinematics(m, d)
        best, who = SEE, None
        apart = np.linalg.norm(d.geom_xpos[self.a] - d.geom_xpos[self.b], axis=1) - self.reach
        for k in np.argsort(apart):
            if apart[k] >= best:
                break
            dist = mujoco.mj_geomDistance(m, d, int(self.a[k]), int(self.b[k]), best, None)
            if dist < best:
                best, who = dist, (self.part[m.geom_bodyid[self.a[k]]], self.part[m.geom_bodyid[self.b[k]]])
        return best, who

    def wrist(self, q):
        """(the largest wrist_angle, its side), for joint positions q."""
        if not self.stock:
            return 0.0, None
        adr = self.ctrl.qadr
        return max((wrist_angle(WRISTS[s] * q[adr[s][4]], q[adr[s][5]]), s) for s in "rl")

    def before(self):
        """Before a step: look at what the arms are told."""
        d = self.ctrl.d
        if self.mode == "off" or 0 <= d.time - self.looked < LOOK:
            return
        told = d.ctrl[self.arms + self.grips].copy()
        if self.good is not None and d.time >= self.looked and np.abs(told - self.good).max() < 1e-5:
            return
        self.looked = float(d.time)
        if self.scratch is None:
            self.scratch = mujoco.MjData(self.ctrl.m)
        s = self.scratch
        s.qpos[:] = d.qpos
        s.qpos[self.joints] = told[:12]
        wide = np.maximum(np.abs(d.qpos[self.fingers]), np.repeat(told[12:], 2))  # fingers told to open will get there
        s.qpos[self.fingers] = np.where(np.arange(4) % 2 == 0, 1, -1) * wide  # the right finger's joint counts up, the left one's down
        gap, who = self.gap(s)
        bend, side = self.wrist(s.qpos)
        if self.floor is None:  # a pose that starts too close may be left, but not made worse
            self.floor = (min(gap, GUARD), max(bend, WRIST_GUARD))
        close = gap < self.floor[0] - 0.0005
        bent = bend > self.floor[1] + 0.01
        if close or bent:
            what = dict(at_s=round(float(d.time), 2), between=list(who) if close else [f"link_{side}4", f"link_{side}6"],
                        gap_mm=round(1000 * gap, 1) if close else None, wrist_deg=round(float(np.degrees(bend))) if bent else None)
            if not self.refused or self.refused[-1]["between"] != what["between"] or d.time - self.refused[-1]["last_s"] > 0.5:
                self.refused.append({**what, "last_s": what["at_s"]})
            else:  # the same approach, going on: keep its worst
                r = self.refused[-1]
                r["last_s"] = what["at_s"]
                for k, worse in (("gap_mm", min), ("wrist_deg", max)):
                    if what[k] is not None:
                        r[k] = what[k] if r[k] is None else worse(r[k], what[k])
            if self.mode == "refuse":
                if self.good is not None:
                    d.ctrl[self.arms + self.grips] = self.good
                d.ctrl[self.wheels] = 0.0
                raise TooClose(f"{' and '.join(what['between'])} would be " + (f"{1000 * gap:.1f} mm apart" if close else f"against each other, wrist at {what['wrist_deg']} degrees"))
        else:
            self.floor = (max(self.floor[0], min(gap, GUARD)), min(self.floor[1], max(bend, WRIST_GUARD)))
        self.good = told

    # ---- touching
    def after(self, m, d):
        """After a step, with the real robot's model and data: what touched."""
        if self.mode == "off":
            return
        if self.over:
            raise TouchedItself(self.over)
        self._look(m, d)
        if self.mode == "record":
            return
        if self.touched:
            (a, b), e = next(iter(self.touched.items()))
            self.over = f"{a} and {b} touched at {e['first_s']} s"
            _since.clear()  # noted here, not again by judge()
            failures.note("no_self_contact", self.step, (a, b), at_s=e["first_s"], peak_n=e["peak_n"])
            raise TouchedItself(self.over)

    def _look(self, m, d):
        if not self.steps and os.environ.get("HOMEBOT_CONTACT_LOG"):  # only controllers that move something; many just work out joint angles
            _keep(self.touched, self.refused, self.pressed)
        self.steps += 1
        if self.steps % 10 == 1:
            angle, s = self.wrist(d.qpos)
            if angle > WRIST_TOUCH:
                self._touch((f"link_{s}4", f"link_{s}6"), d.time, 0.0, 10 * m.opt.timestep, wrist_deg=round(float(np.degrees(angle))))
        n = d.ncon
        if not n:
            return
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        real = (g1 >= 0) & (g2 >= 0) & (d.contact.dist[:n] <= 0)  # cloth has no geom
        b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
        r1, r2 = self.mine[b1] & real, self.mine[b2] & real
        for i in np.flatnonzero(r1 & r2):
            p, q = int(b1[i]), int(b2[i])
            if p in self.hand and self.hand[p] == self.hand.get(q):
                continue
            key = tuple(sorted((self.part[p], self.part[q])))
            if frozenset(key) not in ALLOWED:
                self._touch(key, d.time, self._force(m, d, i), m.opt.timestep)
        if self.steps % OTHER_EVERY:
            return
        held = {}
        for i in np.flatnonzero(r1 ^ r2):
            me, it = (int(b1[i]), int(b2[i])) if r1[i] else (int(b2[i]), int(b1[i]))
            if me in self.hand:
                held.setdefault(int(m.body_rootid[it]), set()).add(me)
            self._note(self.pressed, (self.part[me], self.part[it] or "room"), d.time, self._force(m, d, i), OTHER_EVERY * m.opt.timestep)
        for root, by in held.items():  # what both fingers of a hand are on, and can be carried, is held
            free = m.body_jntnum[root] and m.jnt_type[m.body_jntadr[root]] == mujoco.mjtJoint.mjJNT_FREE
            if free and len({self.hand[f] for f in by}) < len(by):
                x1, x2 = m.body_rootid[b1] == root, m.body_rootid[b2] == root
                for i in np.flatnonzero((x1 ^ x2) & real & ~r1 & ~r2):
                    it = int(b2[i] if x1[i] else b1[i])
                    self._note(self.pressed, (f"held {self.part[root]}", self.part[it] or "room"), d.time, self._force(m, d, i), OTHER_EVERY * m.opt.timestep)

    def _touch(self, key, t, force, dt, **more):
        self._note(self.touched, key, t, force, dt, **more)
        e = _since.setdefault(key, dict(at_s=round(float(t), 2), peak_n=0.0))
        e["peak_n"] = max(e["peak_n"], round(force, 1))

    @staticmethod
    def _force(m, d, i):
        f = np.zeros(6)
        mujoco.mj_contactForce(m, d, int(i), f)
        return abs(float(f[0]))

    def _note(self, where, key, t, force, dt, **more):
        t = round(float(t), 2)
        e = where.setdefault(key, dict(first_s=t, last_s=t, contact_s=0.0, peak_n=0.0, peak_s=t, **more))
        if self._seen.get(key) != self.steps:  # several points of one contact count once
            self._seen[key] = self.steps
            e["contact_s"] = round(e["contact_s"] + dt, 4)
        e["last_s"] = t
        if force > e["peak_n"]:
            e["peak_n"], e["peak_s"] = round(force, 1), t
        for k, v in more.items():
            e[k] = max(e[k], v)

    def summary(self) -> dict:
        return _summary(self.touched, self.refused, self.pressed)


_since = {}  # what touched since the last judge(), in this process


def judge(row: dict, key: str = "ok", step: str | None = None, parts=()) -> dict:
    """Fail a chore's result if the robot touched itself on the way to it: sets row[key] and row["touched_itself"]. Also notes any failure.
    Call it once for every result, also for those that failed: what touched counts for the first one after it."""
    got = [dict(between=list(k), **v) for k, v in _since.items()]
    _since.clear()
    if got:
        failures.note("no_self_contact", step or row.get("stage"), got[0]["between"], at_s=got[0]["at_s"], peak_n=got[0]["peak_n"], with_=list(parts))
        row["touched_itself"], row[key] = got, False
    elif not row.get(key):
        failures.note(str(row.get("stage") or row.get("why") or "failed").split(":")[0], step or row.get("stage"), parts)
    return row


def _summary(touched, refused, pressed) -> dict:
    rows = lambda x: [dict(between=list(k), **v) for k, v in sorted(x.items(), key=lambda kv: -kv[1]["peak_n"])]
    return dict(ok=not touched, touched=rows(touched), refused=refused, pressed=rows(pressed))


_moved = []  # what each controller that moved a robot has noted, for $HOMEBOT_CONTACT_LOG
_pid = None


def _keep(*got):
    global _pid
    if _pid != os.getpid():  # the first one in this process. One that was forked starts with its parent's list
        _moved.clear()
        _pid = os.getpid()
        if multiprocessing.parent_process() is None:
            atexit.register(_log)
        else:  # workers of a pool end without atexit
            util.Finalize(None, _log, exitpriority=1)
    _moved.append(got)


def _log():
    if _pid != os.getpid():
        return
    with open(os.environ["HOMEBOT_CONTACT_LOG"], "a") as out:
        for got in _moved:
            out.write(json.dumps(dict(program=" ".join([os.path.basename(sys.argv[0]), *sys.argv[1:]]), **_summary(*got)), default=float) + "\n")
