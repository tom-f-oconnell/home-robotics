"""Start the dishwasher, and open it again for unloading, with real finger contact.

    start(mover):   racks in, a pod from the bucket into the cup, lid shut, door shut, button twice
    reopen(mover):  door open, racks out

Each step looks at the result and is tried again if it failed. By default positions come from the
simulator; with a sight.Sight (see sight.by_camera) the robot has to find everything with its cameras.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np
from motions import TORQUE_SHARE, Mover, Option, Way, X, Y, Z, along, g, hand, scene, variants, wd

SHUT_TIME = 3.0  # s from the second press on a top-edge button to the door being shut
PRESS_SPEED = 0.015  # m/s, by camera: slow enough to stop when the button does
PRESS_GAP = 0.6  # s between the two presses of the start button
NO_POD = "no pod lies in a way it can be grasped"
POD_TRIES = 8  # a miss in the bucket costs only time: stir and try again
POD_GRIP = 5.0  # N, shared by the two fingers, to hold a pod with; a real one bursts when squeezed hard
CLOSE_FORCE = 20.0  # N the gripper may use until both fingers touch it, to shove neighbours aside
FINGER_X = variants.FINGER_X  # m from the TCP to the middle of the fingers' width, along its x
RACK_SPEED = 0.10  # m/s
RACK_FORCE = wd.RACK_FRICTION + 40.0 * RACK_SPEED + 1.0  # N to move a rack: friction, damping, and a little
PUSH_LOAD = 0.92  # share of the joints' torque that racks and door may take; their forces already have something to spare
UPRIGHT = np.radians(22)  # door angle from which it is pushed shut from in front
FLAT = 0.05  # rad short of flat that counts as open; the lower rack's weight does the rest
TILTS = np.radians([0, 15, 30, 45])
FLIP = np.diag([-1.0, -1.0, 1.0])  # the same grip with the hand rolled half a turn


@dataclass
class Step:
    name: str
    ok: bool
    tries: int = 1
    notes: list = field(default_factory=list)
    sim_s: float = 0.0


def let_sleep(m):
    """Don't simulate things at rest that nobody touches (40 pods, dishes): up to 100 times quicker."""
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)


def run_awake(ctrl, seconds):
    """Go on with everything simulated. Sleep freezes what is nearly still, which a dish that has only just
    begun to tip is too, so look at the result only after this."""
    opt, bit = ctrl.m.opt, int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    before = opt.enableflags
    opt.enableflags = before & ~bit
    try:
        ctrl.run(seconds)
    finally:  # also when ctrl.safety ends the chore here
        opt.enableflags = before


def for_robot(ctrl, variant: str, **kw) -> Cycle:
    """A Cycle for a Controller another task already has, in a scene built with scene.WORKING = True."""
    from planning import ArmPlanner

    if ctrl.planner is None:
        ctrl.planner = ArmPlanner(ctrl)
    let_sleep(ctrl.m)
    return Cycle(Mover(ctrl, wd.Machine(ctrl.m, ctrl.d).attach(ctrl), variant), **kw)


# the upper half of a pod is often free where the lower half isn't
HIGHER = ((0.009, 0), (0.009, 0.007), (0.009, -0.007))


class Cycle:
    def __init__(self, mover: Mover, side: str = "r", tries: int = 3, plan_seconds: float = 25.0, sight=None):
        self.mv, self.side, self.tries, self.plan_seconds = mover, side, tries, plan_seconds
        self.m, self.d, self.machine, self.ctrl = mover.m, mover.d, mover.machine, mover.ctrl
        self.shape, self.tip = wd.shape(), g.tip_past(mover.m, side)
        self.steps: list[Step] = []
        self.pod_force = 0.0  # largest squeeze on a pod (N)
        self.pod_peak = 0.0  # and while closing on one
        self.held = None
        self.sight = sight  # None: told by the simulator

    # ------------------------------------------------------------------------- frame work
    def step(self, name, fn, *args) -> bool:
        st = Step(name, False)
        t0 = self.d.time
        for k in range(POD_TRIES if name == "pod into cup" else self.tries):
            st.tries = k + 1
            w0 = time.time()
            why = fn(*args)
            st.ok = why is None
            self.mv.say(f"{name}: {'done' if st.ok else why} (try {k + 1}, {time.time() - w0:.0f} s)")
            if st.ok:
                break
            st.notes.append(why)
        run_awake(self.ctrl, 0.5)
        st.sim_s = round(self.d.time - t0, 1)
        self.steps.append(st)
        return st.ok

    def _find(self, options, stats, room=False, **kw):
        """room: the options are given in the room's axes, not the dishwasher's. They only differ if the robot has to look for it."""
        kw.setdefault("seconds", self.plan_seconds)
        if self.sight and not room:
            options = [self.sight.option(o) for o in options]
        return self.mv.find(self.side, options, stats=stats, **kw)

    @staticmethod
    def _why(what, stats):
        top = sorted(((k, v) for k, v in stats.items() if k != "tries"), key=lambda kv: -kv[1])[:5]
        return f"{what} ({stats.get('tries', 0)} tries: " + ", ".join(f"{k} {v}" for k, v in top) + ")"

    def _until(self, pl, exact, **kw):
        """What stops a push: the simulator's word, or what the hand feels."""
        return self.sight.carry(pl, **kw) if self.sight else exact

    def _look(self):
        if self.sight:
            self.sight.look()

    def _holds(self, body, half):
        """Whether both fingers are on it; without the simulator's word, whether they stopped about its thickness apart."""
        if self.sight:
            return half < self.sight.gap() < 2 * half + 0.01
        return g.holding(self.m, self.d, self.side, body)

    def fist(self):
        g.set_gripper(self.ctrl, self.side, 0.0, 0.6)

    def squeeze(self):
        """Close on something as hard as the gripper can. Its position servo would press on a thin
        bar with only a fraction of its force if told to go to "closed", so aim past that, as
        a real servo with a stiff gain does."""
        s, m = self.side, self.m
        a = m.actuator(g.GRIPPER[s]).id
        m.actuator_ctrlrange[a, 0] = -0.03
        self.ctrl.set(g.GRIPPER[s], 0.0)
        self.ctrl.run(0.6)
        self.ctrl.set(g.GRIPPER[s], -0.02)
        self.ctrl.run(0.3)

    # ------------------------------------------------------------------------------ racks
    def push_rack(self, rack: str):
        """Push a pulled-out rack in with closed fingertips against its front."""
        q0 = self.machine.rack(rack)
        z0 = scene.LOWER_RACK_Z if rack == "lower" else scene.UPPER_RACK_Z
        if scene.DISHWASHER == "real":  # the bar, or the front wall's wires; (x, y, z) in the rack
            spots = [(x, -0.248, 0.131) for x in (0.0, 0.05, -0.05)] + [
                (x, -0.235, z) for x in (0.179, 0.095, -0.09, -0.1735) for z in (0.105, 0.03)] + [
                (-0.205, -0.239, 0.131), (-0.187, -0.239, 0.131), (-0.187, -0.240, 0.079), (0.2, -0.241, 0.079)]
        else:
            spots = [(x, -scene.RACK_HALF, 0.020) for x in (0.12, -0.12, 0.2, -0.2, 0.25, -0.25)]
        opts = []
        for x, front, z in spots:
            for tilt in TILTS:
                for yaw in (0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75):
                    for roll in (0.0, np.pi / 2):
                        R = hand(tilt, yaw, roll)

                        def way(s, R=R, x=x, front=front, z=z):
                            q = q0 * (1 - s)
                            p = np.array([x, scene.RACK_IN_Y + q + front - 0.001, z0 + z])
                            return Way(p - self.tip * R[:, 2], R, {rack: q}, RACK_FORCE * Y)

                        for moves in (True, False):
                            opts.append(Option(along(way, 21), (f"{rack}_rack",), -0.06 * Y, -0.10 * Y, moves))
        self.fist()
        pl = self._find(opts, stats := {}, max_load=PUSH_LOAD)
        if pl is None:
            return self._why("no way to push it", stats)
        self.mv.go_to_start(self.side, pl)
        self.mv.run(self.side, pl, RACK_SPEED, self._until(pl, lambda: self.machine.rack(rack) > -0.002), over=0.03)
        caught = self._caught(rack) if self.machine.rack(rack) < -0.01 else ""
        self.mv.back_off(self.side, pl)
        self._look()
        q = self.machine.rack(rack)
        return None if q > (-0.02 if self.sight else -0.01) else f"stopped {-100 * q:.1f} cm short{caught}"

    def _caught(self, rack) -> str:
        """For the log only, by the simulator's word: what of a rack or its load presses on the dishwasher or the room."""
        m, d, f, out = self.m, self.d, np.zeros(6), {}
        fixed = {"world", "dishwasher", "dw_door_body", "pod_lid", "upper_rack" if rack == "lower" else "lower_rack"}
        loose = {m.body(m.jnt_bodyid[j]).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        in_rack = lambda b: abs(d.body(b).xpos - d.body(f"{rack}_rack").xpos)[:2].max() < scene.RACK_HALF + 0.05  # noqa: E731
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = sorted((m.body(m.geom_bodyid[g]).name for g in c.geom), key=lambda n: n not in fixed)
            if a in fixed and b in loose and in_rack(b):
                mujoco.mj_contactForce(m, d, i, f)
                if f[0] > 1:
                    out[f"{b} on {a}"] = out.get(f"{b} on {a}", 0.0) + f[0]
        return "".join(f", {k} {v:.0f} N" for k, v in sorted(out.items(), key=lambda kv: -kv[1])[:3])

    def pull_rack(self, rack: str):
        """Pull a rack out by its front, driving back."""
        z0 = scene.LOWER_RACK_Z if rack == "lower" else scene.UPPER_RACK_Z
        up, flat = (np.pi / 2, -np.pi / 2), (0.0, np.pi)  # fingers above and below, or left and right
        # where to pinch: x, y, z in the rack, half its thickness, the way the fingers open. The further
        # to the side, the nearer the robot can stand: beside the open door instead of in front of it.
        if scene.DISHWASHER == "real":  # the bar, the rim's wire, the front wall's upright wires
            spots = [(x, -0.2425, 0.131, 0.008, up) for x in (0.0, 0.03, -0.03, 0.055, -0.055)]
            spots += [(x, -0.237, 0.131, 0.003, up) for x in (0.12, 0.15, -0.12, -0.145, -0.2)]
            spots += [(x, -0.233, 0.105, 0.002, flat) for x in (0.179, 0.095, -0.09, -0.1735)]
        else:  # the bar, its end posts, the front ends of the side walls
            spots = [(x, -0.295, 0.045, 0.005, up) for x in (0.0, 0.03, -0.03, 0.05, -0.05)]
            spots += [(x, -0.291, 0.03, 0.005, flat) for x in (0.075, -0.075)]
            spots += [(x, -0.258, 0.058, 0.003, flat) for x in (0.267, -0.267)]
        q0, q1 = self.machine.rack(rack), scene.RACK_OUT_Q
        opts, opening = [], []
        for x, y, z, half, rolls in spots:
            for tilt in np.radians([0, 10, 20, 30, 40]):
                for yaw in (0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75):
                    for roll in rolls:
                        R = hand(tilt, yaw, roll)

                        def way(s, R=R, x=x, y=y, z=z):
                            q = q0 + (q1 - q0) * s
                            return Way(np.array([x, scene.RACK_IN_Y + q + y, z0 + z]), R, {rack: q}, -RACK_FORCE * Y)

                        opts.append(Option(along(way, 21), (f"{rack}_rack",), -0.09 * R[:, 2], -0.10 * R[:, 2], True))
                        opening.append(half + 0.015)
        return self._pull(opts, opening, f"{rack}_rack", RACK_SPEED, lambda: self.machine.rack(rack) < q1 + 0.006,
                          lambda: self.machine.rack(rack) < q1 + 0.03,
                          lambda: f"came out only {-100 * self.machine.rack(rack):.0f} cm", PUSH_LOAD)

    def _pull(self, opts, opening, body, speed, until, good, bad, max_load=TORQUE_SHARE):
        s, mv = self.side, self.mv
        # planned with the fingers as far open as they will be
        a = [self.m.joint(f"joint_{s}7{f}").qposadr[0] for f in "rl"]
        g.set_gripper(self.ctrl, s, opening[0], 0.5)
        pl = self._find(opts, stats := {}, max_load=max_load)
        if pl is None:
            return self._why("no way to pull it", stats)
        g.set_gripper(self.ctrl, s, opening[pl.index], 0.4)
        mv.go_to_start(s, pl)
        mv.approach(s, pl, 1.2)
        self.squeeze()
        if not self._holds(body, opening[pl.index] - 0.015):
            g.set_gripper(self.ctrl, s, opening[pl.index], 0.4)
            mv.follow(s, pl.b_in[::-1], pl.q_in[::-1], 1.0)
            return "fingers not both on it"
        length = sum(np.linalg.norm(b.pos - c.pos) for c, b in zip(pl.option.ways[:-1], pl.option.ways[1:]))
        mv.follow(s, pl.base, pl.qs, length / speed, self._until(pl, until))
        ok = good() and (not self.sight or self._holds(body, opening[pl.index] - 0.015))
        g.set_gripper(self.ctrl, s, max(opening[pl.index], self.d.qpos[a[0]] + 0.008), 0.6)
        mv.back_off(s, pl)
        self.ctrl.run(0.3)
        self._look()
        return None if ok and good() else bad()

    # -------------------------------------------------------------------------------- pod
    def strays(self) -> list[int]:
        """Pods lying on the open door (or sticking out of the cup), where the lid, a finger or a rack may catch on them."""
        d, sh, held = self.d, self.shape, self.held
        b, inside = self.m.body("dw_door_body").id, self.machine.pod_in_cup()
        out = []
        for p in self.machine.pods:
            x, y, z = d.xmat[b].reshape(3, 3).T @ (d.xpos[p] - d.xpos[b])
            if abs(x) < 0.33 and -0.05 < z < sh.height + 0.03 and -0.04 < y - sh.inner < 0.10 and self.m.body(p).name not in (inside, held):
                out.append(p)
        return out

    def _pod_grasps(self, among=None):
        """Ways to hold a pod: of those in the bucket that lie flat, or of the given ones, lying anyhow."""
        m, d = self.m, self.d
        out = []
        b = m.body("pod_bucket").id if among is None else None
        for p in self.machine.pods if among is None else among:
            if among is None and (np.linalg.norm(d.xpos[p][:2] - d.xpos[b][:2]) > wd.BUCKET_R or d.xpos[p][2] < d.xpos[b][2]):
                continue
            R = d.xmat[p].reshape(3, 3)
            v = 2 if among is None else int(np.abs(R[2]).argmax())  # its axis that points up
            if abs(R[2, v]) < 0.75:  # one lying about flat: held from above it also goes into the cup flat
                continue
            over = d.xpos[self.machine.pods] - d.xpos[p]
            if ((over[:, 2] > 0.006) & (np.linalg.norm(over[:, :2], axis=1) < 0.03)).any():
                continue  # another one lies on it
            u = R[:, v] * np.sign(R[2, v])
            for k in (i for i in range(3) if i != v):
                for flip in (1, -1):
                    for lean in (0.0, 0.5, 1.0):  # square to the pod, or nearer to straight down, turned about the grip
                        a = u * (1 - lean) + Z * lean
                        Rt = np.stack([np.cross(flip * R[:, k], w := self._square(-a, R[:, k])), flip * R[:, k], w], 1)
                        if -w @ u < np.cos(0.22):
                            continue  # held this crookedly, few arm poses bring it to the cup
                        # fingertips to 3 mm above its underside, in the middle of its side; or higher, or off centre
                        for raised, aside in ((0, 0), (0.005, 0), (0, 0.007), (0, -0.007), (0.005, 0.007), (0.005, -0.007), *HIGHER):
                            pos = d.xpos[p] - w * (self.tip - wd.POD[v] + 0.003 + raised) + (aside - FINGER_X) * Rt[:, 0]
                            out.append((m.body(p).name, pos, Rt, wd.POD[k], (p, k, flip, lean)))
        return out

    @staticmethod
    def _square(a, b):
        """Direction a, less its part along the unit vector b."""
        a = a - b * (a @ b)
        return a / np.linalg.norm(a)

    def stir(self):
        """Run closed fingers through the pods in a circle, so that they come to lie differently."""
        s, m, d = self.side, self.m, self.d
        c = d.xpos[m.body("pod_bucket").id] + (wd.POD[2] * 2 + 0.02 + self.tip) * Z
        pods = tuple(m.body(b).name for b in self.machine.pods)
        opts = []
        for yaw in np.linspace(-np.pi, np.pi, 12, endpoint=False):
            for turn in (1, -1):
                R = hand(np.pi / 2, yaw)
                opts.append(Option(along(lambda t, R=R, a=yaw, turn=turn: Way(
                    c + 0.05 * (np.cos(a + turn * 2 * np.pi * t) * X + np.sin(a + turn * 2 * np.pi * t) * Y), R), 13),
                    before=0.15 * Z, after=0.15 * Z, through=pods))
        if self.sight:
            self.sight.missed.clear()
        self.fist()
        pl = self._find(opts, stats := {}, seconds=0.5 * self.plan_seconds, keep=1, room=True)
        if pl is None:
            self.mv.say("  " + self._why("no way to stir the pods", stats))
            return
        self.mv.go_to_start(s, pl)
        self.mv.run(s, pl, 0.10)
        self.mv.back_off(s, pl)
        self.ctrl.run(0.5)

    def pick_pod(self, among=None, fresh=False):
        """Pinch any pod in the bucket (or one of the given ones) that the fingers fit around, gently, and lift it."""
        s, m, d, mv = self.side, self.m, self.d, self.mv
        pods = tuple(m.body(b).name for b in self.machine.pods)
        clear, near, tight, deep = [], [], [], []
        done = set()
        if self.sight and not self.machine.pods:
            return NO_POD
        for name, pos, R, half, which in self._pod_grasps(among):
            if self.sight and self.sight.doubtful(name):
                continue
            if which in done:
                continue
            for gap in (0.009, 0.005):
                o = Option([Way(pos, R), Way(pos + 0.16 * Z, R)], (name,), 0.15 * Z, None, False, grip=half + gap)
                room = mv.hand_room(s, o, (o.grip, half + 0.003))  # open, and just before touching it
                if room is None or room > (0.007 if self.sight else 0.003):
                    continue
                other = self.sight.room_beside(pos, R, half) if self.sight and not room else 0
                if other:
                    room = 0.001 * other  # pods it can't make out may be in the way of the fingers
                if room > 0:
                    o.near_ok = pods
                if self.sight and any(np.linalg.norm(d.xpos[m.body(name).id] - p) < 0.01 for p in self.sight.missed):
                    room = room or 0.003  # it didn't work the last time
                (clear if not room else near if other and room < 0.004 else tight if room <= 0.003 else deep).append(o)
                if not room:
                    done.add(which)  # no need for a worse place on the same side
                break
        if not clear and not near and not tight and not deep:
            return NO_POD
        # fingers that go down beside a pod without touching anything hardly ever miss it. If there is no
        # such place they may push a little into its neighbours, which give way; the bucket's wall doesn't.
        pl, stats = None, {}
        for opts in (clear, near, tight, deep):
            if opts and pl is None:
                pl = self._find(opts, stats, room=True, stay=fresh, seconds=0.6 * self.plan_seconds)
        if pl is not None and self.sight and np.abs(mv.base() - pl.base_before).max() > 0.01:
            # its wheels aren't good to a mm: look from there, and reach without driving again
            name = pl.option.touch[0]
            mv.fold()
            mv.drive(*pl.base_before)
            if not fresh and self.sight.look_again(name):
                return self.pick_pod([m.body(name).id] if among else None, fresh=True)
            if fresh:
                return "can't reach it from where it looked"
            pl = self._find([pl.option], stats, room=True, seconds=0.3 * self.plan_seconds, stay=True) or pl
        if pl is None:
            return self._why(f"no way to grasp a pod, {len(clear)} clear, {len(near) + len(tight) + len(deep)} tight", stats)
        name = pl.option.touch[0]
        mv.go_to_start(s, pl)
        g.set_gripper(self.ctrl, s, pl.option.grip, 0.3)
        mv.approach(s, pl, 2.0)
        if np.linalg.norm(g.tcp_pose(m, d, s)[0] - pl.option.ways[0].pos) > 0.004:
            mv.follow(s, pl.b_in[::-1], pl.q_in[::-1], 1.0)
            if self.sight:
                self.sight.missed.append(d.xpos[m.body(name).id].copy())
            return f"something was in the way of the fingers beside {name}"
        self.pinch(name, pl.option)
        half = self._half(pl.option)
        both = self._holds(name, half)
        mv.follow(s, pl.base, pl.qs, 1.6)
        self.ctrl.run(0.2)
        if not self._holds(name, half):
            self.let_go(0.028)
            if self.sight:
                self.sight.missed.append(d.xpos[m.body(name).id].copy())
                self.sight.drop_pod(name)
            return f"{name} {'slipped out of the fingers' if both else 'was not between both fingers'}"
        self.held = name
        self.pod_force = max(self.pod_force, self._squeeze(name))
        return None

    def _half(self, op):
        """Half the thickness of the pod between the fingers, for a grasp."""
        k = int(np.abs(self.d.xmat[self.m.body(op.touch[0]).id].reshape(3, 3).T @ op.ways[0].R[:, 1]).argmax())
        return wd.POD[k]

    def pinch(self, name, op=None):
        """Close until both fingers touch it, pushing past loose neighbours if need be, then hold with little
        force, as a gripper with a current limit does."""
        s, m, d = self.side, self.m, self.d
        a, adr = m.actuator(g.GRIPPER[s]).id, self.mv.finger_adr[s][0]
        self._full = getattr(self, "_full", m.actuator_forcerange[a].copy())
        m.actuator_forcerange[a] = -CLOSE_FORCE, CLOSE_FORCE
        w, t0, shift = float(d.qpos[adr]), d.time, 0.0
        if self.sight:  # close until the motor is held up, by the pod or by what is beside it
            still = 0.0
            while d.time < t0 + 3.0 and d.qpos[adr] > 0.004 and still < 0.25:
                was = float(d.qpos[adr])
                w = max(w - 0.002, was - 0.012, 0.0)
                self.ctrl.set(g.GRIPPER[s], w)
                self.ctrl.run(0.05)
                still = still + 0.05 if was - d.qpos[adr] < 0.0002 and d.time > t0 + 0.4 else 0.0
                self.pod_peak = max(self.pod_peak, self._squeeze(name))
            m.actuator_forcerange[a] = -POD_GRIP, POD_GRIP
            self.ctrl.set(g.GRIPPER[s], 0.0)
            self.ctrl.run(0.4)
            k = int(np.abs(d.xmat[m.body(name).id].reshape(3, 3).T @ op.ways[0].R[:, 1]).argmax())
            if self._holds(name, wd.POD[k]):
                self.sight.take_pod(name, k, float(np.sign(d.xmat[m.body(name).id].reshape(3, 3)[:, k] @ op.ways[0].R[:, 1])))
            return
        while not all(g.finger_contacts(m, d, s, name)) and d.time < t0 + 3.0 and d.qpos[adr] > 0.004:
            w = max(w - 0.0002, float(d.qpos[adr]) - 0.012, 0.0)
            self.ctrl.set(g.GRIPPER[s], w)
            touching = g.finger_contacts(m, d, s, name)
            if touching[0] != touching[1] and shift < 0.006:  # it is stuck: move the hand, not the pod
                shift += 0.0002
                R = g.tcp_pose(m, d, s)[1]
                finger, pod = m.body(g.FINGERS[s][touching.index(True)]).id, m.body(name).id
                at = [d.contact.pos[i] for i in range(d.ncon) if set(m.geom_bodyid[d.contact.geom[i]]) == {finger, pod}]
                self.mv.nudge(s, 0.0002 * R[:, 1] * np.sign(R[:, 1] @ (np.mean(at, 0) - d.xpos[pod])))
            self.ctrl.run(0.01)
            self.pod_peak = max(self.pod_peak, self._squeeze(name))
        m.actuator_forcerange[a] = -POD_GRIP, POD_GRIP
        self.ctrl.set(g.GRIPPER[s], 0.0)
        self.ctrl.run(0.4)

    def let_go(self, opening, seconds=0.5):
        a = self.m.actuator(g.GRIPPER[self.side]).id
        self.m.actuator_forcerange[a] = getattr(self, "_full", self.m.actuator_forcerange[a])
        g.set_gripper(self.ctrl, self.side, opening, seconds)

    def _squeeze(self, name) -> float:
        """Push of the harder pressing finger on it (N)."""
        if self.sight:  # for the log only
            m, d, pods = self.sight.b.m, self.sight.b.d, set(self.sight.b.hidden)
        else:
            m, d, pods = self.m, self.d, {self.m.body(name).id}
        on = dict.fromkeys(self.mv.fingers[self.side], 0.0)
        for i in range(d.ncon):
            bodies = m.geom_bodyid[d.contact.geom[i]].tolist()
            for finger in set(bodies) & set(on) if pods & set(bodies) else ():
                f = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, f)
                on[finger] += f[0]
        return max(on.values())

    def cup_frame(self):
        """World position of the middle of the cup's mouth, and the door's axes there."""
        s, q = self.shape, self.machine.angle()
        c, n = np.cos(q), np.sin(q)
        return wd.door_point(q, 0.0, s.inner, s.cup_z), np.array([[1, 0, 0], [0, c, -n], [0, n, c]])

    def place_pod(self, again=False):
        """Hold the pod over the cup, long side along it, and let it drop in."""
        s, m, d, mv, name = self.side, self.m, self.d, self.mv, self.held
        rel = g.grasp_transform(m, d, s, name)
        mouth, D = self.cup_frame()
        up = D[:, 1]  # out of the cup
        opts = []
        # the pod's long side along the cup's, or across it, which also fits (5 mm to spare each side) and
        # which the stock arms need: they can't turn a hand that points down every way
        for long in (X, -X, D[:, 2], -D[:, 2]):
            for b in (1, -1):
                iR = np.stack([long, np.cross(b * up, long), b * up], 1)
                # level, or tipped a little: the stock wrist stops at straight down, and a pod that turned a
                # few degrees in the fingers may need more than that to lie level. It drops in all the same.
                for axis, tip, lift in ((X, 0.0, 0.0015), (X, 0.0, 0.004), *((ax, t, 0.002 + 0.021 * abs(t))
                                        for ax in (X, D[:, 2]) for t in (0.1, -0.1, 0.2, -0.2))):
                    pos, R = g.tcp_for_item(rel, mouth + up * (wd.POD[2] + lift), g.rot_about(axis, tip) @ iR)
                    if R[2, 2] < -0.3:
                        opts.append(Option([Way(pos, R)], ("dw_door_body",), 0.12 * up, 0.12 * up))
        if not opts:
            self._drop_back()
            return "it is held in a way that can't go into the cup"
        pl = self._find(opts, stats := {}, held=m.body(name).id)
        if pl is None:
            self._drop_back()
            return self._why("no way to bring it to the cup", stats)
        mv.go_to_start(s, pl)
        if not self._holds(name, self._in_hand_half(name)):
            self.let_go(0.028)
            self.held = None
            if self.sight:
                self.sight.drop_pod(name)
            return "dropped it on the way"
        if self.sight:
            if self.sight.line_up_door():
                pl = mv.shifted(s, pl, *self.sight.moved)
            elif self.sight.lost and not again:
                self._look()  # it isn't where it thinks: from further away it can tell
                return self.place_pod(again=True)
        mv.approach(s, pl, 2.0)
        self.ctrl.run(0.3)
        self.let_go(0.034, 1.0)
        self.held = None
        if self.sight:
            self.sight.drop_pod(name)
        mv.back_off(s, pl)
        self.ctrl.run(0.4)
        if self.sight:
            self.sight.look_at_cup(dropped=name)
        return None if self.machine.pod_in_cup() else "it isn't lying in the cup"

    def _in_hand_half(self, name):
        R = self.d.xmat[self.m.body(name).id].reshape(3, 3).T @ g.tcp_pose(self.m, self.d, self.side)[1]
        return wd.POD[int(np.abs(R[:, 1]).argmax())]

    def _drop_back(self):
        """Let go of the pod where it was picked, over the bucket."""
        self.let_go(0.028)
        if self.sight and self.held:
            self.sight.drop_pod(self.held)
        self.held = None
        self.ctrl.run(0.5)

    def pod_into_cup(self):
        if self.sight and not self.held:
            self.sight.look_at_cup()
        if self.machine.pod_in_cup():
            return None
        if self.sight and any(self._over_cup(p) for p in self.strays()):
            self.press_pod()  # one that leans or stands in it
            if self.machine.pod_in_cup():
                return None
        if (stray := self.strays()) and self._picked(stray) is None:
            return self.place_pod()  # one that fell beside the cup before
        if self.sight and any(self._over_cup(p) for p in self.strays()):
            return "a pod stands in the cup and can't be taken out"  # no second one on top
        for _ in range(6 if self.sight else 4):
            if (why := self._picked()) is None:
                return self.place_pod()
            if why == NO_POD or not self.sight:
                self.stir()
            if why != NO_POD and not self.sight:
                break
        return why

    def _picked(self, among=None):
        """pick_pod, after a look from where it will be done."""
        if not self.sight:
            return self.pick_pod(among)
        if not (self.sight.look_at_cup if among else self.sight.look_in_bucket)():
            return "no way to look at the pods"
        if among and not (among := self.strays()):
            return NO_POD
        return self.pick_pod(among)

    def clear_door(self):
        """Put pods that were dropped on the door back into the bucket."""
        s, m, d, mv = self.side, self.m, self.d, self.mv
        for _ in range(4):
            if not (stray := self.strays()):
                return None
            if why := self._picked(stray):
                return why
            rel, name = g.grasp_transform(m, d, s, self.held), self.held
            over = d.xpos[m.body("pod_bucket").id] + (wd.BUCKET_H + 0.05) * Z
            opts = []
            for yaw in np.linspace(-np.pi, np.pi, 16, endpoint=False):
                for tilt in np.radians([90, 75, 60]):
                    R = hand(tilt, yaw)
                    opts.append(Option([Way(over - R @ rel[0], R)], (), 0.05 * Z, 0.08 * Z))
            pl = self._find(opts, stats := {}, held=m.body(name).id, room=True)
            if pl is None:
                self._drop_back()
                return self._why("no way to bring it to the bucket", stats)
            mv.go_to_start(s, pl)
            mv.approach(s, pl, 1.0)
            self._drop_back()
            mv.back_off(s, pl)
            if self.sight:
                self.sight.look_at_cup()
        return "more pods on the door than it could clear" if self.strays() else None

    def shut_lid(self):
        """Push the lid's ridge over the cup with a fingertip until it clicks."""
        if self.sight and self.machine.angle() < np.pi / 2 - FLAT and (why := self.press_door_down()):
            return why  # a push that got stuck has lifted it
        s, m = self.side, self.m

        def opts():
            _, D = self.cup_frame()
            up, way_shut = D[:, 1], D[:, 2]
            lid0 = float(self.d.qpos[self.machine.q["lid_slide"]])
            sh, q = self.shape, self.machine.angle()
            ridge = sh.cup_z + wd.CUP_Z + 0.004 - 0.006  # hinge side of the ridge with the lid shut
            out = []
            for lean in np.radians([0, 20, -20, 35, 50]):  # hand tipped toward the tub
                for a in np.arange(8) * np.pi / 4:
                    n = np.cos(lean) * -up - np.sin(lean) * way_shut * -1
                    R = g.tcp_frame(n, np.cos(a) * X + np.sin(a) * way_shut)
                    # half the closed fingers' size along the push
                    half = 0.018 * abs(R[:, 1] @ way_shut) + 0.016 * max(R[:, 0] @ way_shut * -1, 0) + 0.004 * max(R[:, 0] @ way_shut, 0)

                    def way(t, R=R, half=half):
                        z = ridge + lid0 * (1 - t) + 0.012 * t  # further than needed: the fingers are not square
                        tip = wd.door_point(q, 0.0, sh.inner + 0.0055, z)
                        return Way(tip - self.tip * R[:, 2] - (half + 0.001) * way_shut, R, {}, 16.0 * way_shut)

                    # by camera start a little further behind the ridge
                    back = 0.009 if self.sight else 0.004
                    out.append(Option(along(way, 7), ("pod_lid",), 0.08 * up - back * way_shut, 0.10 * up))
            return out

        self.fist()
        pl = self._find(opts(), stats := {})
        if pl is None:
            return self._why("no way to push the lid", stats)
        self.mv.go_to_start(s, pl)
        if self.sight:
            if self.sight.line_up_door():
                pl = self.mv.shifted(s, pl, *self.sight.moved)
            else:  # the wheels may be some cm off after the drive: look at the cup from here, and push without driving again
                self.mv.fold()
                if not self.sight.find_cup():
                    self._look()
                    return "can't see the cup from where it would push"
                self.fist()
                pl = self._find(opts(), stats := {}, stay=True, seconds=self.plan_seconds)
                if pl is None:
                    return self._why("no way to push the lid from here", stats)
                self.mv.go_to_start(s, pl)
        self.mv.run(s, pl, 0.04, self._until(pl, lambda: self.machine.lid_latched, hard=True))
        if self.sight:  # it has pushed on after the click: off the ridge first, or going up lifts the door by it
            pl = self.mv.shifted(s, pl, -0.025 * self.cup_frame()[1][:, 2])
            b = np.stack([pl.b_out[0]] * 2)
            self.mv.follow(s, b, np.stack([self.d.qpos[self.ctrl.qadr[s]], pl.q_out[0]]), 1.0)
        self.mv.back_off(s, pl)
        if self.sight:
            self.sight.look_at_cup()
        return None if self.machine.lid_latched else f"it didn't click, {-1000 * self.d.qpos[self.machine.q['lid_slide']]:.0f} mm short"

    # ------------------------------------------------------------------------------- door
    def lift_door(self):
        """Lift the open door by its far edge (or the handle there) until it stands nearly upright,
        letting go half way for a better hold if need be: its springs and friction keep it there."""
        if self.sight:
            self.sight.forget_strays()
        for k in range(5):
            if self.machine.angle() < UPRIGHT + 0.12:
                return None
            if k == 4:
                break
            if why := self._lift_some():
                return why
        return f"it stands at {np.degrees(self.machine.angle()):.0f} degrees from shut"

    def _lift_some(self):
        sh, q0 = self.shape, self.machine.angle()
        half = 0.32 if scene.DISHWASHER == "real" else 0.30
        weight = (1 - wd.DOOR_SPRINGS) * wd.DOOR_MASS * 9.81 * sh.height / 2 * np.sin(q0)
        force = (weight + wd.DOOR_FRICTION) / sh.lift[1] + 1.0
        opts, goals = [], []

        def add(to, x, away, moves, R_at, deep=0.0):
            def way(s):
                q = q0 + (to - q0) * s
                R = R_at(s)
                out = np.array([0, -np.cos(q), -np.sin(q)])  # away from the outer face
                # the nearer to the palm it rests at first, the less it twists the wrist
                p = wd.door_point(q, x, *sh.lift, sh) + 0.017 * out + deep * np.sin(q) ** 2 * R[:, 2]
                return Way(p, R, {"door": q}, -force * out)

            opts.append(Option(along(way, 22), ("dw_door_body",), away, away, moves))
            goals.append(to)

        for to in [t for t in (UPRIGHT, np.radians(50), np.radians(65)) if t < q0 - 0.15 or t == UPRIGHT]:
            # from in front
            for x in sh.push_x:
                for t0 in np.radians([10, 25, 40]):
                    for yaw in (0.0, 0.4, -0.4):
                        for deep in (0.0, 0.03):
                            for moves in (True, False):
                                add(to, x, -0.07 * Y, moves, lambda s, t0=t0, yaw=yaw: hand(t0 * (1 - s), yaw), deep)
            # from beside the door, fingers under its corner and the palm outside it
            for side in (-1, 1):
                for tilt in np.radians([0, 12, 25]):
                    for inset in (0.045, 0.025):
                        for y0 in np.radians([-90, -65, -115, -40, -140]):
                            for y1 in np.radians([-90, -65, -115, -40, -140]):
                                add(to, side * (half - inset), side * 0.12 * X, False,
                                    lambda s, side=side, tilt=tilt, y0=y0, y1=y1: hand(tilt, -side * (y0 + (y1 - y0) * s)))
                        # or driving along with it, arm out to the side
                        for y0 in np.radians([-90, -75, -105, -60, -120]):
                            for _ in range(5):
                                add(to, side * (half - inset), side * 0.12 * X, True,
                                    lambda s, side=side, tilt=tilt, y0=y0: hand(tilt, -side * y0))
        self.fist()
        pl = self._find(opts, stats := {}, max_load=PUSH_LOAD)
        if pl is None:
            return self._why("no way to lift it", stats)
        to = goals[pl.index]
        self.mv.go_to_start(self.side, pl)
        self.mv.run(self.side, pl, 0.18, self._until(pl, lambda: self.machine.angle() < to))
        self.mv.back_off(self.side, pl)
        self.ctrl.run(0.3)
        self._look()
        q = self.machine.angle()
        return None if q < max(q0 - 0.15, UPRIGHT + 0.12) else f"it still stands at {np.degrees(q):.0f} degrees from shut"

    def push_door_shut(self):
        """Lean on the outside of the door until the latch clicks."""
        sh, q0 = self.shape, self.machine.angle()
        if self.machine.door_shut:
            return None
        self.fist()
        opts = []
        for x in (0.0, 0.1, -0.1, 0.2, -0.2, 0.26, -0.26):
            for up in (0.42, 0.48, 0.53) + ((0.60,) if sh.height > 0.7 else ()):
                for yaw in (0.0, 0.3, -0.3):
                    for roll in (0.0, np.pi, np.pi / 2, -np.pi / 2):
                        R = hand(0.0, yaw, roll)

                        def way(s, R=R, x=x, up=up):
                            q = q0 * (1 - s)
                            # where the outer face is at that height
                            y = wd.door_point(q, 0, sh.front, (up - np.sin(q) * sh.front) / np.cos(q), sh)[1]
                            return Way(np.array([x, y - 0.001, sh.hinge[1] + up]) - self.tip * R[:, 2], R, {"door": q}, 45.0 * Y)

                        for moves in (True, True, False):
                            opts.append(Option(along(way, 12), ("dw_door_body",), -0.06 * Y, -0.10 * Y, moves))
        pl = self._find(opts, stats := {})
        if pl is None:
            return self._why("no way to push it", stats)
        self.mv.go_to_start(self.side, pl)
        self.mv.run(self.side, pl, 0.12, self._until(pl, lambda: self.machine.door_shut, hard=True), over=0.03)
        self.mv.back_off(self.side, pl)
        self.ctrl.run(0.3)
        self._look()
        return None if self.machine.door_shut else f"not latched, {np.degrees(self.machine.angle()):.1f} degrees open"

    def shut_door(self):
        if self.machine.angle() > UPRIGHT + 0.12 and (why := self.lift_door()):
            return why
        return self.push_door_shut()

    def open_door(self):
        """Pull the door open by its handle, let go, then press it down flat from the inside."""
        return self.crack_door() or self.press_door_down()

    def crack_door(self, to=np.radians(35)):
        """Pull the door ajar by its handle and let go."""
        sh, q0 = self.shape, self.machine.angle()
        if q0 < to - 0.1:
            hy, hz, hl, hr = sh.handle
            opts, opening = [], []
            for x in np.linspace(-0.8, 0.8, 9) * hl:
                for tilt in np.radians([0, 15, 30, -15]):
                    for yaw in (0.0, 0.3, -0.3):
                        for R in (R0 := hand(tilt, yaw, np.pi / 2), R0 @ FLIP):
                            def way(s, R=R, x=x):
                                q = q0 + (to - q0) * s
                                return Way(wd.door_point(q, x, hy, hz, sh), R, {"door": q}, -44.0 * Y if q < 0.08 else -12.0 * Y)

                            for moves in (True, True, False):
                                opts.append(Option(along(way, 16), ("dw_door_body",), -0.09 * R[:, 2], -0.10 * R[:, 2], moves))
                                opening.append(hr + 0.018)
            why = self._pull(opts, opening, "dw_door_body", 0.12, None, lambda: self.machine.angle() > 0.35,
                             lambda: f"it stands {np.degrees(self.machine.angle()):.0f} degrees open")
            return why
        return None

    def press_door_down(self):
        sh, q0 = self.shape, self.machine.angle()
        flat = np.pi / 2
        if q0 > flat - FLAT:
            return None
        self.fist()
        opts = []
        for x in (0.0, 0.15, -0.15, 0.25, -0.25):
            for back in (0.05, 0.10, 0.15):  # from the far edge
                for tilt in np.radians([90, 75, 60, 105, 120]):
                    for yaw in (0.0, 0.4, -0.4, 1.2, -1.2):
                        for roll in (0.0, np.pi / 2, np.pi, -np.pi / 2):
                            R = hand(tilt, yaw, roll)

                            def way(s, R=R, x=x, back=back):
                                q = q0 + (flat + 0.02 - q0) * s  # a little further, to lean on it
                                into = np.array([0, -np.cos(q), -np.sin(q)])  # toward the outside of the door
                                p = wd.door_point(q, x, sh.inner, sh.height - back, sh)
                                return Way(p - 0.001 * into - self.tip * R[:, 2] - 0.012 * (1 - s) * into, R, {"door": min(q, flat)}, 10.0 * into)

                            for moves in (True, False):
                                opts.append(Option(along(way, 14), ("dw_door_body",), 0.10 * Z, 0.10 * Z, moves))
        pl = self._find(opts, stats := {})
        if pl is None:
            return self._why("no way to press it down", stats)
        self.mv.go_to_start(self.side, pl)
        self.mv.run(self.side, pl, 0.15, self._until(pl, lambda: self.machine.angle() > flat - 0.003))
        self.mv.back_off(self.side, pl)
        self.ctrl.run(0.3)
        self._look()
        return None if self.machine.angle() > flat - FLAT else f"it stands {np.degrees(self.machine.angle()):.0f} degrees open"

    # ----------------------------------------------------------------------------- button
    def press_start(self):
        """Press the button twice with a fingertip, PRESS_GAP apart."""
        face = np.array(self.shape.button) + (self.sight.button if self.sight else 0)
        s, mv, t = self.side, self.mv, wd.BUTTON_TRAVEL
        # m further than the button goes. By camera its place isn't known to a mm: then there has to be room for a little more, and
        # the hand goes on until it feels the button's end
        deep = 0.004 if self.sight else 0.002
        self.fist()
        opts = []
        for tilt in np.radians([0, 15, -15, 30]):
            for yaw in (0.0, 0.3, -0.3, 0.6, -0.6):
                for roll in (0.0, np.pi / 2, np.pi, -np.pi / 2):
                    R = hand(tilt, yaw, roll)
                    c = -FINGER_X * R[:, 0]
                    opts.append(Option(along(lambda a, R=R, c=c: Way(face + c + (a * (t + deep) - 0.012 * (1 - a)) * Y - self.tip * R[:, 2], R,
                                                                     {}, 8.0 * Y), 3),
                                       ("start_button",), -0.05 * Y, -0.08 * Y))
        pl = self._find(opts, stats := {})
        if pl is None:
            return self._why("no way to reach the button", stats)
        mv.go_to_start(s, pl)
        n0 = len(self.machine.presses)
        b = np.stack([pl.base[0]] * 2)
        on = mv.shifted(s, pl, 0.010 * Y).qs[-1] if self.sight else None
        mv.approach(s, pl, 1.0)
        for k in range(2):
            if self.sight:
                self._press(b, np.stack([pl.qs[0], on]), pl.option.ways[-1])
            else:
                mv.follow(s, b, pl.qs[[0, -1]], 0.5, lambda k=k: len(self.machine.presses) > n0 + k)
            mv.follow(s, b, np.stack([self.d.qpos[self.ctrl.qadr[s]], pl.qs[0]]), PRESS_GAP - 0.2)
        mv.back_off(s, pl)
        if self.sight and len(self.machine.presses) == n0 + 2 and self.machine.door_shut:
            self.machine.state = "running"  # as far as it can tell
        if self.machine.state == "running":
            return None
        self.ctrl.run(wd.MAX_GAP + 0.5)  # let it go back to sleep before trying again
        return f"{len(self.machine.presses) - n0} presses, machine is {self.machine.state}"

    def _press(self, base, qs, way):
        """Push the button until it goes no further, and count that as a press."""
        axis = way.force / np.linalg.norm(way.force)
        long = abs((self.mv.tip_at(self.side, base[-1], qs[-1]) - self.mv.tip_at(self.side, base[0], qs[0])) @ axis)
        if self.mv.follow(self.side, base, qs, long / PRESS_SPEED, self.sight.pushing(axis, PRESS_SPEED)):
            self.machine.presses.append(round(float(self.d.time), 2))
        else:
            self.mv.say("  felt no button")

    def press_top_and_shut(self):
        """Press the button on the door's top edge twice with the door ajar, and shut the door with the same
        hand in the same motion: the machine allows only a few seconds."""
        s, mv, mc, sh = self.side, self.mv, self.machine, self.shape
        if mc.door_shut and (why := self.crack_door()):
            return why
        if mc.angle() > UPRIGHT + 0.12 and (why := self.lift_door()):
            return why
        q0 = mc.angle()
        face, up = wd.top_button(q0)
        if self.sight:
            face = face + self.sight.button[0] * X
        back = np.array([0.0, -np.cos(q0), -np.sin(q0)])  # out of the door's outer face
        edge = wd.door_point(q0, wd.BUTTON_X, sh.front, sh.height)
        deep = 0.016 if self.sight else 0.008
        self.fist()
        opts = []
        for tilt in np.radians([35, 45, 55, 65, 75]):
            for yaw in (0.0, 0.3, -0.3, 0.6, -0.6):
                for roll in (0.0, np.pi / 2, np.pi, -np.pi / 2):
                    R = hand(tilt, yaw, roll)
                    c = -FINGER_X * R[:, 0]
                    for low in (0.04, 0.07, 0.10, 0.14):  # where to push, below the top edge
                        tips = [(face + c + 0.012 * up, q0), (face + c - deep * up, q0)]
                        for goal in (face + c + 0.012 * up, edge + 0.035 * back + 0.02 * up, edge + 0.035 * back - low * up):
                            a, n = tips[-1][0], 3
                            tips += [(a + (goal - a) * k / n, q0) for k in range(1, n + 1)]
                        for q in np.linspace(q0, 0, 12):
                            tips.append((wd.door_point(q, wd.BUTTON_X, sh.front - 0.001, sh.height - low), q))
                        ways = [Way(p - self.tip * R[:, 2], R, {"door": q}, -8.0 * up if k == 1 else (32.0 if q < 0.08 else 15.0) * Y if k > 10 else None)
                                for k, (p, q) in enumerate(tips)]
                        opts.append(Option(ways, ("start_button", "dw_door_body"), 0.05 * up, -0.10 * Y, True))
        pl = self._find(opts, stats := {}, max_load=PUSH_LOAD)
        if pl is None:
            return self._why("no way to press it and shut the door", stats)
        mv.go_to_start(s, pl)
        n0 = len(mc.presses)
        mv.approach(s, pl, 1.0)
        for k in range(2):
            if self.sight:
                self._press(pl.base[:2], pl.qs[:2], pl.option.ways[1])
            else:
                mv.follow(s, pl.base[:2], pl.qs[:2], 0.5, lambda k=k: len(mc.presses) > n0 + k)
            if k == 0:
                mv.follow(s, pl.base[[1, 0]], np.stack([self.d.qpos[self.ctrl.qadr[s]], pl.qs[0]]), PRESS_GAP - 0.2)
        if self.sight:
            if len(mc.presses) == n0 + 2:
                mv.follow(s, pl.base[1:], pl.qs[1:], SHUT_TIME, self.sight.carry(pl, hard=True))
                mv.follow(s, np.stack([pl.base[-1]] * 2) + [[0, 0, 0], [0, 0.03, 0]], np.stack([pl.qs[-1]] * 2), 0.6)
                mc.state = "running"
        elif mc.state == "shut me" and not mv.follow(s, pl.base[1:], pl.qs[1:], SHUT_TIME, lambda: mc.door_shut):
            mv.follow(s, np.stack([pl.base[-1]] * 2) + [[0, 0, 0], [0, 0.03, 0]], np.stack([pl.qs[-1]] * 2), 0.6, lambda: mc.door_shut)
        mv.back_off(s, pl)
        self.ctrl.run(wd.CLOSE_WITHIN if mc.state != "running" else 0.3)
        if self.sight:
            self._look()
            mc.state = "running" if mc.state == "running" and mc.door_shut else "off"
        return None if mc.state == "running" else f"{len(mc.presses) - n0} presses, machine is {mc.state}, door {np.degrees(mc.angle()):.0f} degrees open"

    # ------------------------------------------------------------------------- whole tasks
    def start(self) -> bool:
        """From an open, loaded dishwasher to a running one."""
        self._look()
        for r in ("upper", "lower"):
            if self.machine.rack(r) < (-0.02 if self.sight else -0.01) and not self.step(f"push {r} rack in", self.push_rack, r):
                return False
        return self.load_pod() and self.shut_and_start()

    def load_pod(self) -> bool:
        """Pod in, lid shut. By camera a pod that leans in the cup can pass for one that lies in it, but then the lid won't shut: press it
        down, or take it out if it can be seen to stick out, and try again."""
        for k in range(3 if self.sight else 1):
            if k and not self.strays():
                self.step("press the pod down", self.press_pod)
            if not self.step("pod into cup", self.pod_into_cup) or (self.strays() and not self.step("clear stray pods", self.clear_door)):
                return False
            if self.step("shut lid", self.shut_lid):
                return True
        return False

    def _over_cup(self, body):
        mouth, D = self.cup_frame()
        x = D.T @ (self.d.xpos[body] - mouth)
        return abs(x[0]) < wd.CUP_X and abs(x[2]) < wd.CUP_Z

    def press_pod(self):
        """Tip over a pod that stands in the cup, with closed fingers, and press down whatever is in there to where a pod's top should be."""
        s, mv = self.side, self.mv
        mouth, D = self.cup_frame()
        up = D[:, 1]
        pods = tuple(self.m.body(b).name for b in (self.sight.b.hidden if self.sight else self.machine.pods))
        self.fist()
        stands = [p for p in self.strays() if self._over_cup(p)]
        flat = D[:, 0]
        if stands:  # push it over across its thin side
            flat = self.d.xmat[stands[0]].reshape(3, 3)[:, 2]
            flat = flat - up * (flat @ up)
            flat = flat / np.linalg.norm(flat) if np.linalg.norm(flat) > 0.5 else D[:, 0]
        opts = []
        for yaw in np.linspace(-np.pi, np.pi, 12, endpoint=False):
            R = hand(np.pi / 2, yaw)
            for way in (1, -1):
                tips = [mouth + 0.0085 * up + a * way * flat for a in (-0.055, -0.035, -0.015, 0.005, 0.015)] if stands else []
                tips += [mouth + 0.03 * up + 0.015 * way * flat * bool(stands), mouth + 0.03 * up, mouth - (wd.CUP_DEPTH - 2 * wd.POD[2] - 0.001) * up]
                opts.append(Option([Way(p - self.tip * R[:, 2] - FINGER_X * R[:, 0], R) for p in tips], (*pods, "dw_door_body", "pod_lid"), 0.07 * up, 0.10 * up))
        pl = self._find(opts, stats := {})
        if pl is None:
            return self._why("no way to press on it", stats)
        mv.go_to_start(s, pl)
        if self.sight and self.sight.line_up_door():
            pl = mv.shifted(s, pl, *self.sight.moved)
        mv.run(s, pl, 0.03)
        self.ctrl.run(0.3)
        # the fingers only get that far down if the pod lies flat
        down = np.linalg.norm(g.tcp_pose(self.m, self.d, s)[0] - mv.tip_at(s, pl.base[-1], pl.qs[-1])) < 0.004
        mv.back_off(s, pl)
        if self.sight:
            self.sight.look_at_cup(flat=bool(down and stands))
        return None if down else "something still sticks out of the cup"

    def shut_and_start(self) -> bool:
        if wd.button_on_top():
            return self.step("lift door", self.lift_door) and self.step("press start twice and shut door", self.press_top_and_shut)
        return self.step("shut door", self.shut_door) and self.step("press start twice", self.press_start)

    def reopen(self, racks=("lower",)) -> bool:
        """From a finished, shut dishwasher to open with the named racks out, for unloading."""
        return self.step("open door", self.open_door) and all(
            self.step(f"pull {r} rack out", self.pull_rack, r) for r in racks)
