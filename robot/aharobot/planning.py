"""Collision-free arm moves for the simulated robots (optional, needs `pip install ompl`).

A task uses both kinds of motion:

* Big moves through free space (reach for something, carry it to the rack) are planned here:
  the straight joint-space move if nothing is in its way, else the same with the lift
  raised first and lowered last, else RRT-Connect from OMPL with shortcuts. Speed and
  acceleration limits come last. A held item isn't turned more than the move needs.
* The last stretch, where the hand is meant to touch things (closing on a plate, pushing a
  cup over), stays a straight line. A planner would steer around the very thing to touch.

Switch it on for any script that uses Controller, with one line:

    from planning import ArmPlanner
    ctrl.planner = ArmPlanner(ctrl)

Controller.move_joints then plans its big moves (see Controller.is_big_move) and falls back
to its usual motion if no path is found. `ctrl.planner.log` says what happened to each.

Collisions are checked with MuJoCo itself on a copy of the model, so any robot in variants.py
and any scene works as it is. What the hand holds is found from finger contacts and moves
with it. The rest of the scene, the base and the other arm stay where they are.
"""

from __future__ import annotations

import copy
import time

import mujoco
import numpy as np

import grasping as g
from compute import farm, job  # (grasping puts its folder on the path)

LIFT_SCALE = 3.0  # 1 m of lift counts as this many radians when measuring joint distance
STEP = 0.04  # rad (scaled): spacing of the poses checked along a path
# Tried in turn until a path is found: (metres to keep from everything, whether to limit how
# far the hand turns). With something held, start with more room, as it can swing in the fingers.
TRIES = ((0.010, False), (0.003, False))
TRIES_HELD = ((0.030, True), (0.010, True), (0.010, False), (0.003, False))
EXTRA_TURN = np.radians(40)  # how far a held item may turn beyond what start and goal need

_SEEDED = False


class ArmPlanner:
    # speed and acceleration limits: lift (m), then rotary joints (rad); halved with something
    # held. The lift can push its own damping plus the arm up at about 0.3 m/s, no faster.
    V_MAX = np.array([0.25, 1.6, 1.6, 1.6, 2.0, 2.5])
    A_MAX = np.array([0.8, 4.0, 4.0, 4.0, 5.0, 6.0])
    HELD_SPEED = 0.5

    def __init__(self, ctrl, timeout: float = 1.0, seed: int = 0):
        self.ctrl, self.m, self.d = ctrl, ctrl.m, ctrl.d
        self.timeout = timeout
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.log: list[dict] = []
        self.scale = np.array([LIFT_SCALE, 1, 1, 1, 1, 1.0])
        self.robot = g.robot_bodies(self.m)
        self.pm = copy.copy(self.m)  # planning model: contacts of the moving parts only
        self.pd = mujoco.MjData(self.pm)
        # a position servo trails a moving target by damping / stiffness seconds; lead by that
        kp = self.m.actuator_gainprm[:, 0]
        self.lead = {side: np.array([(self.m.dof_damping[v] - self.m.actuator_biasprm[a, 2]) / kp[a] for a, v in
                                     zip(ctrl.aids[side], ctrl.dadr[side])]) for side in "rl"}
        self.solid = (self.m.geom_contype | self.m.geom_conaffinity) > 0

    # ------------------------------------------------------------------ collision checks
    def held_body(self, side):
        """The free body both fingers of `side` touch, or None."""
        m, d = self.m, self.d
        fl, fr = (m.body(f).id for f in g.FINGERS[side])
        touch = {fl: set(), fr: set()}
        for c in d.contact[: d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom_bodyid[a] in touch:
                    touch[m.geom_bodyid[a]].add(int(m.body_rootid[m.geom_bodyid[b]]))
        for b in touch[fl] & touch[fr]:
            j = m.body_jntadr[b]
            if b != 0 and j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                return b
        return None

    def begin(self, side, clearance, held="auto"):
        """Freeze the scene as it is now, for planning moves of `side`."""
        m, pm = self.m, self.pm
        self.side, self.clearance = side, clearance
        self.held = self.held_body(side) if isinstance(held, str) else held
        self.pd.qpos[:] = self.d.qpos
        arm = g.subtree(m, f"link_{side}1")
        item = set() if self.held is None else g.subtree(m, m.body(self.held).name)
        moving = np.isin(m.geom_bodyid, list(arm | item))
        # a pair is checked when a contype bit meets a conaffinity bit: moving parts against all
        pm.geom_contype[:] = np.where(self.solid & moving, 1, 0)
        pm.geom_conaffinity[:] = np.where(self.solid, 1, 0)
        pm.geom_margin[:] = np.where(moving, clearance, 0.0)
        self.group = np.zeros(m.nbody, int)  # 1 = arm, 2 = held item
        self.group[list(arm)] = 1
        self.robot = g.robot_bodies(m)
        self.group[list(item)] = 2
        self.fingers = {m.body(f).id for f in g.FINGERS[side]}
        self.hand = self.fingers | {m.body(f"link_{side}6").id}
        self.upper = {m.body(f"link_{side}{i}").id for i in (1, 2, 3)}
        self.outer = self.hand | item
        self.wrist = tuple(sorted(m.body(f"link_{side}{i}").id for i in (4, 6)))
        if self.held is not None:
            self.rel = g.grasp_transform(m, self.d, side, m.body(self.held).name)
            self.item_adr = m.jnt_qposadr[m.body_jntadr[self.held]]
        self.allow = {}
        self.turn_ends = None
        self.checks = 0

    def distances(self, q) -> dict:
        """{(body, body): distance} of everything nearer than the clearance with the arm at q."""
        pm, pd = self.pm, self.pd
        self.checks += 1
        pd.qpos[self.ctrl.qadr[self.side]] = q
        mujoco.mj_kinematics(pm, pd)
        if self.held is not None:
            p, R = g.tcp_pose(pm, pd, self.side)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (R @ self.rel[1]).ravel())
            pd.qpos[self.item_adr:self.item_adr + 3] = p + R @ self.rel[0]
            pd.qpos[self.item_adr + 3:self.item_adr + 7] = quat
            mujoco.mj_kinematics(pm, pd)
        mujoco.mj_comPos(pm, pd)
        mujoco.mj_collision(pm, pd)
        out = {}
        if (wrist := g.wrist_gap(pm, pd, self.side)) < self.clearance:
            out[self.wrist] = wrist
        n = pd.ncon
        if not n:
            return out
        pairs = pm.geom_bodyid[pd.contact.geom[:n]]
        for (a, b), dist in zip(pairs.tolist(), pd.contact.dist[:n].tolist()):
            if self.group[a] and self.group[b]:
                if self.group[a] != self.group[b] and (a in self.hand or b in self.hand):
                    continue  # the grip itself
                if self.group[a] == 2 and self.group[b] == 2 or {a, b} == self.fingers:
                    continue
                # Neighbouring links and the item sit close, so only real overlap counts. The hand
                # against the upper arm is another matter: brushing past jams the fingers on it.
                near = (a in self.upper) != (b in self.upper) and (a in self.outer or b in self.outer) or \
                    self.wrist[0] in (a, b) and (a in self.fingers or b in self.fingers)
                if dist > (g.SELF_ROOM if near else -0.002):
                    continue
            k = (a, b) if a < b else (b, a)
            out[k] = min(dist, out.get(k, 9.0))
        return out

    def free(self, q) -> bool:
        clear = self._clear(q)
        if clear and self.turn_ends is not None:
            R = self.pd.site_xmat[self.m.site(f"{self.side}_tcp").id].reshape(3, 3)
            return sum(_angle(R, E) for E in self.turn_ends) <= self.turn_max
        return clear

    def _clear(self, q) -> bool:
        return all(dist >= self.allow.get(k, self.clearance) for k, dist in self.distances(q).items())

    def segment_free(self, a, b) -> bool:
        n = int(np.ceil(np.max(np.abs((b - a) * self.scale)) / STEP))
        # coarse to fine, so that a blocked segment is found out early
        order = sorted(range(1, n), key=lambda k: -(k & -k))
        return all(self.free(a + (b - a) * k / n) for k in order)

    # ------------------------------------------------------------------------- planning
    def plan(self, side, q_goal, q_start=None, held="auto"):
        """Joint path [(6,), ...] from q_start (default: now) to q_goal, or None.
        `self.last` says how it went."""
        return self.plan_soon(side, q_goal, q_start, held)()

    def plan_soon(self, side, q_goal, q_start=None, held="auto"):
        """The same, started now: returns a function that waits for the path. `d` has to be as it will be when the move starts,
        but for the arm, whose start is q_start."""
        if not farm.helper:
            path = self._plan(side, q_goal, q_start, held)
            return lambda: path
        held = self.held_body(side) if isinstance(held, str) else held
        t = farm.submit(_plan_arm, (), dict(m=self.m, d=self.d, side=side, q_goal=q_goal, q_start=q_start, held=held, timeout=self.timeout,
                                            seed=self.seed, rng=self.rng), "plan", (), 2.0 + 4 * self.timeout)

        def path():
            out, now = t.result()
            self.begin(side, now.pop("clearance"), held)  # leaves this planner as if it had done the work, for timed() and move()
            self.__dict__.update(now)
            return out
        return path

    def _own(self, pair):
        """Both are parts of the robot, neither is what it holds."""
        return all(self.group[b] != 2 and b in self.robot for b in pair)

    def _plan(self, side, q_goal, q_start, held):
        t0 = time.time()
        q_goal = np.asarray(q_goal, float)
        q_start = self.d.qpos[self.ctrl.qadr[side]].copy() if q_start is None else np.asarray(q_start, float)
        jr = self.m.jnt_range[self.ctrl.jids[side]]
        q_start = np.clip(q_start, *jr.T)
        q_goal = np.clip(q_goal, *jr.T)
        self.last = dict(side=side, how="failed", why="")
        path = None
        has_item = (self.held_body(side) if isinstance(held, str) else held) is not None
        for clearance, limit_turn in TRIES_HELD if has_item else TRIES:
            self.begin(side, clearance, held)
            # what is already close at either end may stay that close (a hand resting on
            # the counter, an item standing on it), but no closer
            ends = {}
            Rs = []
            deep = {}
            for q in (q_start, q_goal):
                for k, dist in self.distances(q).items():
                    # an end pose where it touches itself is refused, unless it stands like that already
                    if q is q_goal and dist < 0 and dist < ends.get(k, 9.0) - 1e-4 and self._own(k):
                        deep[k] = dist
                    ends[k] = min(dist, ends.get(k, 9.0))
                Rs.append(g.tcp_pose(self.pm, self.pd, side)[1])
            deep.update({k: v for k, v in ends.items() if v < -0.012})
            if deep:
                self.last["why"] = "end pose hits: " + ", ".join(
                    f"{self.m.body(a).name}/{self.m.body(b).name} {-1000 * v:.0f} mm" for (a, b), v in deep.items())
                break
            own = {k for k in ends if self._own(k)}  # its own parts come no nearer than they start or end
            self.allow = {k: min(clearance, v - (0.0003 if k in own else 0.001)) for k, v in ends.items()}
            if limit_turn:
                self.turn_ends, self.turn_max = Rs, _angle(*Rs) + EXTRA_TURN
            if self.segment_free(q_start, q_goal):
                path, how = [q_start, q_goal], "direct"
            elif (over := self._over(q_start, q_goal, jr[0, 1])) is not None:
                path, how = over, "over"
            else:
                path, how = self._rrt(q_start, q_goal, jr), "planned"
                if path is not None:
                    path = self._shorten(path)
            if path is not None:
                self.last.update(how=how, why="", clearance=clearance, turn_limited=limit_turn)
                break
            self.last["why"] = "no path found in time"
        self.last.update(seconds=round(time.time() - t0, 3), held=None if self.held is None else self.m.body(self.held).name)
        return path

    def _over(self, a, b, top):
        """Lift straight up, move across, come straight down; the lowest height that is clear."""
        for h in np.arange(max(a[0], b[0]), top + 0.099, 0.1):
            h = min(h, top)
            up, down = np.r_[h, a[1:]], np.r_[h, b[1:]]
            if self.free(up) and self.free(down) and all(
                    self.segment_free(p, q) for p, q in ((up, down), (a, up), (down, b))):
                return [a, up, down, b]
        return None

    def _rrt(self, a, b, jr):
        from ompl import base as ob, geometric as og, util as ou

        global _SEEDED
        if not _SEEDED:  # OMPL takes one seed per process, before its first use
            ou.setLogLevel(ou.LogLevel.LOG_ERROR)
            ou.RNG.setSeed(self.seed + 1)
            _SEEDED = True
        n = len(a)
        space = ob.RealVectorStateSpace(n)
        bounds = ob.RealVectorBounds(n)
        for i in range(n):
            bounds.setLow(i, float(jr[i, 0] * self.scale[i]) - 1e-6)
            bounds.setHigh(i, float(jr[i, 1] * self.scale[i]) + 1e-6)
        space.setBounds(bounds)
        ss = og.SimpleSetup(space)
        ss.setStateValidityChecker(lambda s: bool(self.free(np.array([s[i] for i in range(n)]) / self.scale)))
        ss.getSpaceInformation().setStateValidityCheckingResolution(STEP / space.getMaximumExtent())
        s, e = space.allocState(), space.allocState()
        for i in range(n):
            s[i], e[i] = float(a[i] * self.scale[i]), float(b[i] * self.scale[i])
        ss.setStartAndGoalStates(s, e)
        planner = og.RRTConnect(ss.getSpaceInformation())
        planner.setRange(0.8)
        ss.setPlanner(planner)
        ss.solve(self.timeout * farm.slow)
        if not ss.haveExactSolutionPath():
            return None
        return [np.array([st[i] for i in range(n)]) / self.scale for st in ss.getSolutionPath().getStates()]

    def _length(self, path):
        return sum(np.linalg.norm((b - a) * self.scale) for a, b in zip(path[:-1], path[1:]))

    def _shorten(self, path, tries=60):
        """Replace pieces between random points of the path by straight ones where free."""
        path = [np.array(p) for p in path]
        for _ in range(tries):
            if len(path) < 3:
                break
            seg = np.array([np.linalg.norm((b - a) * self.scale) for a, b in zip(path[:-1], path[1:])])
            cum = np.r_[0, np.cumsum(seg)]
            t0, t1 = np.sort(self.rng.uniform(0, cum[-1], 2))
            i, j = (min(int(np.searchsorted(cum, t, "right")) - 1, len(seg) - 1) for t in (t0, t1))
            if i == j:
                continue
            p, q = (path[k] + (path[k + 1] - path[k]) * (t - cum[k]) / max(seg[k], 1e-9) for k, t in ((i, t0), (j, t1)))
            if self.segment_free(p, q):
                path = path[: i + 1] + [p, q] + path[j + 1:]
        return path

    # ------------------------------------------------------------------------ execution
    def timed(self, path, slow: float = 1.0, seconds: float = 0.0, corners: bool = True):
        """The path as joint targets for every simulation step: corners rounded where that
        stays clear, within the speed and acceleration limits, taking at least `seconds`."""
        pts = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            # at least 8 pieces: a short move in one piece starts and ends at rest in it, and crept along for up to 20 s
            n = max(8, int(np.ceil(np.max(np.abs((b - a) * self.scale)) / 0.02)))
            pts += [a + (b - a) * k / n for k in range(1, n + 1)]
        q = np.array(pts)
        if len(path) > 2 and corners:
            for w in (10, 5):  # moving average over 2w + 1 samples, narrower towards the ends
                r = np.array([q[k - h: k + h + 1].mean(0) for k in range(len(q)) for h in [min(w, k, len(q) - 1 - k)]])
                if all(self.free(x) for x in r[::2]):
                    q = r
                    break
        ds = np.linalg.norm(np.diff(q, axis=0) * self.scale, axis=1)
        q = q[np.r_[True, ds > 1e-9]]
        ds = ds[ds > 1e-9]
        if not len(ds):
            return path[-1][None]
        s = np.r_[0, np.cumsum(ds)]
        dq = np.gradient(q, s, axis=0) if len(q) > 2 else np.tile((q[1] - q[0]) / ds[0], (2, 1))
        ddq = np.gradient(dq, s, axis=0) if len(q) > 2 else np.zeros_like(dq)
        vmax, amax = self.V_MAX * slow, self.A_MAX * slow
        v = np.min(vmax / np.maximum(np.abs(dq), 1e-9), axis=1)
        v = np.minimum(v, np.sqrt(np.min(0.5 * amax / np.maximum(np.abs(ddq), 1e-9), axis=1)))
        acc = np.min(0.5 * amax / np.maximum(np.abs(dq), 1e-9), axis=1)
        v[0] = v[-1] = 0.0
        for k in range(1, len(v)):
            v[k] = min(v[k], np.sqrt(v[k - 1] ** 2 + 2 * acc[k - 1] * ds[k - 1]))
        for k in range(len(v) - 2, -1, -1):
            v[k] = min(v[k], np.sqrt(v[k + 1] ** 2 + 2 * acc[k + 1] * ds[k]))
        t = np.r_[0, np.cumsum(2 * ds / np.maximum(v[:-1] + v[1:], 1e-3))]
        t *= max(1.0, seconds / t[-1])
        # position within a segment is quadratic in time; sampling s(t) finely enough hides that
        ts = np.arange(self.m.opt.timestep, t[-1] + self.m.opt.timestep, self.m.opt.timestep)
        return np.stack([np.interp(ts, t, q[:, i]) for i in range(q.shape[1])], axis=1)

    def move(self, side, q_goal) -> bool:
        """Plan to q_goal and go there. False (without moving) if there is no path."""
        path = self.plan(side, q_goal)
        self.log.append(self.last)
        if path is None:
            return False
        traj = self.timed(path, self.HELD_SPEED if self.held is not None else 1.0)
        self._play(side, traj, path[0], path[-1])
        self.last["move_s"] = round(len(traj) * self.m.opt.timestep, 2)
        return True

    def line(self, side, q_goal, seconds: float = 0.0) -> bool:
        """Move the hand in a straight line to where q_goal puts it, for approaches, pushes and
        other moves meant to touch things: only the robot's own parts are checked, and it stops
        short of those. The arm bends
        on from where it is, so it may end in another pose than q_goal with the hand in the same
        place; switching over would swing the elbow through the item. False (without moving) if
        the arm can't follow the line."""
        from aharobot_utils import Controller

        m = self.m
        d2 = mujoco.MjData(m)
        d2.qpos[:] = self.d.qpos
        c2, adr = Controller(m, d2), self.ctrl.qadr[side]
        q0 = d2.qpos[adr].copy()
        d2.qpos[adr] = q_goal
        mujoco.mj_kinematics(m, d2)
        p1, R1 = g.tcp_pose(m, d2, side)
        d2.qpos[adr] = q0
        mujoco.mj_kinematics(m, d2)
        p0, R0 = g.tcp_pose(m, d2, side)
        turn = R0.T @ R1
        ang = np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))
        axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / 0.015, ang / 0.1))))
        path = [q0]
        for k in range(1, n + 1):
            R = R0 @ g.rot_about(axis, ang * k / n) if ang > 1e-4 else R0
            q, err = c2._ik_once(side, p0 + (p1 - p0) * k / n, False, 60, None, R)
            if err > 0.006 or np.abs(q[1:] - path[-1][1:]).max() > 0.5:
                return False
            d2.qpos[adr] = q
            path.append(q)
        path = path[:1 + g.own_way(m, self.d, side, path[1:])]  # never into the robot itself: it stops short instead
        if len(path) > 1:
            self._play(side, self.timed(path, 1.0, seconds, corners=False), path[0], path[-1])
        return True

    def park(self, side) -> bool:
        """Raise an arm that isn't needed to the top of its lift, out of the other one's way."""
        q = np.array([self.d.ctrl[a] for a in self.ctrl.aids[side]])
        q[0] = self.m.jnt_range[self.ctrl.jids[side][0], 1]
        return self.move(side, q)

    def _play(self, side, traj, q_start, q_goal):
        """Send joint targets, one per simulation step."""
        ctrl, m, d = self.ctrl, self.m, self.d
        aids, adr = ctrl.aids[side], ctrl.qadr[side]
        # keep the offset between command and position (sag under load), fading into the goal
        off = np.array([d.ctrl[a] for a in aids]) - q_start
        fade = np.linspace(1, 0, len(traj))[:, None]
        speed = np.gradient(traj, m.opt.timestep, axis=0) if len(traj) > 1 else np.zeros_like(traj)
        lim = m.actuator_ctrlrange[aids].T
        for q in traj + off * fade + speed * self.lead[side]:
            d.ctrl[aids] = np.clip(q, *lim)
            ctrl.step()
        for _ in range(int(0.5 / m.opt.timestep)):  # let slow joints catch up
            if np.max(np.abs(d.qpos[adr] - q_goal)) < 0.01:
                break
            ctrl.step()


@job()
def _plan_arm(m, d, side, q_goal, q_start, held, timeout, seed, rng):
    from aharobot_utils import Controller

    p = ArmPlanner(Controller(m, d), timeout, seed)
    p.rng = rng
    path = p._plan(side, q_goal, q_start, held)
    return path, {k: getattr(p, k) for k in ("rng", "last", "clearance", "allow", "turn_ends", "checks")} | dict(turn_max=getattr(p, "turn_max", 0.0))


def _angle(A, B) -> float:
    """Angle between two orientations (rad)."""
    return float(np.arccos(np.clip((np.sum(A * B) - 1) / 2, -1, 1)))


class Bumps:
    """An on_step callback that records when the arm of `side` presses (over 2 N) on the
    kitchen, the other arm or itself. Bodies named in `ignore` (the item) don't count;
    with fingers=False neither does what the fingers touch, for whole tasks, where they
    have to reach down to a counter."""

    def __init__(self, m, side="r", ignore=(), fingers=True):
        self.m = m
        self.arm = g.subtree(m, f"link_{side}1")
        self.fingers = {m.body(f).id for f in g.FINGERS[side]}
        self.skip = set().union(*(g.subtree(m, n) for n in ignore)) | (set() if fingers else self.fingers)
        self.reset()

    def reset(self):
        self.steps, self.force, self.pairs = 0, 0.0, {}

    def __call__(self, m, d):
        hit = False
        for i, (a, b) in enumerate(m.geom_bodyid[d.contact.geom[: d.ncon]].tolist()):
            if not (a in self.arm or b in self.arm) or {a, b} == self.fingers or a in self.skip or b in self.skip:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            if f[0] > 2.0:
                hit = True
                self.force = max(self.force, float(f[0]))
                k = f"{m.body(a).name}/{m.body(b).name}"
                self.pairs[k] = max(self.pairs.get(k, 0.0), round(float(f[0]), 1))
        self.steps += int(hit)
