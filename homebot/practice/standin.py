"""A simulated stand-in for the real robot, to test practice code before there is one.

StandIn implements robot_api.PracticeRobot for any robot in robot/aharobot/variants.py. The
session only gets it wrapped in OnlySensors. Referee looks at the simulator's truth after each
attempt and writes it next to the outcome the robot worked out, to see how often its sensor
checks are right. That is the only use of the truth.

The cloth is a coarse sheet of points (4 cm apart) that the fingers really touch and hold by
friction. It doesn't bend, stretch, slide or tangle like real laundry, and pieces pass through
themselves: good for finding mistakes in the code, no guide to how often grasps of real
laundry work.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

from .. import robot as hr  # noqa: E402
from ..robot import Controller, g  # noqa: E402
from .robot_api import PracticeRobot, Stopped  # noqa: E402
from .see import Frame  # noqa: E402,F401
from vision.camera import Camera, _turn  # noqa: E402  (see puts robot/ on the path)

CAMS = {"head": "head_cam", "right_wrist": "r_wrist_cam", "left_wrist": "l_wrist_cam"}
SIZE = (360, 640)  # as AhaRobot's cameras
OPTION = '<option integrator="discrete" timestep="0.002" cone="elliptic" impratio="5" solver="CG" iterations="30" tolerance="1e-5"/>'


def box(name, lo, hi, rgba=".8 .78 .74 1"):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    f = lambda v: " ".join(f"{x:.4f}" for x in v)  # noqa: E731
    return f'<geom name="{name}" type="box" pos="{f((lo + hi) / 2)}" size="{f((hi - lo) / 2)}" rgba="{rgba}" friction="0.8 0.01 0.001"/>'


def station_xml(s) -> str:
    (x0, y0), (x1, y1) = s.lo(), s.hi()
    more = np.array(s.options.get("goes_on", [0, 0]))  # a bed is bigger than the part in reach
    out = box(s.name, (x0, y0, 0), (x1 + more[0], y1 + more[1], s.floor))
    if s.rim is not None:
        t = 0.006
        for k, (lo, hi) in enumerate((((x0 - t, y0 - t), (x1 + t, y0)), ((x0 - t, y1), (x1 + t, y1 + t)),
                                      ((x0 - t, y0), (x0, y1)), ((x1, y0), (x1 + t, y1)))):
            out += box(f"{s.name}_wall{k}", (*lo, s.floor), (*hi, s.rim), ".75 .7 .6 1")
    return out


def cloth_xml(name, pos, euler, nx, ny, rgba, spacing=0.04) -> str:
    return (f'<flexcomp name="{name}" type="grid" dim="2" count="{nx} {ny} 1" spacing="{spacing} {spacing} {spacing}" '
            f'pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" euler="{euler[0]:.2f} {euler[1]:.2f} {euler[2]:.2f}" radius="0.004" '
            f'mass="{0.0012 * nx * ny:.3f}" rgba="{rgba}"><edge equality="true"/>'
            '<contact selfcollide="none" condim="4" friction="1.2 .01 .001" solref="0.005 1"/></flexcomp>')


def scene_xml(body: str, assets: str = "", defaults: str = "") -> str:
    return (f'<mujoco><compiler angle="radian" autolimits="true"/>{OPTION}<size memory="500M"/>'
            '<visual><global offwidth="1280" offheight="960"/></visual>'
            f'<default>{defaults}</default>'
            '<asset><texture name="wood" type="2d" builtin="flat" rgb1=".5 .42 .35" width="8" height="8"/>'
            f'<material name="wood" texture="wood"/>{assets}</asset><worldbody>'
            '<light pos="0.4 -0.8 2.8" dir="0 0.25 -1" diffuse="0.6 0.6 0.6"/><light pos="-0.5 0.8 2.6" dir="0.3 -0.3 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>'
            '<geom name="floor" type="plane" size="4 4 0.1" material="wood"/>'
            f'{body}</worldbody></mujoco>')


def laundry_scene(home, seed=0, pieces=3):
    """(scene, the same without laundry). Pieces of different sizes and colours, dropped crumpled into the first station."""
    rng = np.random.default_rng(seed)
    st = list(home.stations.values())
    colours = (".75 .25 .25 1", ".25 .35 .75 1", ".85 .8 .7 1", ".3 .6 .35 1", ".35 .35 .38 1")
    body = furniture = "".join(station_xml(s) for s in st)
    for k in range(pieces):
        nx, ny = rng.integers(6, 12), rng.integers(6, 12)
        xy = np.asarray(st[0].center) + rng.uniform(-0.05, 0.05, 2)
        body += cloth_xml(f"cloth{k}", (*xy, st[0].top + 0.12 + 0.12 * k), rng.uniform([-1.3, -1.3, -3], [1.3, 1.3, 3]), nx, ny,
                          colours[k % len(colours)])
    return scene_xml(body), scene_xml(furniture)


def _compose(a, rel):
    """The place `rel` as seen from `a`, both (x, y, yaw)."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return float(a[0] + c * rel[0] - s * rel[1]), float(a[1] + s * rel[0] + c * rel[1]), float(a[2] + rel[2])


def _between(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    x, y = b[0] - a[0], b[1] - a[1]
    return c * x + s * y, -s * x + c * y, b[2] - a[2]


class StandIn(PracticeRobot):
    # Places to stand tried for one end of one grasp. Counted, not timed, so that a slow computer finds
    # the same ones: of 1674 found for the stock arms' mug grasps, none needed more than 22.
    search_spots = 24
    effort_stop = (0.98, 2.0)  # stop when a motor is at this share of its limit for this long (s)

    def __init__(self, scene, robot="tall_stock_gripper", base=(0, 0, 0), seed=0, prepare=None, perfect_camera=False,
                 keep_out=None, size=SIZE):
        """scene: (MJCF of everything, MJCF of only the furniture). The second is the map the
        motion planner gets, so it can't use where the laundry or the dish really is.
        prepare(m, d) sets joints of the furniture (a rack pulled out) in both."""
        self.m, self.d = self._load(scene[0], robot, base, prepare)
        mp, dp = self._load(scene[1], robot, base, prepare)
        self.planner = hr.AhaRobotSim(mp, dp, keep_out=keep_out)
        self._same = [(self.m.joint(j).qposadr[0], mp.joint(j).qposadr[0]) for j in range(mp.njnt)
                      for j in [mp.joint(j).name] if mp.jnt_type[mp.joint(j).id] != mujoco.mjtJoint.mjJNT_FREE]
        self._same_ctrl = [(self.m.actuator(n).id, a) for a in range(mp.nu) for n in [mp.actuator(a).name]]
        self.name = robot
        self.calls = {}  # callback -> [period, next time]
        self.at_limit, self._q_was = {}, {}
        self._stood = {"right": [], "left": []}
        self.guard, self._n = False, 0
        self.sim = hr.AhaRobotSim(self.m, self.d, on_step=self._step, keep_out=keep_out)
        self.sim._guard = self._no_self_touch
        self.max_opening = self.sim.max_opening
        self.cams = {c: Camera(self.m, n, size, seed=seed + k, perfect=perfect_camera) for k, (c, n) in enumerate(CAMS.items())}
        self._pic = mujoco.Renderer(self.m, *size)
        self.size, self._self = size, None  # the second: made when first needed
        self.film = None  # (camera, list) to collect pictures for a video of the scene
        self._film_t = 0.0

    @staticmethod
    def _load(xml, robot, base, prepare):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = hr.attach_aharobot(xml, robot=robot)
        d = mujoco.MjData(m)
        if prepare:
            prepare(m, d)
        hr.set_home(m, d, base, robot)
        return m, d

    # ------------------------------------------------------------ the planner's own model
    def _sync(self, hand=None):
        """Tell the planner where the robot is (joint readings, commands, odometry)."""
        pl = self.planner
        for a, b in self._same:
            pl.d.qpos[b] = self.d.qpos[a]
        for a, b in self._same_ctrl:
            pl.d.ctrl[b] = self.d.ctrl[a]
        pl.parked = set(self.sim.parked) - {hand}
        return pl

    def _no_self_touch(self, qs):
        self._sync()._guard(qs)

    # ------------------------------------------------------------ clockwork
    def _step(self, m, d):
        t = d.time
        for cb, c in list(self.calls.items()):
            if t >= c[1]:
                c[1] = t + c[0]
                cb()
        if self.film and t >= self._film_t:
            self._film_t = t + 0.1
            self._pic.update_scene(d, self.film[0])
            self.film[1].append(self._pic.render().copy())
        self._n += 1
        if self.guard and self._n % 10 == 0:
            at = self.sim.joint_state()[0]
            for q, (n, e) in zip(at, self.sim.joint_effort().items()):  # what a real driver reads as servo load
                was, self._q_was[n] = self._q_was.get(n, q), q
                # a slow lift pushes with all it has on every long move: only a motor that gets nowhere is stuck
                held = abs(e) >= self.effort_stop[0] and abs(q - was) < 0.02 * 10 * m.opt.timestep
                self.at_limit[n] = self.at_limit.get(n, 0.0) + 10 * m.opt.timestep if held else 0.0
                if self.at_limit[n] > self.effort_stop[1]:
                    self.at_limit.clear()
                    self.stop()
                    raise Stopped(f"{n} motor at its limit for {self.effort_stop[1]:.0f} s")

    def every(self, hz, callback):
        if hz:
            self.calls[callback] = [1.0 / hz, self.d.time]
        else:
            self.calls.pop(callback, None)

    # ------------------------------------------------------------ moving
    def _follow(self, d2, hand, pose, start):
        """Joint targets along the straight line from `start` to `pose`, each found from the
        one before. (Solving every point afresh lets the new arms hop between a high lift with
        a bent arm and a low lift with a straight one, in the middle of a grasp.)"""
        m, c = self.planner.m, Controller(self.planner.m, d2)
        side = hr.SIDE[hand]
        n = int(np.clip(np.linalg.norm(np.asarray(pose[0]) - start[0]) / 0.04, 1, 14))
        out = []
        for k in range(1, n + 1):
            p, R = start[0] + (np.asarray(pose[0]) - start[0]) * k / n, hr.slerp(start[1], np.asarray(pose[1], float), k / n)
            q, err = c._ik_once(side, p, False, 150, None, R)
            if err > 0.008:
                return None
            d2.qpos[c.qadr[side]] = q
            out.append(q)
        return out

    def _free(self, d2, hand):
        """Clear of the furniture and of itself, except the fingertips, which may brush."""
        pl = self.planner
        mujoco.mj_kinematics(pl.m, d2)
        mujoco.mj_collision(pl.m, d2)
        if g.robot_collisions(pl.m, d2, [hr.PROBE], touch_ok=g.FINGERS[hr.SIDE[hand]], touch_tol=0.004, self_collide=True):
            return False
        return pl.self_room(d2)[0] > hr.SELF_ROOM

    def reachable(self, hand, poses, base=None):
        pl = self._sync(hand)
        d2 = mujoco.MjData(pl.m)
        d2.qpos[:] = pl.d.qpos
        if base is not None:
            g._set_base(pl.m, d2, *base)
        c, side = Controller(pl.m, d2), hr.SIDE[hand]
        q, err = c.ik_pose(side, *poses[0], iters=150)
        d2.qpos[c.qadr[side]] = q
        if err > 0.006 or not self._free(d2, hand):
            return False
        for a, b in zip(poses, poses[1:]):
            line = self._follow(d2, hand, b, a)
            if line is None:
                return False
            for q in line:
                d2.qpos[c.qadr[side]] = q
                if not self._free(d2, hand):
                    return False
        return True

    def stand_for(self, hand, poses, near):
        heading = np.arctan2(*poses[-1][1][[1, 0], 2]) if np.hypot(*poses[-1][1][:2, 2]) > 0.3 else 0.0
        at = (*poses[-1][0][:2], heading)
        out = self._sync(hand).keep_out or (lambda *b: False)
        for rel in self._stood[hand][-6:][::-1]:  # what worked before, as seen from the hand
            b = _compose(at, rel)
            if not out(*b) and self.reachable(hand, poses, b):
                return b
        pl = self._sync(hand)
        left = [self.search_spots]

        def refuse(*b):  # with none left every further spot is refused: another grasp is a better bet
            if left[0] <= 0 or out(*b):
                return True
            left[0] -= 1
            return False

        search = dict(near=near, keep_out=refuse)
        level = abs(poses[-1][1][2, 2]) < 0.9
        plan = None
        if pl.ctrl.pitch_arm and level:  # it reaches level poses only in the plane of its arm, but for luck
            plan = g.plan_base(pl.m, pl.d, hr.SIDE[hand], poses, radii=(), **search)
        else:
            plan = g.plan_base(pl.m, pl.d, hr.SIDE[hand], poses, **search)
        if plan is None:
            return None
        base = tuple(float(v) for v in plan.base)
        self._stood[hand].append(_between(at, base))
        return base if self.reachable(hand, poses, base) else None  # the lines between the poses, too

    def route(self, start, goal, hand=None, poses=None):
        if np.hypot(goal[0] - start[0], goal[1] - start[1]) < 0.01 and abs(hr._wrap(goal[2] - start[2])) < 0.02:
            return True
        pl = self._sync(hand)
        g._set_base(pl.m, pl.d, *start)
        if hand:
            # through the same poses as the hand will go: the arm can end up bent another way
            d2 = mujoco.MjData(pl.m)
            d2.qpos[:] = pl.d.qpos
            q = pl.ctrl.ik_pose(hr.SIDE[hand], *poses[0], iters=150)[0]
            for a, b in zip([None, *poses], poses):
                if a is not None:
                    line = self._follow(d2, hand, b, a)
                    if line is None:
                        return False
                    q = line[-1]
                d2.qpos[pl.ctrl.qadr[hr.SIDE[hand]]] = q
            pl.d.qpos[pl.ctrl.qadr[hr.SIDE[hand]]] = q
        mujoco.mj_forward(pl.m, pl.d)
        return pl.path_to(*goal) is not None

    def move(self, hand, pose, seconds=1.5, straight=True):
        s, side = self.sim, hr.SIDE[hand]
        c = s.ctrl
        s.parked.discard(hand)
        pl = self._sync()
        d2 = mujoco.MjData(pl.m)
        d2.qpos[:] = pl.d.qpos
        for a, q in zip(c.aids[side], pl.ctrl.qadr[side]):  # from the last command, not from where it sags to
            d2.qpos[q] = self.d.ctrl[a]
        mujoco.mj_kinematics(pl.m, d2)
        line = self._follow(d2, hand, pose, g.tcp_pose(pl.m, d2, side)) if straight else None
        if line is None:
            line = [pl.ctrl.ik_pose(side, *pose, iters=150)[0]]
        self.guard = True
        try:
            for q in line:
                self._no_self_touch({hand: q})
                s.move_joint_targets({hand: q}, seconds / len(line))
            for _ in range(20):  # the lift is slow and may still be on its way
                if np.abs(self.d.qpos[c.qadr[side]] - line[-1])[0] < 0.004:
                    break
                s.wait(0.1)
            p, _ = s.tcp_pose(hand)
            off = np.asarray(pose[0]) - p
            if 0.0015 < np.linalg.norm(off) < 0.03:  # take out the sag once, as the encoders show it
                d2.qpos[pl.ctrl.qadr[side]] = line[-1]
                q, err = Controller(pl.m, d2)._ik_once(side, pose[0] + off, False, 150, None, np.asarray(pose[1], float))
                if err < 0.01:
                    s.move_joint_targets({hand: q}, 0.3)
            return float(np.linalg.norm(np.asarray(pose[0]) - s.tcp_pose(hand)[0]))
        except hr.SelfContactRefused as e:
            raise Stopped(f"the arms would touch: {e}") from None
        finally:
            self.guard = False
            self.at_limit.clear()

    on_open = None  # called with the hand's name just before it opens (for a referee)

    def open_hand(self, hand, opening):
        if self.on_open:
            self.on_open(hand)
        self.sim.set_gripper(hand, min(opening, self.max_opening), 0.5)

    def close_hand(self, hand):
        return self.sim.close_gripper(hand)

    def rest(self):
        s = self.sim
        s._arm_path_clear = lambda hand, way, n=8, base=None, **more: self._sync()._arm_path_clear(hand, way, n, base, **more)
        busy = [h for h in s.hands if h not in s.parked]
        for h in busy:
            if not s.park(h):  # not clear from here: straight up first
                p, R = s.tcp_pose(h)
                try:
                    s.move_hands({h: (np.r_[p[:2], p[2] + 0.25], R)}, 1.5, steps=5)
                except hr.SelfContactRefused:
                    pass
                s.park(h)

    def drive(self, base):
        for _ in range(3):  # plan again if a leg ends early
            now = self.base()
            if np.hypot(base[0] - now[0], base[1] - now[1]) < 0.01 and abs(hr._wrap(base[2] - now[2])) < 0.02:
                return True
            pl = self._sync()
            path = pl.path_to(*base)
            if path is None and pl.keep_out and pl.keep_out(*now):  # was pushed to where it shouldn't stand: let it out again
                strict = pl.keep_out
                pl.keep_out = lambda x, y, yaw: np.hypot(x - now[0], y - now[1]) > 0.15 and strict(x, y, yaw)
                try:
                    path = pl.path_to(*base)
                finally:
                    pl.keep_out = strict
            if path is None:
                return False
            self.sim.planned = {}
            if not any(self.sim._drive_leg(*leg) for leg in path):  # a leg returns why it stopped, or None
                return True
        return False

    def wait(self, seconds):
        self.sim.wait(seconds)

    def stop(self):
        for s in "rl":
            for a, q in zip(self.sim.ctrl.aids[s], self.sim.ctrl.qadr[s]):
                self.d.ctrl[a] = self.d.qpos[q]
        self.sim.planned = {}

    def remember_laundry(self):
        """From now on person_helps() puts the laundry back as it lies now."""
        m, d = self.m, self.d
        j = [k for k in range(m.njnt) if m.body(m.jnt_bodyid[k]).name.startswith("cloth")]
        q = m.jnt_qposadr[j]
        was = d.qpos[q].copy()

        def person_helps():
            for hand in self.hands:
                self.open_hand(hand, self.max_opening)
            self.rest()
            d.qpos[q] = was
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            self.wait(0.5)

        self.person_helps = person_helps

    # ------------------------------------------------------------ sensing
    def hand_pose(self, hand):
        p, R = self.sim.tcp_pose(hand)
        return p.copy(), R.copy()

    def opening(self, hand):
        return self.sim.gripper_opening(hand)

    def base(self):
        return self.sim.base_pose()

    def now(self):
        return float(self.d.time)

    def joints(self):
        q, c = self.sim.joint_state()
        e = self.sim.joint_effort()
        return dict(measured=q, commanded=c, effort=np.array(list(e.values())), names=list(e))

    def look(self, camera):
        return self.cams[camera].see(self.d)

    def outline(self, camera):
        """From the planner's model, which knows the joint angles but not the laundry, seen from
        where the robot believes its camera is."""
        pl = self._sync()
        m, d = pl.m, pl.d
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        if self._self is None:
            # no edge smoothing for object numbers: some graphics drivers blend neighbouring ones into wrong numbers
            smooth, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
            self._self = mujoco.Renderer(m, *self.size)
            m.vis.quality.offsamples = smooth
            self._self.enable_segmentation_rendering()
        k, c = m.camera(CAMS[camera]).id, self.cams[camera]
        R = d.cam_xmat[k].reshape(3, 3) * [1, -1, -1]  # the error is in the camera's axes, see Camera.see
        d.cam_xpos[k] += R @ c.dp
        d.cam_xmat[k] = (R @ _turn(c.dr) * [1, -1, -1]).ravel()
        self._self.update_scene(d, CAMS[camera])
        seg = self._self.render()
        own = m.body_rootid[m.geom_bodyid] == m.body_rootid[m.site_bodyid[m.site("r_tcp").id]]
        return (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.append(own, False)[seg[..., 0]]

    def picture(self, camera):
        self._pic.update_scene(self.d, CAMS[camera])
        return self._pic.render().copy()


def audience(task):
    """A camera for a video of the scene from outside."""
    c = mujoco.MjvCamera()
    look = dict(laundry=((0.3, 0, 0.6), 2.0, 145, -28), dishes=((-0.35, -0.15, 0.75), 2.1, 60, -28))[task]
    c.lookat[:], c.distance, c.azimuth, c.elevation = look
    return c


class LaundryReferee:
    """Whether the hand really brought something: a piece hung from it, was still between its
    fingers when it opened over the goal, and ended up there. A piece that fell on the way and
    happened to land at the goal is reported as `fell_there`, not as worked: the grasp didn't last."""

    in_fingers = 0.05  # m from the fingertips: up to 0.03 seen when held, 0.07 and more when lost

    def __init__(self, robot: StandIn, home):
        self.r, self.st = robot, home.stations
        self.was, self.low, self.lifted, self.let_go = self.where(), self.height(), set(), []
        robot.every(5, self.watch)
        robot.on_open = self.opens

    def height(self):
        m, z = self.r.m, self.r.d.flexvert_xpos[:, 2]
        return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f): float(z[m.flex_vertadr[f]:][: m.flex_vertnum[f]].mean()) for f in range(m.nflex)}

    def watch(self):
        """Which pieces really hung from a hand: one can also slide across by itself, or be pushed."""
        self.lifted |= {n for n, z in self.height().items() if z > self.low[n] + 0.08}

    def near(self, p):
        """Distance (m) from a point to each piece."""
        m, x = self.r.m, self.r.d.flexvert_xpos
        return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f): float(np.linalg.norm(x[m.flex_vertadr[f]:][: m.flex_vertnum[f]] - p, axis=1).min()) for f in range(m.nflex)}

    def opens(self, hand):
        self.watch()
        p, _ = self.r.hand_pose(hand)
        if any(d < self.in_fingers for n, d in self.near(p).items() if n in self.lifted):
            self.let_go.append(p[:2])

    def where(self):
        m, d = self.r.m, self.r.d
        out = {}
        for f in range(m.nflex):
            v = d.flexvert_xpos[m.flex_vertadr[f]:][: m.flex_vertnum[f]]
            share = {n: float(s.inside(v[:, :2], -0.03).mean()) for n, s in self.st.items()}
            best = max(share, key=share.get)
            out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f)] = (best if share[best] > 0.4 else "elsewhere", v.mean(0).round(3).tolist(), share)
        return out

    def __call__(self, attempt):
        now = self.where()
        moved = [n for n in now if now[n][0] != self.was[n][0]]
        shifted = [n for n in now if np.linalg.norm(np.subtract(now[n][1], self.was[n][1])) > 0.06]
        dst = attempt["move"]["dst"]
        # a piece that hung over the edge and now lies further in counts too
        came = [n for n in now if now[n][2][dst] - self.was[n][2][dst] > 0.15]
        arrived = bool(self.lifted & set(came)) or attempt["move"]["src"] == dst  # within one place: set down is enough
        brought = any(self.st[dst].inside(p) for p in self.let_go)
        lifted = sorted(self.lifted)
        self.was, self.low, self.lifted, self.let_go = now, self.height(), set(), []
        return dict(worked=arrived and brought, fell_there=bool(lifted) and arrived and not brought, lifted=lifted, moved=moved, shifted=shifted, where={n: v[0] for n, v in now.items()})


def dish_stand_in(home, item, robot, seed=0, start=None):
    """The kitchen of sim/dish_unloading with one dish on the counter, as a person would put
    it there. start: (position, rotation) instead of a random place on the counter."""
    from . import dishes as D

    scene, spec = D.scene, D.ITEM_TYPES[item]
    rng = np.random.default_rng(seed)
    lay = next(la for la in (scene.sample_layout(k) for k in range(50)) if any(i.type == item for i in la.to_unload))
    it = next(i for i in lay.to_unload if i.type == item)
    it.name = item
    c = home.stations["counter"]

    def somewhere():
        lo, hi = c.lo() + 0.1, c.hi() - 0.1
        xy = rng.uniform(lo, np.maximum(hi, lo))
        a = rng.uniform(-0.5, 0.5)
        z = c.floor + 0.002
        if spec.kind == "plate":
            xy[0], xy[1], z = rng.uniform(c.lo()[0] + 0.15, c.hi()[0] - 0.15), c.lo()[1] + spec.dims[0] - D.Dishes.overhang, z + spec.dims[1] / 2
        elif spec.kind == "cutlery":
            z += 0.007
        return np.r_[xy, z], g.rot_about([0, 0, 1], a)

    start = start or somewhere()
    it.pos, it.quat = np.asarray(start[0], float), np.zeros(4)
    mujoco.mju_mat2Quat(it.quat, np.asarray(start[1], float).ravel())
    it.where = "counter"
    lay.items = [it]
    full = scene.build_mjcf(lay, gripper=False)
    lay.items = []
    out = "lower_rack_slide" if D.KIND_RACK[spec.kind] == "lower" else "upper_rack_slide"

    def prepare(m, d):
        d.qpos[m.joint(out).qposadr[0]] = scene.RACK_OUT_Q

    r = StandIn((full, scene.build_mjcf(lay, gripper=False)), robot, home.options.get("look_from", home.base), seed, prepare,
                keep_out=_kitchen_keep_out(scene), size=(720, 1280))
    r.rest()
    a = r.m.jnt_qposadr[r.m.body(item).jntadr[0]]
    q = r.d.qpos[a:a + 3].copy()
    r.d.qpos[a:a + 3] = [0, 3, 0.2]  # the counter before the person puts the dish there
    mujoco.mj_forward(r.m, r.d)
    r.empty_counter = r.look("head")
    r.d.qpos[a:a + 3] = q
    r.d.qvel[:] = 0
    mujoco.mj_forward(r.m, r.d)
    r.wait(0.8)

    def person_helps():
        """Free the hands and set the dish on the counter again."""
        for hand in r.hands:
            r.open_hand(hand, r.max_opening)
        r.rest()
        p, R = somewhere()
        r.d.qpos[a:a + 3] = p
        mujoco.mju_mat2Quat(r.d.qpos[a + 3:a + 7], np.asarray(R, float).ravel())
        r.d.qvel[:] = 0
        mujoco.mj_forward(r.m, r.d)
        r.wait(0.8)

    r.person_helps = person_helps
    return r


def _kitchen_keep_out(scene):
    """Where the chassis may not stand: under the counter's front or over the open door."""
    import variants

    door = (scene.DW_X[0] - 0.03, scene.DW_X[1] + 0.03, -0.64)
    a, b = np.meshgrid(np.linspace(*variants.CHASSIS[0], 6), np.linspace(*variants.CHASSIS[1], 5))

    def blocked(x, y, yaw):
        px = x + np.cos(yaw) * a - np.sin(yaw) * b
        py = y + np.sin(yaw) * a + np.cos(yaw) * b
        return bool((py > -0.01).any() or ((px > door[0]) & (px < door[1]) & (py > door[2])).any())

    return blocked


class DishReferee:
    """Whether the dish really is where it was meant to go."""

    def __init__(self, robot: StandIn, item, home):
        self.r, self.item, self.home = robot, item, home

    def __call__(self, attempt):
        m, d = self.r.m, self.r.d
        b = m.body(self.item).id
        p, R = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        if attempt.get("chosen") is None:
            return dict(worked=False, pos=p.round(4).tolist())
        gp, gR = attempt["considered"][attempt["chosen"]]["info"]["goal"]
        gp, gR = np.asarray(gp), np.asarray(gR)
        k = 0 if attempt["evidence"] is not None and self.item in ("fork", "spoon", "teaspoon", "table_knife", "chef_knife") else 2
        off = float(np.linalg.norm(p - gp))
        tip = float(np.degrees(np.arccos(np.clip(R[:, k] @ gR[:, k], -1, 1))))
        if self.item.endswith("plate"):
            tip = min(tip, 180 - tip)
        if self.item.endswith("plate") and abs(gR[2, 2]) < 0.7:  # rolling along its slot is fine
            off = float(np.hypot((p - gp) @ gR[:, 2], p[2] - gp[2]))
            room = 0.025  # half way to the next slot
        else:
            room = 0.06 if attempt["move"]["dst"] == "rack" else 0.08
        return dict(worked=bool(off < room and tip < 40), off_mm=round(1000 * off, 1), tipped_deg=round(tip, 1), pos=p.round(4).tolist())
