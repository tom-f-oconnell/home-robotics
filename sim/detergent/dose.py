"""One dose of liquid detergent: press the jug's tap, take the cup from under it, bring it to the washer and pour.

    MUJOCO_GL=egl python sim/detergent/dose.py --washer front,top --mp4 /tmp/out     # both designs, washer 1.2 m away
    python sim/detergent/dose.py --washer front --holder                             # the cup rides in the tray's holder

The jug stays where it is. It has a push-button tap in front, over a spot for the measuring cup. The left hand presses the button,
the right hand does the rest and puts the empty cup back under the tap.

Real contact and friction, nothing is welded. Assumed or left out:

* the detergent is 40 slippery balls of 14 mm (about 95 ml of liquid), in the cup from the start: the button is really pressed,
  but nothing flows. Balls show whether a move spills and where a pour lands, not how thick liquid clings to the cup;
* "needs free" is worked out for a real liquid from how the cup tilts and speeds up: the height of rim the liquid must leave;
* the button takes 15 N and 8 mm, the cup is 7 cm high and 6 cm wide inside (guesses), the fingers press with at most 10 N;
* the washer's lid is up, or its detergent drawer already pulled out. Positions come from the simulator.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "robot" / "aharobot")]
warnings.filterwarnings("ignore")
import grasping as g  # noqa: E402
import variants  # noqa: E402
from self_check import judge  # noqa: E402

X, Y, Z = np.eye(3)
S, O = "r", "l"  # the hand for the cup, the hand for the button
R_IN, WALL, TALL = 0.029, 0.002, 0.070  # m, the cup
GRIP = 0.040  # m, where the fingers hold it, over its bottom
BALLS, BALL = 40, 0.007
CUP_Y = 0.06  # behind the shelf's front edge
WASHER_X = 1.2
PRESS = 18.0  # N more on the lift than in the air: the button's 15 N and a bit, so it is at its stop
SPILL = np.degrees(np.arctan((TALL - 0.034) / R_IN))
HOLDER = np.array([-0.03, -0.21])  # on the tray's right wing


def cup_xml(pos, balls=True, quat="1 0 0 0"):
    n = 12
    w = (R_IN + WALL) * np.tan(np.pi / n)
    walls = "".join(
        f'<geom type="box" size="{WALL / 2} {w} {TALL / 2}" pos="{(R_IN + WALL / 2) * np.cos(a)} {(R_IN + WALL / 2) * np.sin(a)} {TALL / 2}" '
        f'euler="0 0 {np.degrees(a)}" mass="0.0018" rgba="0.2 0.5 0.9 0.45" friction="1 0.01 0.0005" condim="4"/>' for a in 2 * np.pi * np.arange(n) / n)
    out = (f'<body name="cup" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat}"><freejoint/><geom type="cylinder" size="{R_IN + WALL} 0.0015" pos="0 0 0.0015" mass="0.004" '
           f'rgba="0.2 0.5 0.9 0.6" friction="0.5 0.01 0.0005"/>{walls}</body>')
    if balls:
        for i in range(BALLS):
            ring, k = divmod(i, 7)
            r, a = (0.0, 0) if k == 6 else (0.0185, k * np.pi / 3 + ring * 0.5)
            out += (f'<body name="ball{i}" pos="{pos[0] + r * np.cos(a)} {pos[1] + r * np.sin(a)} {pos[2] + 0.011 + ring * 0.0125}"><freejoint/>'
                    f'<geom type="sphere" size="{BALL}" mass="0.0024" rgba="0.1 0.3 0.9 1" friction="0.02 0.0005 0.00001" condim="3" solref="0.006 1"/></body>')
    return out


def scene(a):
    h = a["tap_h"]
    box = lambda n, lo, hi, rgba, extra="": (  # noqa: E731
        f'<geom name="{n}" type="box" pos="{(lo[0] + hi[0]) / 2} {(lo[1] + hi[1]) / 2} {(lo[2] + hi[2]) / 2}" '
        f'size="{(hi[0] - lo[0]) / 2} {(hi[1] - lo[1]) / 2} {(hi[2] - lo[2]) / 2}" rgba="{rgba}" {extra}/>')
    wood, jug, white = "0.75 0.7 0.62 1", "0.9 0.35 0.1 1", "0.93 0.93 0.95 1"
    shelf = box("shelf", (-0.50, 0, h - 0.02), (0.25, 0.35, h), wood)
    jug_ = (box("riser", (-0.14, 0.11, h), (0.14, 0.35, h + 0.07), wood)
           + box("jug", (-0.125, 0.12, h + 0.07), (0.125, 0.33, h + 0.37), jug) + box("tap", (-0.012, 0.045, h + 0.09), (0.012, 0.12, h + 0.12), "0.9 0.9 0.9 1")
           + f'<body name="button" pos="0 {CUP_Y} {h + 0.135}"><joint name="button" type="slide" axis="0 0 -1" range="0 0.008" limited="true" stiffness="600" springref="-0.017" damping="8"/>'
             f'<geom name="button" type="cylinder" size="0.013 0.006" mass="0.02" rgba="0.1 0.6 0.3 1" friction="0.8"/></body>')
    # jug and washer are bodies of their own, so that they can stand elsewhere than the robot thinks
    tap = f'{shelf}<body name="jug" pos="0 {CUP_Y} {h}"><frame pos="0 {-CUP_Y} {-h}">{jug_}</frame></body>'
    x, t = WASHER_X, 0.004
    if a["washer"] == "drum":  # front loader, door open: a round hole of 38 cm, 60 cm up, and an emptied drum behind it
        zc, ro, rd, y0, y1 = 0.60, 0.19, 0.27, 0.10, 0.60
        w = (box("w0", (x - 0.345, 0, zc + ro), (x + 0.345, 0.7, 0.98), white) + box("w1", (x - 0.345, 0, 0), (x + 0.345, 0.7, zc - rd - 0.02), white)
             + box("w2", (x - 0.345, 0, zc - rd - 0.02), (x - rd - 0.02, 0.7, zc + ro), white) + box("w3", (x + rd + 0.02, 0, zc - rd - 0.02), (x + 0.345, 0.7, zc + ro), white)
             + box("back", (x - rd, y1, zc - rd), (x + rd, y1 + 0.02, zc + ro), "0.6 0.6 0.65 1"))
        n = 24
        for k in range(n):
            q = 2 * np.pi * (k + 0.5) / n
            for r0, r1, a0, a1, c in ((rd, rd + 0.02, y0, y1, "0.6 0.6 0.65 0.5"), (ro, rd + 0.02, 0.0, y0, "0.4 0.4 0.42 1")):  # drum, door seal
                if zc + r1 * np.sin(q) < 0.98:
                    w += (f'<geom type="box" size="{(r1 - r0) / 2} {(a1 - a0) / 2} {r1 * np.tan(np.pi / n)}" euler="0 {-np.degrees(q)} 0" rgba="{c}" '
                          f'pos="{x + (r0 + r1) / 2 * np.cos(q)} {(a0 + a1) / 2} {zc + (r0 + r1) / 2 * np.sin(q)}"/>')
        if a.get("clothes"):  # 15 cm of wet or dry clothes, as a block
            w += box("clothes", (x - 0.2, y0, zc - rd), (x + 0.2, y1, zc - rd + 0.15), "0.5 0.6 0.5 1")
        aim, inside = np.array([x, 0.30, zc - rd]), (x - rd, 0.0, zc - rd - 0.02, x + rd, y1, zc + rd)
    elif a["washer"] == "front":  # detergent drawer pulled out 20 cm, 12 x 18 cm inside, rim at 0.90 m
        dx, top = x - 0.22, 0.90
        lo, hi = (dx - 0.06, -0.19), (dx + 0.06, -0.01)
        w = box("washer", (x - 0.345, 0, 0), (x + 0.345, 0.7, 0.98), white) + box("d0", (*lo, top - 0.07), (*hi, top - 0.066), "0.6 0.7 0.8 1")
        w += box("d1", (lo[0] - t, lo[1], top - 0.07), (lo[0], hi[1], top), "0.6 0.7 0.8 1") + box("d2", (hi[0], lo[1], top - 0.07), (hi[0] + t, hi[1], top), "0.6 0.7 0.8 1")
        w += box("d3", (lo[0] - t, lo[1] - t, top - 0.07), (hi[0] + t, lo[1], top), "0.6 0.7 0.8 1")
        aim, inside = np.array([dx, -0.10, top]), (*lo, top - 0.08, *hi, top)
    else:  # top loader: tub opening 44 x 38 cm, rim at 0.98 m, lid up at the back
        top = 0.98
        lo, hi = (x - 0.22, 0.08), (x + 0.22, 0.46)
        w = (box("w0", (x - 0.345, 0, 0), (x + 0.345, lo[1], top), white) + box("w1", (x - 0.345, hi[1], 0), (x + 0.345, 0.7, top), white)
             + box("w2", (x - 0.345, lo[1], 0), (lo[0], hi[1], top), white) + box("w3", (hi[0], lo[1], 0), (x + 0.345, hi[1], top), white)
             + box("tub", (lo[0], lo[1], 0.3), (hi[0], hi[1], 0.35), "0.6 0.6 0.65 1") + box("lid", (x - 0.25, 0.50, top), (x + 0.25, 0.52, top + 0.4), white))
        aim, inside = np.array([x, 0.20, top]), (*lo, 0.3, *hi, top)
    w = f'<body name="washer" pos="{x} 0 0"><frame pos="{-x} 0 0">{w}</frame></body>'
    if a.get("eyes"):  # the room, for the robot to find itself by
        w += box("wall", (-1.6, 0.72, 0), (3.0, 0.76, 2.4), "0.86 0.86 0.82 1") + box("cabinet", (x + 0.80, 0.10, 0), (x + 1.50, 0.72, 0.90), "0.72 0.66 0.58 1")
        w += box("cupboard", (-1.5, 0.35, 1.75), (-0.75, 0.72, 2.3), "0.7 0.62 0.5 1") + box("cabinet_top", (x + 0.78, 0.07, 0.90), (x + 1.52, 0.72, 0.93), "0.35 0.33 0.32 1")
        w += box("side_wall", (-1.64, -1.5, 0), (-1.6, 0.76, 2.4), "0.8 0.82 0.84 1")
    xml = f'''<mujoco><option integrator="implicitfast" timestep="0.002" cone="elliptic" impratio="10"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.4 0.4 0.4" diffuse="0.4 0.4 0.4" specular="0 0 0"/></visual>
<worldbody><light pos="-1 -3 3" dir="0.3 0.7 -0.7" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
<geom name="floor" type="plane" size="5 5 .1" rgba="0.8 0.78 0.75 1"/>
<camera name="view" pos="-0.9 -2.6 2.0" xyaxes="0.85 -0.53 0 0.21 0.34 0.92"/><camera name="close" pos="{aim[0] - 0.7} -1.0 1.55" xyaxes="0.8 -0.6 0 0.25 0.33 0.91"/>
{tap}{w}{cup_xml((0, CUP_Y, h + 0.0005))}</worldbody></mujoco>'''
    # the stock wrist rolls 157.5 degrees each way in AhaRobot's own controller (90 in its drawing); pouring needs about 120
    spec = variants.attach(xml, a["robot"], wrist_limit=np.radians(157.5))
    if a["holder"]:  # a ring of four pegs round the cup
        base = spec.body("base_link")
        for k in range(4):
            c = base.add_geom()
            c.name = f"holder{k}"
            c.type = mujoco.mjtGeom.mjGEOM_BOX
            q = (k + 0.5) * np.pi / 2
            r = R_IN + WALL + 0.004 + 0.003
            c.size, c.pos = [0.003, 0.008, 0.006], [HOLDER[0] + r * np.cos(q), HOLDER[1] + r * np.sin(q), variants.TRAY_Z + 0.006]
            c.quat = [np.cos(q / 2), 0, 0, np.sin(q / 2)]
            c.rgba = [0.3, 0.3, 0.3, 1]
    m = spec.compile()
    m.opt.noslip_iterations = 10
    i = m.actuator(g.GRIPPER[S]).id  # a soft squeeze that holds: 10 N per finger
    k = 6000.0 / m.actuator_gainprm[i, 0]
    m.actuator_gainprm[i, 0] *= k
    m.actuator_biasprm[i, 1] *= k
    m.actuator_biasprm[i, 2] *= np.sqrt(k)
    m.actuator_forcerange[i] = -10, 10
    d = mujoco.MjData(m)
    variants.set_home(m, d, a["robot"], base=(0, -1.0, np.pi / 2), lift=1.0)
    return m, d, aim, inside


class Fail(RuntimeError):
    pass


def grip_R(yaw, lean, flip=False):
    """Hand frame that holds an upright cup from the direction `yaw`, `lean` below level; fingers left and right of it.
    flip: the hand rolled half round, which is the same grip."""
    f = np.array([np.cos(yaw), np.sin(yaw), 0])
    return g.tcp_frame(np.cos(lean) * f - np.sin(lean) * Z, np.cross(Z, f) * (-1 if flip else 1))


LOOSE = ("cup", *(f"ball{k}" for k in range(BALLS)))  # no obstacles when planning: in or at the hand, and the liquid is in the cup


class Run:
    def __init__(self, a, frame=None):
        self.a = a
        self.rm, self.rd, self.aim_, self.inside = scene(a)
        self.m, self.d = self.rm, self.rd  # what the robot goes by; self.rm and self.rd are what is so, for the score
        self.b = self.look = self.rel = None
        if a.get("eyes"):
            import eyes

            self.b = eyes.belief.Belief(self.rm, self.rd, seed=a["seed"])
            self.m, self.d = self.b.bm, self.b.bd
        self.n, self.frame = 0, frame
        self.c = g.Controller(self.m, self.d, on_step=self.step)
        self.cup = self.m.body("cup").id
        self.balls = [self.m.body(f"ball{i}").id for i in range(BALLS)]
        self.v, self.eff, self.watch = np.zeros(3), 0.0, False
        self.res = dict(a)
        if self.b:
            eyes.upset(self.b, np.random.default_rng(900 + a["seed"]))
            self.look = eyes.Look(self.b, self.c, a["seed"], (R_IN + WALL, TALL))
            self.seen = self.spot()[0]  # where the cup stands, as far as the robot knows

    # -------------------------------------------------------------- what the liquid feels
    def step(self, m, d):
        self.n += 1
        if self.n % 10 == 0:
            i = self.cup
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, i, vel, 0)
            acc = (vel[3:] - self.v) / (10 * m.opt.timestep)
            self.v = vel[3:].copy()
            self.acc = 0.7 * getattr(self, "acc", np.zeros(3)) + 0.3 * acc  # liquid follows within about 0.05 s
            if self.watch:
                up = self.acc + 9.81 * Z
                tilt = np.degrees(np.arccos(np.clip(d.xmat[i].reshape(3, 3)[:, 2] @ up / np.linalg.norm(up), -1, 1)))
                self.eff = max(self.eff, tilt)
        if self.frame:
            self.frame(m, d, self.n)

    def in_cup(self):
        R = self.rd.xmat[self.cup].reshape(3, 3)
        q = (self.rd.xpos[self.balls] - self.rd.xpos[self.cup]) @ R
        return int(((np.hypot(q[:, 0], q[:, 1]) < R_IN) & (q[:, 2] > 0) & (q[:, 2] < TALL)).sum())

    # -------------------------------------------------------------- moving
    def base(self):
        return np.array([self.d.qpos[self.m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw")])

    def follow(self, side, poses, speed=0.12, turn=0.8, tol=0.006):
        """The hand through these poses, in small steps, turning evenly: a held cup does what the poses say."""
        m, d, c = self.m, self.d, self.c
        went = []  # (joint path, seconds), for going back the same way
        for p1, R1 in poses:
            p0, R0 = g.tcp_pose(m, d, side)
            rel = R0.T @ R1
            ang = np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))
            axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
            if ang > 3.1:
                raise Fail("half a turn in one go")
            T = max(np.linalg.norm(p1 - p0) / speed, ang / turn, 0.2)
            n = max(1, int(T / 0.08))
            qs = []
            d2 = mujoco.MjData(m)
            d2.qpos[:] = d.qpos
            c2 = g.Controller(m, d2)
            for k in range(1, n + 1):
                f = 0.5 - 0.5 * np.cos(np.pi * k / n)
                R = R0 @ g.rot_about(axis, ang * f) if ang > 1e-3 else R1
                q, e = c2._ik_once(side, p0 + (p1 - p0) * f, False, 60, None, R)
                if e > tol:
                    raise Fail(f"arm can't follow ({k} of {n}, {e:.3f})")
                if np.abs(q[1:] - d2.qpos[c.qadr[side]][1:]).max() > 0.45:
                    raise Fail("arm would jump")
                d2.qpos[c.qadr[side]] = q
                qs.append(q)
            now = np.array([d.ctrl[i] for i in c.aids[side]])
            pts = np.array([now, *qs])
            went.append((pts, T))
            self.along(side, pts, T)
        return went

    def along(self, side, pts, T):
        """Through these joint positions, evenly in time."""
        d, c, n = self.d, self.c, len(pts) - 1
        steps = int(T / self.m.opt.timestep)
        for i in range(steps):
            f = (i + 1) / steps * n
            k = min(int(f), n - 1)
            d.ctrl[c.aids[side]] = pts[k] + (f - k) * (pts[k + 1] - pts[k])
            c.step(last=i % 10 == 9 or i == steps - 1)
        c.run(0.15)

    def retrace(self, side, went, faster=1.0):
        for pts, T in went[::-1]:
            self.along(side, pts[::-1], T / faster)

    def stand(self, side, options, tries=500, ignore=LOOSE, seed=0):
        """Base pose from which `side` can go through all poses of one of the options. Seeds after the first start from
        another way for the arm to be bent, because the search stays near the one it starts from."""
        d = self.d
        if seed:
            d = mujoco.MjData(self.m)
            d.qpos[:] = self.d.qpos
            d.qpos[self.c.qadr[side][1:]] = np.random.default_rng(seed).uniform(*self.m.jnt_range[self.c.jids[side][1:]].T)
        got = g.solve_base(self.m, d, side, options, ignore=ignore, tries=tries, keep=1, seed=seed, reach=(0.2, 0.85),
                           keep_out=lambda x, y, w: front(x, y, w) > -0.015 - (0.21 if self.a["washer"] == "front" and x > 0.4 else 0), stats=(st := {}))
        if got is None:
            raise Fail(f"no place to stand {dict(list(st.items())[:5])}")
        return got

    def go_to(self, base, back=-1.0, speed=0.4):
        g.drive_base(self.c, *base, clear_y=back, speed=speed, accel=0.5)

    def back_off(self):
        x, _, w = self.base()
        g.drive_base(self.c, x, -1.0, w, clear_y=None, speed=0.3)

    def level(self, goals, tilt=7.0):
        for seed in range(4):  # the road map is random
            try:
                return self._level(goals, 350, tilt, seed)
            except Fail as e:
                why = e
        raise why

    def _level(self, goals, nodes, tilt, seed):
        """The arm to any of these joint goals with the full cup nearly level all the way. Straight in joint space if that
        keeps it level, else over a road map of poses in which the cup is level. tilt=None: no full cup in the hand, any way round will do."""
        m, d, c, S_ = self.m, self.d, self.c, S
        lo, hi = m.jnt_range[c.jids[S_]].T
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        up_in_hand = g.tcp_pose(m, d, S_)[1].T @ self.cup_pose()[1][:, 2]
        cos = -2 if tilt is None else np.cos(np.radians(tilt))

        def good(q):
            d2.qpos[c.qadr[S_]] = q
            mujoco.mj_kinematics(m, d2)
            if (g.tcp_pose(m, d2, S_)[1] @ up_in_hand)[2] < cos:
                return False
            mujoco.mj_forward(m, d2)
            return not g.robot_collisions(m, d2, LOOSE, self_collide=True)

        def edge(p, q):
            n = max(2, int(np.ceil(np.abs((q - p) / [0.05, 0.12, 0.12, 0.12, 0.12, 0.12]).max())))
            order = sorted(range(1, n + 1), key=lambda k: -min(k, n - k))  # the middle fails first
            return all(good(p + (q - p) * k / n) for k in order)

        start = np.array([d.ctrl[i] for i in c.aids[S_]])
        path = next(([q] for q in goals if edge(start, q)), None)
        if path is None:
            rng = np.random.default_rng(seed)
            V = [start, *goals]
            c2 = g.Controller(m, dd := mujoco.MjData(m))
            dd.qpos[:] = d.qpos
            mujoco.mj_kinematics(m, dd)
            x, y, w = self.base()
            R_now = g.tcp_pose(m, d, S_)[1]
            t_end = 0
            while len(V) < nodes and t_end < 6 * nodes:
                t_end += 1
                r, a = rng.uniform(0.2, 0.75), rng.uniform(-np.pi * 0.95, 0.6)
                pos = np.array([x, y, 0]) + g.rot_about(Z, w) @ [r * np.cos(a), r * np.sin(a) - 0.1, rng.uniform(0.45, 1.15)]
                q, e = rng.uniform(lo, hi), 0
                if tilt is not None:
                    q, e = c2._ik_once(S_, pos, False, 40, ("cmd", q), g.rot_about(Z, rng.uniform(0, 2 * np.pi)) @ R_now)
                if e < 0.01 and good(q):
                    V.append(q)
            V = np.array(V)
            scale = np.array([0.5, 1, 1, 1, 1, 1])
            D = np.linalg.norm((V[:, None] - V[None]) / scale, axis=2)
            seen, dist, prev, done, ends = {}, {0: 0.0}, {}, set(), set(range(1, 1 + len(goals)))
            while path is None:  # Dijkstra, edges checked when needed
                todo = [i for i in dist if i not in done]
                if not todo:
                    raise Fail(f"no level way round ({len(done)} of {len(V)} poses reached)")
                i = min(todo, key=dist.get)
                if i in ends:
                    path = []
                    while i:
                        path.append(V[i])
                        i = prev[i]
                    path = path[::-1]
                    break
                done.add(i)
                for j in np.argsort(D[i])[1:16]:
                    if j not in done and dist[i] + D[i, j] < dist.get(j, np.inf):
                        k = (min(i, j), max(i, j))
                        if k not in seen:
                            seen[k] = edge(V[i], V[j])
                        if seen[k]:
                            dist[j], prev[j] = dist[i] + D[i, j], i
        self.res["level_moves"] = [*self.res.get("level_moves", []), len(path)]
        self.way = [start, *path]
        self.play(path)

    def play(self, path):
        """The cup's arm through these joint poses, stopping at each."""
        m, d, c = self.m, self.d, self.c
        for q in path:
            q0 = np.array([d.ctrl[i] for i in c.aids[S]])
            T = max(0.6, np.abs((q - q0) / [0.15, 0.7, 0.7, 0.7, 0.7, 0.7]).max())
            steps = int(T / m.opt.timestep)
            for i in range(steps):
                d.ctrl[c.aids[S]] = q0 + (q - q0) * (0.5 - 0.5 * np.cos(np.pi * (i + 1) / steps))
                c.step(last=i % 10 == 9 or i == steps - 1)
        c.run(0.3)

    # -------------------------------------------------------------- the chore
    def press(self):
        c, m, d = self.c, self.m, self.d
        at, turn = self.spot()
        top = at + 0.141 * Z
        home = np.array([d.ctrl[i] for i in c.aids[O]])
        opts = []
        for lean in (0.6, 0.8, 1.0):
            for yaw in turn + np.array([np.pi / 2, np.pi / 2 - 0.4, np.pi / 2 + 0.4]):
                f = np.array([np.cos(yaw), np.sin(yaw), 0])
                for roll in (0, np.pi / 2, np.pi, -np.pi / 2):
                    ap = np.cos(lean) * f - np.sin(lean) * Z
                    R = g.tcp_frame(ap, np.cross(Z, f)) @ g.rot_about(Z, roll)
                    tip = top - 0.018 * ap  # the fingertips reach about 2 cm past the TCP
                    opts.append([(tip + 0.06 * Z, R), (tip + 0.012 * Z, R)])
        plan, k = self.stand(O, opts)
        g.set_gripper(c, O, 0.0, 0.3)
        c.move_joints(O, plan.qs[0], 3.0)
        self.go_to(plan.base)
        R = opts[k][0][1]
        self.follow(O, [opts[k][1]])
        q, best, t_on, z0 = opts[k][1][0].copy(), 0.0, 0.0, None
        lift = c.aids[O][0]
        free = d.actuator_force[lift]
        button = self.rd.joint("button")  # for the score; the robot goes by the force its lift needs
        for _ in range(16):
            q = q - [0, 0, 0.003]
            self.follow(O, [(q, R)], tol=0.01)
            best = max(best, float(button.qpos[0]))
            if abs(d.actuator_force[lift] - free) > PRESS:  # the button is at its stop
                z0 = d.time
                c.run(5.0)
                t_on = d.time - z0 if button.qpos[0] > 0.006 else 0.0
                break
        self.res["button"] = dict(pressed_mm=round(1000 * best, 1), held_s=round(t_on, 1))
        used = np.abs(d.actuator_force[c.aids[O]]) / m.actuator_forcerange[c.aids[O], 1]
        self.res["button"]["share_of_arm_limit"] = round(float(used.max()), 2)
        self.follow(O, [(q + 0.08 * Z, R)])
        self.back_off()
        if t_on < 4:
            raise Fail("button not held down")
        c.move_joints(O, home, 3.0)  # out of the other arm's way

    def grasp(self, options, what, lift=0.05, drive=True):
        """options: [out, at, ...] hand poses; what comes after the grip is only checked. Take the cup."""
        c = self.c
        g.set_gripper(c, S, 0.045, 0.3)
        if drive:
            way = self.drive_up(options, None, None, "reach the cup")
        else:
            way = options[drive_k(self, options)]
        self.follow(S, way[:2])
        if not self.take_hold():
            raise Fail(f"no grip: {what}")

    def cup_pose(self):
        """Where the robot takes the cup to be: as it is, or with eyes, where it saw it or how it took hold of it."""
        if not self.b:
            return self.d.xpos[self.cup].copy(), self.d.xmat[self.cup].reshape(3, 3).copy()
        if self.rel is None:
            return self.seen.copy(), np.eye(3)
        p, R = g.tcp_pose(self.m, self.d, S)
        return p + R @ self.rel[0], R @ self.rel[1]

    def in_hand(self):
        return self.rel if self.b else g.grasp_transform(self.m, self.d, S, "cup")

    def take_hold(self):
        """Close the hand. True if there is a cup in it: the fingers stop a cup's width apart."""
        p, R = g.tcp_pose(self.m, self.d, S)
        q, U = self.cup_pose()
        self.c.set(g.GRIPPER[S], 0.0)
        self.c.run(0.8)
        if not self.b:
            return g.holding(self.m, self.d, S, "cup")
        t = R.T @ (q - p)
        t[1] = 0  # the fingers bring it to their middle
        self.rel = t, R.T @ U
        return self.still_held()

    def still_held(self):
        if not self.b:
            return g.holding(self.m, self.d, S, "cup")
        return 0.024 < self.d.qpos[self.m.joint(f"joint_{S}7r").qposadr[0]] < 0.036

    def release(self):
        if self.b:
            self.seen, self.rel = self.cup_pose()[0], None
        g.set_gripper(self.c, S, 0.045, 0.6)

    def spot(self, real=False):
        """The cup's place under the tap, and which way the jug is turned."""
        m, d = (self.rm, self.rd) if real else (self.m, self.d)
        k = m.body("jug").id
        R = d.xmat[k].reshape(3, 3)
        return d.xpos[k].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    @property
    def aim(self):
        k = self.m.body("washer").id
        return self.d.xpos[k] + self.d.xmat[k].reshape(3, 3) @ (self.aim_ - [WASHER_X, 0, 0])

    def see_cup(self, near):
        """The cup looked for about `near`, if the robot has to look."""
        if self.b:
            x, y, w = self.base()
            if abs((np.arctan2(near[1] - y, near[0] - x) - w + np.pi) % (2 * np.pi) - np.pi) > 0.45:  # not in front of the camera
                self.go_to((near[0], -1.0, np.pi / 2), back=None)
                x, y, w = self.base()
            got = self.look.find_cup(near)
            for dx in (0.15, -0.15):  # not sure: another look, from a little beside
                if got is None:
                    g.drive_base(self.c, x + dx, min(y, -1.0), w, clear_y=None, speed=0.3)
                    self.res["looked_again"] = self.res.get("looked_again", 0) + 1
                    got = self.look.find_cup(near)
            if got is None:
                raise Fail("cup not seen")
            self.seen = got

    def survey(self):
        """Before anything else: where am I, where are the jug, the cup and the washer?"""
        if not self.b:
            return
        import eyes

        x, y, w = self.base()
        for dx in (0, 0.15, -0.15, 0.9):  # everything else is placed from here, so it has to be sure. Last from in front of the washer
            if dx:
                g.drive_base(self.c, x + dx, y - 0.1, w, clear_y=None, speed=0.3)
                self.res["looked_again"] = self.res.get("looked_again", 0) + 1
            if self.look.here():
                break
        else:
            raise Fail("doesn't know where it stands")
        if dx:
            self.go_to((0, -1.0, np.pi / 2), back=None)
        if not self.look.find("jug", eyes.JUG):
            raise Fail("jug not seen")
        self.see_cup(self.spot()[0])
        self.go_to((WASHER_X - 0.3, -1.1, np.pi / 2), back=None)
        if not self.look.find("washer", eyes.WASHER):
            raise Fail("washer not seen")
        self.go_to((0, -1.0, np.pi / 2), back=None)
        # the jug again, now that it knows better where it stands itself
        if not self.look.find("jug", (0.02, 0.02, 0.03)):
            raise Fail("jug not seen")
        self.see_cup(self.spot()[0])

    def hand_for(self, p, R):
        """Hand pose that puts the cup, as it is held now, at (p, R)."""
        return g.tcp_for_item(self.in_hand(), p, R)

    def pour_options(self, most=120):
        """Ways to tip the cup over the aim point, its lip staying about there; most: degrees."""
        rel, aim = self.in_hand(), self.aim
        opts = []
        turns = np.radians(np.arange(0, most + 1, 15))
        # Spins counted from the hand, not from the cup: rolling the wrist alone pours exactly sideways of the hand, and a few
        # degrees beside that there is often no way at all. The cup is turned in the hand when the jug stands turned.
        a = rel[1].T @ (Z if abs((rel[1].T @ Z)[2]) < 0.7 else Y)
        by = -np.arctan2(a[1], a[0])
        for way in np.arange(0, 2 * np.pi, np.pi / 6):  # the direction it pours in
            u = np.array([np.cos(way), np.sin(way), 0])
            for spin in by + np.arange(0, 2 * np.pi, np.pi / 6):  # the cup is round: any side of it may be the lip
                for high in ((0.07, 0.09) if self.a["washer"] == "front" else (0.08, 0.11)):  # the lip over the rim: the upright cup clears it
                    poses = []
                    for t in turns:
                        R = g.rot_about(np.cross(Z, u), t) @ g.rot_about(Z, spin)
                        lip = R @ (g.rot_about(Z, -spin) @ u * R_IN + TALL * Z)
                        poses.append(g.tcp_for_item(rel, aim + high * Z - lip - 0.01 * u, R))
                    opts.append(poses)
        order = np.random.default_rng(1).permutation(len(opts))
        return [opts[i] for i in order], order

    def pour(self):
        """Tip the cup over the aim point, its lip staying about there."""
        c, d = self.c, self.d
        opts, order = self.pour_options()
        for seed in range(16):  # a place to stand is no use if the arm can't get into its first pose with the cup level
            try:
                plan, k = self.stand(S, opts, tries=1500, seed=seed)
                if not self.can(opts[k], plan.qs[0], plan.base):
                    raise Fail("arm can't tip the cup from there")
                self._level([plan.qs[0] + np.r_[0.06, np.zeros(5)]], 350, 7.0, seed)
                break
            except Fail as e:
                why = e
        else:
            raise why
        self.res["pour_way"] = int(order[k])
        self.go_to(plan.base)
        full = self.in_cup()
        self.watch = False
        went = self.follow(S, opts[k], turn=0.5)
        c.run(2.5)
        lo, hi = np.array(self.inside[:3]), np.array(self.inside[3:])
        k = self.rm.body("washer").id
        p = (self.rd.xpos[self.balls] - self.rd.xpos[k]) @ self.rd.xmat[k].reshape(3, 3) + [WASHER_X, 0, 0]
        got = int(np.all((p > lo - 0.004) & (p < hi + 0.004), axis=1).sum())
        self.res["poured"] = dict(before=full, landed=got, left_in_cup=self.in_cup())
        self.retrace(S, went, 1.6)
        # upright again and as high as it came, which cleared the washer's rim. A little more, as far as the lift goes
        q = np.array([d.ctrl[i] for i in c.aids[S]])
        self.play([q + np.r_[np.clip(self.m.jnt_range[c.jids[S][0], 1] - q[0], 0, 0.08), np.zeros(5)]])
        self.back_off()

    def empty_home(self):
        """In front of the jug, a little back."""
        x, _, w = self.base()
        if np.hypot(x, self.base()[1] + 1.0) > 0.25:
            g.drive_base(self.c, x, -1.4, w, clear_y=None, speed=0.3)
            self.go_to((0, -1.1, np.pi / 2), back=-1.4)

    def take_from_tap(self, again=2):
        try:
            at = self.cup_pose()[0] + GRIP * Z
            opts = []
            for lean in (0.0, 0.3, 0.6):
                for yaw in self.spot()[1] + np.pi / 2 + np.array([0, 0.4, -0.4, 0.8, -0.8]):
                    for flip in (False, True):
                        R = grip_R(yaw, lean, flip)
                        opts.append([(at - 0.12 * R[:, 2], R), (at, R), (at + 0.004 * Z, R), (at + [0, -0.12, 0.004], R)])
            self.grasp(opts, "under the tap")
            p, R = g.tcp_pose(self.m, self.d, S)
            self.follow(S, [(p + 0.004 * Z, R), (p + [0, -0.12, 0.004], R)])
            if not self.still_held():
                raise Fail("no grip: slipped under the tap")
            self.back_off()
        except Fail as e:
            if not (self.b and again and "no grip" in str(e)):
                raise
            # missed it or lost it: open, back, look where it is now, and again
            self.res["regrips"] = self.res.get("regrips", 0) + 1
            self.rel = None
            g.set_gripper(self.c, S, 0.045, 0.6)
            self.let_go()
            self.back_off()
            self.empty_home()
            self.look.find("jug", (0.012, 0.012, 0.02))
            self.see_cup(self.spot()[0])
            self.take_from_tap(again - 1)

    def drive_up(self, opts, tilt, back, what):
        """To a place from which the arm can go through one of the options; returns it. Checked again on arrival, because
        the robot then stands a few mm from where it meant to."""
        why = None
        for seed in range(12):
            try:
                plan, k = self.stand(S, opts, tries=1500, seed=seed)
                # also with the robot a little beside where it means to stop, unless there is no such place
                near = [(0, 0, 0)] + [(x, y, w) for x in (-0.008, 0.008) for y, w in ((-0.008, 0.01), (0.008, -0.01))] * (seed < 8)
                if not all(self.can(opts[k], plan.qs[0], np.array(plan.base) + e) for e in near):
                    raise Fail(f"arm can't {what} from there")
                if back:
                    x, _, w = self.base()
                    g.drive_base(self.c, x, back, w, clear_y=None, speed=0.3)  # room to turn the arm
                self.level([plan.qs[0]], tilt=tilt)
                self.go_to(plan.base)
                if self.can(opts[k]):
                    self.res["stands"] = [*self.res.get("stands", []), seed]
                    return opts[k]
                self.back_off()
                raise Fail(f"arm can't {what} from where it stopped")
            except Fail as e:
                why = e
        raise why

    def put_back(self, again=2):
        """The empty cup under the tap again."""
        if self.b:  # the jug again, from in front: what counts is where the cup goes beside it, not where either is in the room
            self.empty_home()
            self.look.find("jug", (0.012, 0.012, 0.02))
        p, turn = self.spot()
        p = p + 0.002 * Z
        opts = []
        for s in np.arange(0, 2 * np.pi, np.pi / 12):
            t = self.hand_for(p, g.rot_about(Z, s))
            opts.append([(t[0] + g.rot_about(Z, turn) @ [0, -0.12, 0.012], t[1]), (t[0] + 0.010 * Z, t[1]), t])  # in over the shelf's edge, then down
        # an empty cup needn't stay level
        self.follow(S, self.drive_up(opts, None, -1.4, "put the cup back"))
        self.release()
        self.let_go()  # along the hand, so that no finger drags the cup
        self.back_off()
        if self.b and again:  # a look at what it has done
            self.look.find("jug", (0.012, 0.012, 0.02))
            self.see_cup(self.cup_pose()[0])
            if np.linalg.norm((self.seen - self.spot()[0])[:2]) > 0.007:
                self.res["moved_again"] = self.res.get("moved_again", 0) + 1
                self.take_from_tap()
                return self.put_back(again - 1)
        q, R = self.rd.xpos[self.cup], self.rd.xmat[self.cup].reshape(3, 3)
        p = self.spot(real=True)[0]
        self.res["cup_back_off_mm"] = round(1000 * float(np.linalg.norm((q - p)[:2])), 1)
        if np.linalg.norm((q - p)[:2]) > 0.012 or R[2, 2] < 0.99:
            raise Fail("cup not back under the tap")

    def let_go(self):
        """The open hand away from the cup: straight back, or up if the arm can't."""
        p, R = g.tcp_pose(self.m, self.d, S)
        for off in (-0.10 * R[:, 2], 0.08 * Z):
            try:
                return self.follow(S, [(p + off, R)])
            except Fail:
                pass
        raise Fail("can't take the hand away")

    def holder_spot(self, up=0.0):
        x, y, w = self.base()
        return np.array([x, y, variants.TRAY_Z + 0.002 + up]) + g.rot_about(Z, w) @ np.r_[HOLDER, 0]

    def ride(self):
        """Set the cup down at the shelf's front, take it from above, ride it in the holder, take it out again."""
        c = self.c
        at = np.array([-0.36, 0.06, self.a["tap_h"] + 0.002])
        opts = []
        for s in np.arange(0, 2 * np.pi, np.pi / 12):
            t = self.hand_for(at, g.rot_about(Z, s))
            opts.append([(t[0] + 0.05 * Z, t[1]), t, ])
        self.follow(S, self.drive_up(opts, 7.0, None, "set the cup down"))
        self.release()
        self.let_go()
        self.back_off()
        self.see_cup(self.cup_pose()[0])
        for again in (2, 1, 0):
            down = self.from_above(self.cup_pose()[0], turned=0.4 * (2 - again))
            self.watch = True
            try:
                goals, lows = self.to_holder()
                break
            except Fail:  # held like this the arm can't get there with the cup level: down again, and another grip
                if not again:
                    raise
                self.res["other_grip"] = self.res.get("other_grip", 0) + 1
                self.go_to(down[0])
                self.follow(S, down[1])
                self.release()
                self.follow(S, [(down[1][0][0] + 0.10 * Z, down[1][0][1])])
                self.back_off()
                self.see_cup(self.cup_pose()[0])
        now = np.array([self.d.ctrl[i] for i in c.aids[S]])
        low = lows[int(np.argmin([np.abs(q - now).max() for q in goals]))]
        self.follow(S, [low], speed=0.10)
        self.release()
        on_tray = g.rot_about(Z, -self.base()[2]) @ (self.cup_pose()[0] - self.base() * [1, 1, 0])
        self.follow(S, [(low[0] + 0.13 * Z, low[1])])
        self.go_to((WASHER_X - 0.6, -1.0, self.base()[2] - 1.0), back=None, speed=0.5)
        self.go_to((WASHER_X, -1.0, np.pi / 2), back=None, speed=0.5)
        self.res["in_cup_after_ride"] = self.in_cup()
        if self.b:  # it rode along where the hand put it
            self.seen = self.base() * [1, 1, 0] + g.rot_about(Z, self.base()[2]) @ on_tray
        self.follow(S, [(self.cup_pose()[0] + GRIP * Z, g.tcp_pose(self.m, self.d, S)[1])])
        self.take_hold()
        p, R = g.tcp_pose(self.m, self.d, S)
        self.follow(S, [(p + 0.12 * Z, R)])
        if not self.still_held():
            raise Fail("no grip in the holder")

    def to_holder(self):
        """The full cup over the holder, whichever way round the arm can."""
        c = self.c
        goals, lows = [], []
        rng = np.random.default_rng(0)
        lo, hi = self.m.jnt_range[c.jids[S]].T
        for k in range(150):
            r = g.rot_about(Z, rng.uniform(0, 2 * np.pi))
            t, low = self.hand_for(self.holder_spot(0.10), r), self.hand_for(self.holder_spot(), r)
            q, e = c._ik_once(S, t[0], False, 60, ("cmd", rng.uniform(lo, hi)), t[1])
            if e < 0.004 and self.can([low], q):
                goals.append(q)
                lows.append(low)
                if len(goals) == 6:
                    break
        if not goals:
            raise Fail("can't reach the holder")
        self.level(goals)
        return goals, lows

    def can(self, poses, q0=None, base=None):
        """Whether the arm can go through these poses from where it is, without hitting the robot."""
        d2 = mujoco.MjData(self.m)
        d2.qpos[:] = self.d.qpos
        if q0 is not None:
            d2.qpos[self.c.qadr[S]] = q0
        if base is not None:
            for j, v in zip(("base_x", "base_y", "base_yaw"), base):
                d2.qpos[self.m.joint(j).qposadr[0]] = v
        mujoco.mj_forward(self.m, d2)
        c2 = g.Controller(self.m, d2)
        for p1, R1 in poses:
            p0, R0 = g.tcp_pose(self.m, d2, S)
            rel = R0.T @ R1
            ang = np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))
            axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
            if ang > 3.1:
                return False
            n = max(2, int(max(np.linalg.norm(p1 - p0) / 0.02, ang / 0.12)))
            for k in range(1, n + 1):
                q, e = c2._ik_once(S, p0 + (p1 - p0) * k / n, False, 60, None, R0 @ g.rot_about(axis, ang * k / n) if ang > 1e-3 else R1)
                if e > 0.005 or np.abs(q[1:] - d2.qpos[self.c.qadr[S]][1:]).max() > 0.6:
                    return False
                d2.qpos[self.c.qadr[S]] = q
                mujoco.mj_forward(self.m, d2)
                if g.robot_collisions(self.m, d2, LOOSE, self_collide=True):
                    return False
        return True

    def from_above(self, at, turned=0.0):
        """Take the cup from above, lift it, back off. Returns where the robot stood and the hand pose that sets it down again."""
        opts = [[(at + (GRIP + 0.10) * Z, grip_R(y, np.pi / 2)), (at + GRIP * Z, grip_R(y, np.pi / 2)), (at + (GRIP + 0.08) * Z, grip_R(y, np.pi / 2))] for y in turned + np.arange(0, 2 * np.pi, np.pi / 8)]
        if turned:
            opts = opts[5:] + opts[:5]
        self.grasp(opts, "from above")
        p, R = g.tcp_pose(self.m, self.d, S)
        base = tuple(self.base())
        self.follow(S, [(p + 0.08 * Z, R)])
        self.back_off()
        return base, [(p + 0.002 * Z, R)]

    def go(self):
        h = self.a["tap_h"]
        self.c.run(0.8)
        self.survey()
        self.press()
        self.see_cup(self.cup_pose()[0])
        self.res["in_cup_after_press"] = self.in_cup()
        self.watch = True
        self.take_from_tap()
        self.res["in_cup_after_taking"] = self.in_cup()
        if self.a["holder"]:
            self.ride()
        self.pour()
        self.res["needs_free_mm"] = round(1000 * R_IN * np.tan(np.radians(min(self.eff, 80))))
        self.res["liquid_tilt_deg"] = round(self.eff)
        if not self.a["holder"]:
            self.put_back()
        if self.res["poured"]["landed"] < 0.95 * BALLS:
            raise Fail("spilled")


def drive_k(run, options):
    for k, o in enumerate(options):
        if run.can(o):
            return k
    raise Fail("no reach from here")


def front(x, y, w):
    """How far the base's front-most point is towards the shelf and washer (m, y)."""
    c, s = np.cos(w), np.sin(w)
    return y + max(s * a + c * b for a in variants.CHASSIS[0] for b in variants.CHASSIS[1])


def job(j):
    a, mp4 = j
    frames, rend = [], [None]

    def frame(m, d, n):
        if n % 100 == 0:
            if rend[0] is None:
                rend[0] = mujoco.Renderer(m, 540, 720)
            rend[0].update_scene(d, "view")
            frames.append(rend[0].render().copy())

    r = Run(a, frame if mp4 else None)
    try:
        r.go()
        r.res["ok"] = True
    except Fail as e:
        r.res |= dict(ok=False, why=str(e))
    r.res["seconds"] = round(r.d.time)
    if r.b:
        r.res["looks"] = r.look.log
        r.res["itself"] = r.b.summary()
        r.res["eyes_log"] = r.look.eyes.log
        r.res["things_off_mm"] = {n: (1000 * np.hypot(*r.b.off_body(n)[:2])).round(1) for n in ("jug", "washer")}
    if frames:
        import imageio

        Path(mp4).mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(Path(mp4) / f"dose_{a['robot']}_{a['washer']}{'_holder' if a['holder'] else ''}.mp4"), frames, fps=30)
    return judge(r.res, parts=["cup"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost_tray,pitch_onepost_tray")
    ap.add_argument("--washer", default="front,top")
    ap.add_argument("--tap-h", default="1.0", help="m, height of the surface the cup stands on")
    ap.add_argument("--holder", action="store_true")
    ap.add_argument("--eyes", action="store_true", help="find everything by camera, with jug, cup and washer shifted")
    ap.add_argument("--seeds", default="0", help="with --eyes")
    ap.add_argument("--mp4")
    ap.add_argument("--out")
    a = ap.parse_args()
    jobs = [(dict(robot=r, washer=w, tap_h=float(h), holder=a.holder, eyes=a.eyes, seed=int(s)), a.mp4) for s in a.seeds.split(",") for r in a.robot.split(",") for w in a.washer.split(",") for h in a.tap_h.split(",")]
    res = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job, jobs):
            res.append(r)
            print(json.dumps(r, default=float), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
