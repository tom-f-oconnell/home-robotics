"""Take a detergent jug from storage, ride with it on the robot's tray, and put it down somewhere else.

    python sim/carrying_tray/carry_jug.py --heights                     # which storage heights work (search only)
    MUJOCO_GL=egl python sim/carrying_tray/carry_jug.py --kg 5.14 --mp4 /tmp/out    # whole trip, in physics

The whole trip: one hand takes the jug by its top handle off a surface, the robot backs off, the hand sets the jug
in the tray's left wing, the robot drives 1.5 m and turns, takes the jug out again and sets it on another surface.

Real contact and friction, nothing is welded. Assumed or left out:

* the jug is a rigid box with a bar centred over it, 25 mm thick, to hold from above. Real jugs have the handle
  to one side (--offset moves the weight sideways), or a grip moulded into the bottle;
* up to 40 N per finger, a friction of 1.0 on the handle, and 150 N per lift, all estimates (robot/aharobot/README.md);
* the arm's bearings, brackets and printed parts can't bend or break here. That is what limits the real arm,
  so the script also prints the bending moment at the shoulder, to compare with the one at the published 1.5 kg;
* the simulator says where the jug is, and the base slides on a plane, so it can't tip (see tipping.py).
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
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "robot" / "aharobot")]
warnings.filterwarnings("ignore")
import grasping as g  # noqa: E402
import variants  # noqa: E402
from self_check import judge  # noqa: E402
from jug import HANDLE_Z, SHAPES  # noqa: E402

X, Y, Z = np.eye(3)
IN = 0.03  # m, from the storage's front edge to the jug
ROBOTS = "tall_onepost_tray,pitch_onepost_tray"
WING = {"l": np.array([-0.085, 0.234])}  # where the jug stands in the tray
GO = np.array([1.5, 0.0])  # from the first surface to the second


def scene(robot, size, kg, h, h2, along_edge=True, offset=0.0, headroom=None, tray=None):
    """Storage with its front edge on y = 0, the jug at x = 0. The robot comes from y < 0."""
    L, W, H = SHAPES[size]
    depth = (W if along_edge else L) / 2 + IN
    turn = 0 if along_edge else np.pi / 2
    surf = "".join(f'<geom name="{n}" type="box" size="0.3 0.2 {max(z, 0.002) / 2}" pos="{x} 0.2 {max(z, 0.002) / 2}" rgba="0.75 0.7 0.62 1"/>'
                   for n, z, x in (("storage", h, 0), ("goal", h2, GO[0])) if z is not None)
    if headroom:
        surf += f'<geom name="next_shelf" type="box" size="0.3 0.2 0.01" pos="0 0.2 {h + headroom + 0.01}" rgba="0.75 0.7 0.62 0.5"/>'
    body = f'mass="{kg}" pos="{offset} 0 {(H - 0.05) / 2}"'
    fr = 'friction="0.4 0.005 0.0001"'
    xml = f'''<mujoco><option integrator="implicitfast" timestep="0.002" cone="elliptic" impratio="10" noslip_iterations="10"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.4 0.4 0.4" diffuse="0.4 0.4 0.4" specular="0 0 0"/></visual>
<worldbody><light pos="-1 -3 3" dir="0.3 0.7 -0.7" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
<geom name="floor" type="plane" size="5 5 .1" rgba="0.8 0.78 0.75 1"/>
<camera name="view" pos="-1.5 -3.1 2.1" xyaxes="0.80 -0.60 0 0.27 0.36 0.89"/>
{surf}<body name="jug" pos="0 {depth} {h + 0.001}" euler="0 0 {np.degrees(turn)}"><freejoint name="jug_free"/>
<geom name="jug" type="box" size="{L / 2} {W / 2} {(H - 0.05) / 2}" {body} rgba="0.9 0.35 0.1 1" {fr}/>
<geom name="bar" type="box" size="0.05 0.0125 0.0125" pos="0 0 {HANDLE_Z(size)}" mass="0.03" rgba="0.95 0.6 0.2 1" friction="1 0.02 0.001" condim="4"/>
<geom type="box" size="0.006 0.0125 0.02" pos="0.05 0 {H - 0.04}" mass="0.005" rgba="0.95 0.6 0.2 1"/>
<geom type="box" size="0.006 0.0125 0.02" pos="-0.05 0 {H - 0.04}" mass="0.005" rgba="0.95 0.6 0.2 1"/></body>
</worldbody></mujoco>'''
    m = variants.attach(xml, robot, **({} if tray is None else dict(tray=tray))).compile()
    m.opt.noslip_iterations = 10
    stiff_fingers(m)
    d = mujoco.MjData(m)
    variants.set_home(m, d, robot, base=(0, -1.2, np.pi / 2), lift=1.0)
    return m, d


def stiff_fingers(m):
    for s in "rl":  # as in clothes_storage/bag.py: the fingers push until the motor stalls, at 40 N each
        i = m.actuator(g.GRIPPER[s]).id
        k = 20000.0 / m.actuator_gainprm[i, 0]
        m.actuator_gainprm[i, 0] *= k
        m.actuator_biasprm[i, 1] *= k
        m.actuator_biasprm[i, 2] *= np.sqrt(k)


def bar_pose(m, d):
    i = m.geom("bar").id
    return d.geom_xpos[i].copy(), d.geom_xmat[i].reshape(3, 3).copy()


def grips(at, R, rise=0.10):
    """[[above, at], ...]: the hand straight down over the handle, either way round."""
    return [[(at + rise * Z, g.tcp_frame(-Z, s * R[:, 1])), (at, g.tcp_frame(-Z, s * R[:, 1]))] for s in (1, -1)]


def shoulder(m, d, side):
    """Sideways distance (m) from the lift carriage to the hand: the lever of what it holds."""
    return float(np.hypot(*(d.site(f"{side}_tcp").xpos - d.body(f"link_{side}1").xpos)[:2]))


def keep_out(x, y, yaw):
    """Frame and tray stay 2 cm off the front edge at y = 0."""
    c, s = np.cos(yaw), np.sin(yaw)
    return max(s * a + c * b for a in (-0.583, 0.075) for b in (-0.28, 0.31)) + y > -0.02


def plan_pick(m, d, side, tries, seed=0, keep=6, stats=None):
    at, R = bar_pose(m, d)
    # solve_base keeps the plan with the least joint travel; here a short lever matters more
    best = None
    for k in range(keep):
        got = g.solve_base(m, d, side, grips(at, R), keep_out=keep_out, tries=tries // keep, keep=1, seed=seed + k, reach=(0.25, 0.7), stats=stats)
        if got:
            d2 = mujoco.MjData(m)
            d2.qpos[:] = d.qpos
            c = g.Controller(m, d2)
            g._set_base(m, d2, *got[0].base)
            d2.qpos[c.qadr[side]] = got[0].qs[-1]
            mujoco.mj_forward(m, d2)
            r = shoulder(m, d2, side)
            if best is None or r < best[0]:
                best = (r, got[0])
    return best


def height_job(a):
    robot, side, size, h, headroom, tries = a
    out = []
    for along in (True, False):
        m, d = scene(robot, size, 1.0, h, None, along, headroom=headroom)
        got = plan_pick(m, d, side, tries, keep=3)
        if got:
            out.append(got[0])
    return a, min(out) if out else None


def heights(robots, size, tries):
    """Every 5 cm: can a hand take the jug there with nothing above it? And how much room does a next shelf have to leave?"""
    hs = [float(h) for h in np.round(np.arange(0, 2.01, 0.05), 2)]
    some, gaps = (0.35, 0.75, 1.15), (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90)
    res = []
    with ProcessPoolExecutor(4) as ex:
        jobs = [(r, s, size, h, None, tries) for r in robots for s in "lr" for h in hs]
        got = dict(ex.map(height_job, jobs))
        for r in robots:
            for s in "lr":
                row = {h: got[r, s, size, h, None, tries] for h in hs}
                res.append(dict(robot=r, hand=s, works_at={h: round(100 * v) for h, v in row.items() if v}))
                print(json.dumps(res[-1]), flush=True)
        jobs = [(r, "l", size, h, gap, tries) for r in robots for h in some for gap in gaps]
        got = dict(ex.map(height_job, jobs))
        for r in robots:
            for h in some:
                res.append(dict(robot=r, hand="l", at=h, headroom_ok=[gap for gap in gaps if got[r, "l", size, h, gap, tries]]))
                print(json.dumps(res[-1]), flush=True)
    return res


class Trip:
    def __init__(self, a, on_step=None):
        self.a = a
        self.m, self.d = scene(a["robot"], a["size"], a["kg"], a["h"], a["h2"], offset=a["offset"])
        self.res = dict(a)
        self.c = g.Controller(self.m, self.d, on_step=on_step)
        self.side = a["side"]
        self.use = {}
        from planning import ArmPlanner

        self.c.planner = ArmPlanner(self.c, timeout=8.0)

    def jug(self):
        return self.d.body("jug").xpos.copy(), self.d.body("jug").xmat.reshape(3, 3).copy()

    def note(self, what):
        """Loads while holding the jug still."""
        m, d, s = self.m, self.d, self.side
        r = shoulder(m, d, s)
        used = np.abs(d.actuator_force[self.c.aids[s]])
        self.use[what] = dict(tilt_deg=round(float(np.degrees(np.arccos(min(self.jug()[1][2, 2], 1))))), lever_cm=round(100 * r), moment_Nm=round(9.81 * self.a["kg"] * r, 1), arm_N_Nm=[round(float(v), 1) for v in used])

    def base(self):
        return np.array([self.d.qpos[self.m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw")])

    def over_tray(self, up):
        """Bar pose with the jug in the wing, `up` above it; the handle along the robot."""
        x, y, yaw = self.base()
        R = g.rot_about(Z, yaw)
        p = np.array([x, y, 0]) + R @ np.r_[WING[self.side], 0]
        return p + (variants.TRAY_Z + HANDLE_Z(self.a["size"]) + up) * Z, R

    def reach(self, options, seconds, what):
        """The arm to the first of these hand poses it can take, base standing still."""
        c, s = self.c, self.side
        best = min(((*c.ik_pose(s, p, R), p, R) for p, R in options), key=lambda v: v[1])
        if best[1] > 0.008:
            raise RuntimeError(f"no reach: {what}")
        c.move_joints(s, best[0], seconds)
        return best[2], best[3]

    def straight(self, p, R, seconds):
        """The hand along a straight line, in the arm pose it is in."""
        c, s = self.c, self.side
        p0 = g.tcp_pose(self.m, self.d, s)[0]
        n = max(2, int(np.linalg.norm(p - p0) / 0.03))
        for k in range(1, n + 1):
            q, e = c._ik_once(s, p0 + (p - p0) * k / n, False, 120, None, R)
            if e > 0.015:
                raise RuntimeError("no straight way")
            c.move_joints(s, q, seconds / n, transit=False)
        c.run(0.3)

    def held(self, what):
        if not g.holding(self.m, self.d, self.side, "jug"):
            raise RuntimeError(f"lost the jug: {what}")

    def take(self, what):
        """Hand down over the handle, close, lift 6 cm."""
        c, s = self.c, self.side
        at, Rb = bar_pose(self.m, self.d)
        z0 = self.jug()[0][2]
        p, R = self.reach([gr[0] for gr in grips(at, Rb)], 3.0, what)
        g.set_gripper(c, s, 0.035, 0.4)
        self.straight(at, R, 1.0)
        g.close_gripper(c, s)
        self.straight(at + 0.07 * Z, R, 2.0)
        c.run(0.7)
        self.held(what)
        if self.jug()[0][2] - z0 < 0.03:
            raise RuntimeError(f"the jug didn't come up: {what}")
        self.note(what)
        return R

    def let_go(self, R):
        c, s = self.c, self.side
        c.run(0.3)
        g.set_gripper(c, s, 0.035, 0.6)
        p = g.tcp_pose(self.m, self.d, s)[0]
        self.straight(p + 0.10 * Z, R, 1.0)

    def lower(self, R, ground, seconds=1.5):
        """Straight down to where the handle is once the jug stands on `ground`. A jug that hangs tilted touches with
        one edge first, and rights itself on the way."""
        p = g.tcp_pose(self.m, self.d, self.side)[0]
        self.straight(p - (bar_pose(self.m, self.d)[0][2] - ground - HANDLE_Z(self.a["size"]) - 0.002) * Z, R, seconds)

    def go(self):
        m, d, c, s, a = self.m, self.d, self.c, self.side, self.a
        c.run(0.5)
        got = plan_pick(m, d, s, 900)
        if not got:
            raise RuntimeError("no way to take the jug")
        base = np.array(got[1].base)
        back = np.array([base[0], base[1] - 0.45])
        g.drive_base(c, *back, base[2], clear_y=None)
        g.set_gripper(c, s, 0.035, 0.4)
        c.move_joints(s, got[1].qs[0] + np.r_[0.0, np.zeros(5)], 3.0)
        g.drive_base(c, *base, clear_y=None, speed=0.2)
        self.take("off the storage")
        g.drive_base(c, *back, base[2], clear_y=None, speed=0.3)
        self.held("backing off")
        # into the tray
        p, Rb = self.over_tray(0.09)
        _, R = self.reach([gr[1] for gr in grips(p, Rb)], 4.0, "over the tray")
        self.held("over the tray")
        self.note("over the tray")
        self.lower(R, variants.TRAY_Z)
        self.let_go(R)
        self.in_tray("set in the tray")
        # drive: across, with a turn there and back
        c.move_joints(s, np.r_[1.0, c.d.qpos[c.qadr[s]][1:]], 1.0)
        g.drive_base(c, back[0] + 0.7, back[1] - 0.2, base[2] - np.pi / 2, clear_y=None, speed=0.5, accel=0.8)
        g.drive_base(c, *(back + GO), base[2], clear_y=None, speed=0.5, accel=0.8)
        self.in_tray("after the drive")
        # out again and onto the goal
        R = self.take("out of the tray")
        q_free = got[1].qs[0].copy()
        q_free[0] = min(q_free[0] + (a["h2"] - a["h"]) + 0.02, m.jnt_range[c.jids[s][0], 1])
        c.move_joints(s, q_free, 4.0)
        self.held("in front of the goal")
        g.drive_base(c, *(base[:2] + GO), base[2], clear_y=None, speed=0.2)
        self.held("over the goal")
        R = g.tcp_pose(m, d, s)[1]
        self.lower(R, a["h2"])
        self.let_go(R)
        g.drive_base(c, *(back + GO), base[2], clear_y=None)
        p, R = self.jug()
        if abs(p[2] - a["h2"]) > 0.01 or R[2, 2] < 0.99:
            raise RuntimeError("not standing on the goal")

    def in_tray(self, what):
        x, y, yaw = self.base()
        p, R = self.jug()
        q = g.rot_about(Z, -yaw) @ (p - [x, y, 0])
        self.res[what] = dict(off_cm=[round(100 * float(v), 1) for v in q[:2] - WING[self.side]], tilt_deg=round(float(np.degrees(np.arccos(min(R[2, 2], 1)))), 1))
        if abs(q[2] - variants.TRAY_Z) > 0.015 or R[2, 2] < 0.99:
            raise RuntimeError(f"not standing in the tray: {what} {q.round(3)}")


def trip_job(j):
    a, mp4 = j
    frames, rend = [], [None]

    def on_step(m, d, n=[0]):  # noqa: B006
        n[0] += 1
        if mp4 and n[0] % 50 == 0:
            if rend[0] is None:
                rend[0] = mujoco.Renderer(m, 720, 960)
            rend[0].update_scene(d, "view")
            frames.append(rend[0].render().copy())

    t = Trip(a, on_step)
    try:
        t.go()
        t.res["ok"] = True
    except RuntimeError as e:
        t.res |= dict(ok=False, why=str(e))
    t.res |= dict(seconds=round(t.d.time), loads=t.use, unplanned=sum(1 for e in t.c.planner.log if not e.get("ok", True)))
    if frames:
        import imageio

        Path(mp4).mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(Path(mp4) / f"jug_{a['robot']}_{a['kg']:g}kg_{a['h']:g}m.mp4"), frames, fps=30)
    return judge(t.res, parts=["jug"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=ROBOTS)
    ap.add_argument("--size", default="big", choices=list(SHAPES))
    ap.add_argument("--heights", action="store_true")
    ap.add_argument("--tries", type=int, default=240, help="with --heights: base and arm poses tried at each height")
    ap.add_argument("--kg", default="5.14")
    ap.add_argument("--from-h", default="0.75")
    ap.add_argument("--to-h", type=float, default=0.90, help="about a top-loading washer's height")
    ap.add_argument("--offset", type=float, default=0.0, help="m, how far the weight is to one side of the handle")
    ap.add_argument("--hand", default="l", choices=["l"])
    ap.add_argument("--mp4")
    ap.add_argument("--out")
    a = ap.parse_args()
    robots = a.robot.split(",")
    if a.heights:
        res = heights(robots, a.size, a.tries)
    else:
        jobs = [(dict(robot=r, size=a.size, kg=float(k), h=float(h), h2=a.to_h, side=a.hand, offset=a.offset), a.mp4)
                for r in robots for k in a.kg.split(",") for h in a.from_h.split(",")]
        res = []
        with ProcessPoolExecutor(4) as ex:
            for r in ex.map(trip_job, jobs):
                res.append(r)
                print(json.dumps(r), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
