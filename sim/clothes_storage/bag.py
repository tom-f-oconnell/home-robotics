"""Can the robot carry laundry to the dresser in the big blue IKEA bag (FRAKTA)?

    MUJOCO_GL=egl python sim/clothes_storage/bag.py --robot tall_onepost,pitch_onepost --loads 2,5,8

The bag stands open on the floor, full of loose laundry. The robot takes one handle in each hand, lifts, drives
back, 1.2 m sideways and forward again, and sets it down.

Real contact and friction, nothing is welded. What is assumed or left out:

* the bag is 55 x 37 x 35 cm (IKEA). Its walls are flat panels on soft hinges along the floor's edges, and
  the handles are loops that stand up by themselves, 15 cm over the rim (guesses). Real walls sag, and real handles flop;
* the laundry is 14 loose balls of 7 cm radius that share the load, not cloth;
* the grip: up to 40 N per finger and a friction of 1.5 on the handle, both assumed;
* the simulator says where the handles are.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import put_away as pa  # noqa: E402
import two_hands as th  # noqa: E402
import variants  # noqa: E402
from self_check import judge  # noqa: E402

dr, g, al, S = pa.dr, pa.g, pa.al, pa.S
X, _, Z = np.eye(3)
L_ = pa.Holder.side
LONG, WIDE, HIGH, THIN = 0.55, 0.37, 0.35, 0.004  # m; the long side points away from the robot (y)
HANDLE_UP, HANDLE_LONG = 0.15, 0.14
BAG_AT = np.array([0.15, 0.35, 0.0])
DROP_AT = np.array([1.35, 0.35, 0.0])  # where it is carried to
BALL = 0.07
BLUE = "0.05 0.25 0.65 0.55"
MASS = 0.02  # kg per wall, about; a guess


def bag_xml():
    hinge = 'type="hinge" stiffness="0.12" damping="0.01" limited="true"'
    soft = 'friction="0.4 0.005 0.001" condim="4" solref="0.01 1"'
    out = [f'<body name="bag" pos="{BAG_AT[0]} {BAG_AT[1]} 0.004"><freejoint name="bag_free"/>',
           f'<geom name="bag_floor" type="box" size="{WIDE / 2} {LONG / 2} 0.003" rgba="{BLUE}" mass="0.06" {soft}/>']
    for n, axis, half, pos in (("left", "0 -1 0", (THIN / 2, LONG / 2), (-WIDE / 2, 0)), ("right", "0 1 0", (THIN / 2, LONG / 2), (WIDE / 2, 0)),
                               ("front", "1 0 0", (WIDE / 2, THIN / 2), (0, -LONG / 2)), ("back", "-1 0 0", (WIDE / 2, THIN / 2), (0, LONG / 2))):
        out.append(f'<body name="bag_{n}" pos="{pos[0]} {pos[1]} 0.003"><joint name="bag_{n}" axis="{axis}" range="-0.3 0.5" {hinge}/>'
                   f'<geom type="box" size="{half[0]} {half[1]} {HIGH / 2}" pos="0 0 {HIGH / 2}" rgba="{BLUE}" mass="{MASS}" {soft}/>')
        if n in ("left", "right"):  # a loop of webbing: two straps and a bar to hold
            out.append(f'<body name="handle_{n}" pos="0 0 {HIGH}"><joint name="handle_{n}" axis="0 1 0" range="-1.5 1.5" type="hinge" stiffness="0.03" damping="0.003" limited="true"/>')
            for y in (-HANDLE_LONG / 2, HANDLE_LONG / 2):
                out.append(f'<geom type="box" size="0.0015 0.012 {HANDLE_UP / 2}" pos="0 {y} {HANDLE_UP / 2}" rgba="{BLUE}" mass="0.003" {soft}/>')
            out.append(f'<geom name="bar_{n}" type="box" size="0.002 {HANDLE_LONG / 2} 0.0125" pos="0 0 {HANDLE_UP}" rgba="0.95 0.8 0.1 1" mass="0.005" {soft}/></body>')
        out.append("</body>")
    return "".join(out) + "</body>"


class World:
    def __init__(self, robot, load):
        self.load = load
        balls = [f'<body name="b{i}" pos="{BAG_AT[0] + x} {BAG_AT[1] + y} {z}"><freejoint name="b{i}_free"/><geom type="sphere" size="{BALL}" mass="{load / 14}" '
                 f'rgba="{" ".join(map(str, dr.COLORS[i % len(dr.COLORS)]))} 1" friction="0.6 0.01 0.005" condim="4" solref="0.02 1"/></body>'
                 for i, (z, y, x) in enumerate([(z, y, x) for z in (0.09, 0.25) for y in (-0.17, 0.0, 0.17) for x in (-0.09, 0.09)] + [(0.42, -0.08, 0), (0.42, 0.08, 0)])]
        xml = f'''<mujoco><option integrator="implicitfast" timestep="0.002" cone="elliptic" impratio="10" noslip_iterations="10"/>
<visual><global offwidth="1280" offheight="960"/><headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0 0 0"/></visual>
<worldbody><light pos="-0.5 -2 2.6" dir="0.2 0.7 -0.7" diffuse="0.45 0.45 0.45" specular="0 0 0"/>
<geom name="floor" type="plane" size="5 5 0.1" rgba="0.78 0.76 0.73 1"/>
<camera name="view" pos="-0.7 -3.0 2.0" xyaxes="0.90 -0.43 0 0.20 0.42 0.88"/>
{bag_xml()}{"".join(balls)}</worldbody></mujoco>'''
        self.robot = robot
        self.m = variants.attach(xml, robot).compile()
        # The gripper is a spring that pulls towards closed: on a 4 mm strap that is only 4 N. A real one keeps
        # pushing until the motor stalls, so make the spring stiff; the limit of 40 N per finger stays.
        for s in "rl":
            i = self.m.actuator(g.GRIPPER[s]).id
            k = 20000.0 / self.m.actuator_gainprm[i, 0]
            self.m.actuator_gainprm[i, 0] *= k
            self.m.actuator_biasprm[i, 1] *= k
            self.m.actuator_biasprm[i, 2] *= np.sqrt(k)
        self.d = mujoco.MjData(self.m)
        variants.set_home(self.m, self.d, robot, base=(BAG_AT[0], pa.CLEAR_Y, np.pi / 2))
        mujoco.mj_forward(self.m, self.d)

    def bag(self):
        """Position of the bag's floor and its axes."""
        return self.d.body("bag").xpos.copy(), self.d.body("bag").xmat.reshape(3, 3).copy()

    def inside(self):
        """How many of the balls are in the bag."""
        o, R = self.bag()
        q = (np.array([self.d.body(f"b{i}").xpos for i in range(14)]) - o) @ R
        return int(((np.abs(q[:, 0]) < WIDE / 2 + 0.05) & (np.abs(q[:, 1]) < LONG / 2 + 0.05) & (q[:, 2] > -0.02) & (q[:, 2] < HIGH + 0.12)).sum())


def grip_bag(w, ctrl, tries=300, up=0.18):
    """Base pose and both arms' targets (above, at, lifted) with one hand at each handle, pointing down."""
    m, d = w.m, w.d
    R = g.tcp_frame(-Z, X)
    bars = [d.geom(f"bar_{n}").xpos.copy() for n in ("right", "left")]
    d2 = mujoco.MjData(m)
    c2 = al.Controller(m, d2)
    rng = np.random.default_rng(0)
    why = {}
    skip = ["bag", *[f"b{i}" for i in range(14)]]
    for t in range(tries):
        d2.qpos[:] = d.qpos
        mid = (bars[0] + bars[1]) / 2
        yaw = np.pi / 2 + rng.uniform(-0.5, 0.5)
        x = np.r_[mid[0] + rng.uniform(-0.15, 0.15), mid[1] - rng.uniform(0.45, 0.8), yaw]
        g._set_base(m, d2, *x)
        aim = {S: (bars[0], R), L_: (bars[1], R)}
        q = np.r_[x, *(c2._ik_search(s, *aim[s], 60, 0.02)[0] for s in (S, L_))]
        q, e = th.both_ik(c2, d2, q, aim, 80)
        if e > 0.006:
            why["no reach"] = why.get("no reach", 0) + 1
            continue
        qs, ok = [q], True
        for dz in (0.10, up):
            lim = [m.jnt_range[c2.jids[s][0], 1] for s in (S, L_)]
            k = q.copy()
            k[3] += dz
            k[9] += dz
            ok &= k[3] <= lim[0] and k[9] <= lim[1]
            qs.append(k)
        if not ok:
            why["lift too short"] = why.get("lift too short", 0) + 1
            continue
        for k in qs:
            g._set_base(m, d2, *k[:3])
            d2.qpos[c2.qadr[S]], d2.qpos[c2.qadr[L_]] = k[3:9], k[9:]
            mujoco.mj_forward(m, d2)
            hits = g.robot_collisions(m, d2, skip, self_collide=True)
            # the bag has to hang clear of the robot too: its walls, seen from the base
            bag = [h for h in g.robot_collisions(m, d2, skip[1:], touch_ok=g.FINGERS[S] + g.FINGERS[L_], touch_tol=0.03) if h[1].startswith("bag")]
            if hits or bag:
                key = f"hit {(hits or bag)[0]}"
                why[key] = why.get(key, 0) + 1
                ok = False
                break
        if ok:
            return (q[:3], [(k[3:9], k[9:]) for k in (qs[1], qs[0], qs[2])]), why
    return None, why


def carry_bag(w, ctrl, to, res):
    """Lift the bag by both handles, drive it there and set it down."""
    m, d = w.m, w.d
    pl, why = grip_bag(w, ctrl)
    if pl is None:
        return f"can't take both handles {why}"
    base, (above, at, up) = pl
    start = w.bag()[0]
    g.drive_base(ctrl, base[0], pa.CLEAR_Y, base[2], clear_y=pa.CLEAR_Y)
    th.swing(w, ctrl, *[th.raised(q, 0.15, ctrl, s) for q, s in zip(above, (S, L_))], ignore=("bag",))
    for s in (S, L_):
        g.set_gripper(ctrl, s, 0.03, seconds=0.3)
    g.drive_base(ctrl, *base, clear_y=None, speed=0.25)
    th.play(ctrl, [above], 1.0)
    th.play(ctrl, [at], 1.2)
    ctrl.set(g.GRIPPER[L_], 0.0)
    g.close_gripper(ctrl, S)
    th.play(ctrl, [up], 2.0)
    ctrl.run(0.5)
    z = w.bag()[0][2]
    res["grip_N"] = [round(float(abs(d.actuator_force[m.actuator(g.GRIPPER[s]).id])), 1) for s in (S, L_)]
    res["lifted_cm"] = round(100 * float(z - start[2]), 1)
    used = {s: np.abs(d.actuator_force[ctrl.aids[s]]) / np.array([m.actuator_forcerange[a, 1] for a in ctrl.aids[s]]) for s in (S, L_)}
    res["share_of_arm_limit"] = {s: [round(float(x), 2) for x in v] for s, v in used.items()}
    if z - start[2] < 0.08:
        return "the bag didn't come up"
    go = to - start
    y0 = base[1]
    g.drive_base(ctrl, base[0], y0 - 0.35, base[2], clear_y=None, speed=0.3)
    g.drive_base(ctrl, base[0] + go[0], y0 - 0.35, base[2], clear_y=None, speed=0.3)
    g.drive_base(ctrl, base[0] + go[0], y0 + go[1], base[2], clear_y=None, speed=0.3)
    ctrl.run(0.5)
    if w.bag()[0][2] - start[2] < 0.05:
        return "dropped the bag"
    th.play(ctrl, [at], 2.0)
    ctrl.set(g.GRIPPER[L_], 0.035)
    g.set_gripper(ctrl, S, 0.035)
    th.play(ctrl, [above], 1.2)
    th.play(ctrl, [tuple(th.raised(q, 0.15, ctrl, s) for q, s in zip(above, (S, L_)))], 1.0)
    g.drive_base(ctrl, base[0] + go[0], pa.CLEAR_Y, base[2], clear_y=None)
    return None


def run(robot, load, on_step=None):
    warnings.filterwarnings("ignore")
    w = World(robot, load)
    ctrl = al.Controller(w.m, w.d, on_step=on_step)
    ctrl.run(1.5)
    res = dict(robot=robot, load_kg=load, inside_before=w.inside(), notes=[])
    t = w.d.time
    bad = carry_bag(w, ctrl, DROP_AT, res)
    res |= dict(carried=bad is None and w.inside() == res["inside_before"], inside_after=w.inside(), seconds=round(w.d.time - t),
                tilt_deg=round(float(np.degrees(np.arccos(np.clip(w.bag()[1][2, 2], -1, 1))))))
    if bad:
        res["notes"].append(bad)
    return res


def job(a):
    robot, load, mp4 = a
    t0 = time.time()
    frames, rend, on_step = [], [None], None
    if mp4:
        def on_step(m, d, c=[0]):  # noqa: B006
            c[0] += 1
            if c[0] % 100 == 0:
                if rend[0] is None:
                    rend[0] = mujoco.Renderer(m, 480, 640)
                rend[0].update_scene(d, "view")
                frames.append(rend[0].render().copy())
    try:
        r = run(robot, load, on_step)
    except Exception as e:
        import traceback

        r = dict(robot=robot, load_kg=load, notes=[repr(e), traceback.format_exc()[-700:]])
    if frames:
        import imageio

        Path(mp4).mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(Path(mp4) / f"bag_{robot}_{load:g}kg.mp4"), frames, fps=30)
    return judge(r | dict(wall_s=round(time.time() - t0)), "carried")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost")
    ap.add_argument("--loads", default="2,5,8", help="kg")
    ap.add_argument("--mp4", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(r, float(x), a.mp4) for x in a.loads.split(",") for r in a.robot.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            line = json.dumps(f.result(), default=float)
            print(line, flush=True)
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(line + "\n")


if __name__ == "__main__":
    main()
