"""How often do big arm moves hit something, with and without the motion planner?

Random moves between poses the hand really has to reach: over the counter, in the open
dishwasher and in the first cupboard shelf. The base stands still; each move is run in the
simulation with the usual motion and with robot/aharobot/planning.py, from the same start.
A move is a bump when the arm presses on the kitchen or on the robot itself, and it has
arrived when the hand ends within 2 cm of the goal.

    python sim/design_study/planner_bench.py --robot tall_stock_gripper pitch --moves 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("robot/aharobot", "sim/dishwasher_loading", "sim/dish_unloading"):
    sys.path.insert(0, str(REPO / p))
from dishwasher_loading import aharobot_loading as al  # noqa: E402
from planning import ArmPlanner, Bumps  # noqa: E402

g, scene, Z = al.g, al.scene, al.Z
S = "r"


def goals(rng, bx):
    """Random hand pose (pos, R) in one of three places, for a base standing at x = bx."""
    where = rng.choice(["counter", "rack", "shelf"])
    a = rng.uniform(-0.6, 0.6)
    fwd = np.array([np.sin(a), np.cos(a), 0.0])
    if where == "counter":
        pos = np.array([bx + rng.uniform(-0.4, 0.4), rng.uniform(0.08, 0.30), scene.COUNTER_Z + rng.uniform(0.06, 0.18)])
        R = g.tcp_frame(-Z, np.array([np.cos(a), np.sin(a), 0])) if rng.random() < 0.5 else g.tcp_frame(fwd, np.cross(fwd, Z))
    elif where == "rack":
        x = np.mean(scene.DW_X)
        pos = np.array([x + rng.uniform(-0.2, 0.2), rng.uniform(-0.45, -0.15), rng.uniform(0.40, 0.65)])
        R = g.tcp_frame(-Z, np.array([np.cos(a), np.sin(a), 0]))
    else:
        zone = scene.make_zones()["shelf_0_0"]
        pos = np.array([rng.uniform(zone.lo[0] + 0.05, zone.hi[0] - 0.05), zone.lo[1] + rng.uniform(0.0, 0.08),
                        zone.lo[2] + rng.uniform(0.05, 0.12)])
        R = g.tcp_frame(fwd, np.cross(fwd, Z))
    return where, pos, R


def poses_from(ctrl, planner, base, rng, tries=40):
    """Clear arm poses for random goals reachable from one base pose: [(where, q), ...]."""
    m, d = ctrl.m, ctrl.d
    for j, v in zip(("base_x", "base_y", "base_yaw"), base):
        d.qpos[m.joint(j).qposadr[0]] = v
    mujoco.mj_forward(m, d)
    planner.begin(S, 0.005, None)
    out = []
    for _ in range(tries):
        where, pos, R = goals(rng, base[0])
        shoulder = d.xanchor[ctrl.jids[S][1]][:2]
        if not 0.15 < np.linalg.norm(pos[:2] - shoulder) < 0.8:
            continue
        q, err = ctrl.ik_pose(S, pos, R, iters=80)
        if err < 0.005 and planner.free(q):
            out.append((where, q))
        if len(out) >= 6:
            break
    return out


def bench(robot, moves, seed):
    al.VARIANT = robot
    env, _ = al.build(0, "mug")
    m, d = env.model, env.data
    # the staged mug is not part of this: park it far away
    a = m.jnt_qposadr[m.body_jntadr[m.body(env.layout.items[0].name).id]]
    d.qpos[a:a + 3] = [3, 3, 0.2]
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(seed)
    ctrl = al.Controller(m, d)
    planner = ArmPlanner(ctrl)
    bumps = Bumps(m, S)
    ctrl.on_step = bumps
    home = d.qpos.copy()
    rows = []
    while len(rows) < moves:
        yaw = np.pi / 2 + rng.uniform(-0.6, 0.6)
        base = (rng.uniform(-0.8, -0.1) if rng.random() < 0.4 else rng.uniform(0.35, 1.0), rng.uniform(-0.6, -0.1), yaw)
        if al.chassis_blocked(*base):
            continue
        d.qpos[:] = home
        ps = poses_from(ctrl, planner, base, rng)
        kinds = [(p, q) for i, p in enumerate(ps) for q in ps[i + 1:] if p[0] != q[0]]
        for (w0, q0), (w1, q1) in kinds[:3]:
            row = dict(robot=robot, move=f"{w0}-{w1}")
            start = d.qpos.copy()
            start[ctrl.qadr[S]] = q0
            d.qpos[:] = start
            mujoco.mj_forward(m, d)
            if not ctrl.is_big_move(S, q1):
                continue
            for mode in ("usual", "planner"):
                mujoco.mj_resetData(m, d)
                d.qpos[:] = start
                for act in range(m.nu):
                    j = m.actuator_trnid[act, 0]
                    if not m.joint(j).name.startswith("base"):
                        d.ctrl[act] = d.qpos[m.jnt_qposadr[j]]
                mujoco.mj_forward(m, d)
                ctrl.run(0.1)
                bumps.reset()
                t0, s0 = time.time(), d.time
                planner.log.clear()
                ctrl.planner = planner if mode == "planner" else None
                ctrl.move_joints(S, q1, 2.0)
                d2 = mujoco.MjData(m)
                d2.qpos[:] = d.qpos
                d2.qpos[ctrl.qadr[S]] = q1
                mujoco.mj_kinematics(m, d2)
                ctrl.planner = None
                ctrl.run(0.3)
                err = np.linalg.norm(g.tcp_pose(m, d2, S)[0] - g.tcp_pose(m, d, S)[0])
                row[mode] = dict(bump=bool(bumps.force > 0), force=round(float(bumps.force), 1), arrived=bool(err < 0.02),
                                 sim_s=round(d.time - s0 - 0.3, 2), wall_s=round(time.time() - t0, 2), hits=bumps.pairs)
                if mode == "planner":
                    row[mode]["plan"] = dict(planner.log[-1])
            rows.append(row)
            print(json.dumps(row), flush=True)
            if len(rows) >= moves:
                break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", nargs="+", default=["tall_stock_gripper", "pitch"])
    ap.add_argument("--moves", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for robot in args.robot:
        summary(robot, bench(robot, args.moves, args.seed))


def summary(robot, rows):
    n = len(rows)
    for mode in ("usual", "planner"):
        r = [x[mode] for x in rows]
        print(f"{robot:20} {mode:8} clean {sum(not x['bump'] and x['arrived'] for x in r)} of {n}, bumped "
              f"{sum(x['bump'] for x in r)}, didn't arrive {sum(not x['arrived'] for x in r)}, "
              f"worst force {max(x['force'] for x in r):.0f} N, move time median {np.median([x['sim_s'] for x in r]):.1f} s")
    p = [x["planner"]["plan"] for x in rows]
    print(f"{robot:20} planning: {sum(x['how'] == 'direct' for x in p)} direct, {sum(x['how'] == 'over' for x in p)} "
          f"up and over, {sum(x['how'] == 'planned' for x in p)} around something, {sum(x['how'] == 'failed' for x in p)} failed; median {np.median([x['seconds'] for x in p]):.2f} s, "
          f"longest {max(x['seconds'] for x in p):.2f} s")


if __name__ == "__main__":
    main()
