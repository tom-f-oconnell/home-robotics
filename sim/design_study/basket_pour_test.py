"""Can the HYPOTHETICAL pitch-arm AhaRobot empty the cutlery basket over the counter?

A simpler, time-limited test than the unloading expert's planned tip/pour (whose
search over many 10-pose chains takes hours with the pitch arm's planner). The robot
lifts the basket out of the lower rack by its tab (the expert's own grasp), drives to
hold it 50 cm above the counter, and then only turns one joint (wrist pitch by default), step
by step, first one way and then the other. Pieces that end up outside the basket count
as emptied. Run once with the wrist roll as grasped and once turned 90 deg, because
the basket can swing freely about the line where the fingers touch its tab.

    MUJOCO_GL=egl python sim/design_study/basket_pour_test.py --seed 0 --roll 0
    MUJOCO_GL=egl python sim/design_study/basket_pour_test.py --seed 0 --roll 90
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim" / "dish_unloading"))

from dish_unloading import scene  # noqa: E402
from dish_unloading.aharobot_unload import G, AhaRobotUnloader, AhaRobotUnloadEnv  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pitch", choices=("stock", "pitch"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--roll", type=float, default=0.0, help="extra wrist roll before tilting (deg)")
    ap.add_argument("--hold-z", type=float, default=0.50, help="TCP height above the counter (m)")
    ap.add_argument("--gripper", default="stock", help="stock, or the hypothetical flat_pads")
    ap.add_argument("--joint", type=int, default=4,
                    help="arm joint to turn: 4 = wrist pitch, 3 = elbow (index into lift, yaw, shoulder, elbow, wrist, roll)")
    ap.add_argument("--time-limit", type=int, default=900, help="seconds of wall time")
    args = ap.parse_args()
    t0 = time.time()
    out = dict(variant=args.variant, seed=args.seed, roll=args.roll, gripper=args.gripper, joint=args.joint)

    def timeout(*_):
        out.update(result="time limit", wall_s=round(time.time() - t0, 1))
        print(json.dumps(out), flush=True)
        sys.exit(2)

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.time_limit)

    env = AhaRobotUnloadEnv(variant=args.variant, gripper=args.gripper)
    env.reset(seed=args.seed)
    u = AhaRobotUnloader(env)
    e, s = env, u.side
    m, d, ctrl = e.model, e.data, e.ctrl
    name = "cutlery_basket"
    bid = m.body(name).id
    loose = [name] + [i.name for i in e.layout.to_unload]
    pieces = u._cutlery()
    out["pieces"] = len(pieces)

    # grasp and lift: the unloading expert's own steps (AhaRobotUnloader.dump_basket)
    gh = m.geom("basket_handle").id
    top = d.geom_xpos[gh] + d.geom_xmat[gh].reshape(3, 3) @ [0, 0, m.geom_size[gh][2]]
    Rb = d.xmat[bid].reshape(3, 3)
    Rt = G.tcp_frame([0, 0, -1.0], Rb[:, 0])
    tcp = top - [0, 0, 0.04]
    pre = (tcp + [0, 0, 0.12], Rt)
    plan = u._plan([pre, (tcp, Rt)], near=tcp[:2], ignore=loose)
    if plan is None:
        out.update(result="no base pose reaches the basket handle")
        return print(json.dumps(out))
    G.set_gripper(ctrl, s, 0.025, 0.3)
    u._go(plan)
    G.move_tcp_pose(ctrl, s, *pre, seconds=1.0)
    G.move_tcp_pose(ctrl, s, tcp, Rt, seconds=1.0)
    G.close_gripper(ctrl, s)
    if not G.holding(m, d, s, name):
        out.update(result="fingers not both on the basket handle")
        return print(json.dumps(out))
    p, Rn = G.tcp_pose(m, d, s)
    G.move_tcp_pose(ctrl, s, p + [0, 0, 0.30], Rn, seconds=2.5)
    if not G.holding(m, d, s, name):
        out.update(result="basket slipped while lifting")
        return print(json.dumps(out))
    u._travel_lift()
    out["lifted_s"] = round(time.time() - t0, 1)

    # hold it over the bare counter
    plan = None
    for cx, cy in ((-0.55, 0.25), (-0.60, 0.20), (-0.50, 0.30)):
        hold = (np.array([cx, cy, scene.COUNTER_Z + args.hold_z]), Rn)
        plan = u._plan([hold], near=(cx - 0.25, cy), ignore=loose)
        if plan is not None:
            break
    if plan is None:
        out.update(result="no base pose holds the basket over the counter")
        return print(json.dumps(out))
    G.drive_base(ctrl, *plan.base, clear_y=-1.0, speed=0.3,
                 keep_out=lambda x, y, yaw: u._footprint_blocked(x, y, yaw, margin=0.02))
    G.move_tcp_pose(ctrl, s, *hold, seconds=2.0)
    ctrl.run(1.0)
    if not G.holding(m, d, s, name):
        out.update(result="basket dropped while driving")
        return print(json.dumps(out))
    out["held_over_counter_s"] = round(time.time() - t0, 1)
    out["basket_bottom_above_counter_m"] = round(float(d.xpos[bid][2] - scene.COUNTER_Z), 3)

    adr = ctrl.qadr[s]
    lo, hi = m.jnt_range[ctrl.jids[s], 0], m.jnt_range[ctrl.jids[s], 1]
    q = np.array([d.qpos[a] for a in adr])
    if args.roll:
        q[5] = np.clip(q[5] + np.deg2rad(args.roll), lo[5], hi[5])
        ctrl.move_joints(s, q, 1.5, transit=False) if ctrl.pitch_arm else ctrl.move_joints(s, q, 1.5)
        ctrl.run(0.5)
    q0 = q.copy()
    log = []
    for sgn in (1, -1):
        for k in range(1, 9):
            qk = q0.copy()
            j = args.joint
            qk[j] = np.clip(q0[j] + sgn * np.deg2rad(15 * k), lo[j], hi[j])
            ctrl.move_joints(s, qk, 0.8, transit=False) if ctrl.pitch_arm else ctrl.move_joints(s, qk, 0.8)
            ctrl.run(0.4)
            gz = G.tcp_pose(m, d, s)[1][:, 2]
            bz = d.xmat[bid].reshape(3, 3)[:, 2]
            n_out = sum(not u._in_basket(n) for n in pieces)
            log.append(dict(joint_deg=round(float(np.rad2deg(qk[j] - q0[j]))),
                            gripper_tilt=round(float(np.degrees(np.arccos(np.clip(-gz @ Z, -1, 1))))),
                            basket_tilt=round(float(np.degrees(np.arccos(np.clip(bz @ Z, -1, 1))))),
                            out=n_out, held=bool(G.holding(m, d, s, name))))
            if n_out == len(pieces) or not log[-1]["held"]:
                break
        if log[-1]["out"] == len(pieces) or not log[-1]["held"]:
            break
        ctrl.move_joints(s, q0, 2.0, transit=False) if ctrl.pitch_arm else ctrl.move_joints(s, q0, 2.0)
        ctrl.run(0.5)
    ctrl.run(1.0)
    n_out = sum(not u._in_basket(n) for n in pieces)
    on_counter = sum(1 for n in pieces if not u._in_basket(n) and abs(e.item_center(n)[2] - scene.COUNTER_Z) < 0.05)
    out.update(result="done", emptied=n_out, on_counter=on_counter, max_basket_tilt=max(r["basket_tilt"] for r in log),
               max_gripper_tilt=max(r["gripper_tilt"] for r in log), still_held=bool(G.holding(m, d, s, name)),
               steps=log, wall_s=round(time.time() - t0, 1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
