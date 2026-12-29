"""Why does the dinner plate slip? Same plate, same scripted loading trial, on the stock
AhaRobot and the HYPOTHETICAL pitch-arm variant, with the stock curved fingers or the
hypothetical flat rubber pads (dish_unloading.robot gripper="flat_pads").

While the plate is held it logs, every 50 physics steps: finger contacts on the plate,
total normal force, how far the plate has turned in the hand since the fingers closed,
the gripper actuator force and the TCP height. Prints a summary per run.

    MUJOCO_GL=egl python sim/design_study/plate_grip_bench.py --variant pitch --gripper flat_pads
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim" / "dishwasher_loading"))
sys.path.insert(0, str(REPO / "sim" / "dish_unloading"))

import dishwasher_loading.aharobot_loading as al  # noqa: E402
from dish_unloading.robot import scene_with_aharobot  # noqa: E402

g = al.g
SIDE = al.SIDE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pitch", choices=("stock", "pitch"))
    ap.add_argument("--gripper", default="stock", choices=("stock", "flat_pads", "wide_flat_pads"))
    ap.add_argument("--item", default="dinner_plate")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    al.VARIANT = args.variant
    al.attach_robot = lambda xml, wide_wrist=False: scene_with_aharobot(xml, gripper=args.gripper,
                                                                        variant=args.variant)
    for seed in args.seeds:
        env, it = al.build(seed, args.item)
        name = it.name
        log, st = [], {"k": 0, "R0": None}

        def on_step(m, d):
            st["k"] += 1
            if st["k"] % 50:
                return
            b = m.body(name).id
            fingers = {m.body(f"link_{SIDE}7r").id, m.body(f"link_{SIDE}7l").id}
            n, fn = 0, 0.0
            f6 = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (b1 == b and b2 in fingers) or (b2 == b and b1 in fingers):
                    mujoco.mj_contactForce(m, d, i, f6)
                    n += 1
                    fn += abs(f6[0])
            held = g.holding(m, d, SIDE, name)
            _, Rt = g.tcp_pose(m, d, SIDE)
            Ri = d.xmat[b].reshape(3, 3)
            rel = Rt.T @ Ri
            if held and st["R0"] is None:
                st["R0"] = rel.copy()
            turn = None
            if st["R0"] is not None:
                c_ = (np.trace(st["R0"].T @ rel) - 1) / 2
                turn = float(np.degrees(np.arccos(np.clip(c_, -1, 1))))
            act = m.actuator(f"{SIDE}_gripper").id
            log.append(dict(t=round(d.time, 2), held=held, contacts=n, normal_N=round(fn, 1),
                            turn_deg=None if turn is None else round(turn, 1),
                            grip_N=round(float(d.actuator_force[act]), 1),
                            tcp_z=round(float(g.tcp_pose(m, d, SIDE)[0][2]), 3)))

        # run_trial builds its scene through al.build; hand it this one
        al_build = al.build
        al.build = lambda *a, **k: (env, it)
        try:
            tr = al.run_trial(seed, args.item, on_step=on_step)
        finally:
            al.build = al_build
        heldlog = [r for r in log if r["turn_deg"] is not None]
        first = next((r for r in heldlog if r["held"]), None)
        lost = next((r for r in heldlog if not r["held"]), None)
        before = [r for r in heldlog if r["held"]]
        out = dict(variant=args.variant, gripper=args.gripper, item=args.item, seed=seed, success=bool(tr.success),
                   stage=tr.stage, notes=tr.notes[-2:],
                   held_from_t=first and first["t"], lost_at_t=lost and lost["t"],
                   max_turn_in_hand_deg=max((r["turn_deg"] for r in before), default=None),
                   mean_contacts=round(float(np.mean([r["contacts"] for r in before])), 1) if before else None,
                   mean_normal_N=round(float(np.mean([r["normal_N"] for r in before])), 1) if before else None,
                   grip_actuator_N=before[-1]["grip_N"] if before else None,
                   last_held=before[-3:] if before else None, first_lost=lost)
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
