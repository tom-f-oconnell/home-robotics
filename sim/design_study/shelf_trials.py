"""Counter-to-cupboard trials with real finger contact: can the robot put a dish away
on its shelf in the wall cupboard?

Isolates the cupboard step of unloading: the item starts on the counter (staged as in
the loading task), the robot grasps it with the loading task's grasps (plates: edge
pinch with fingers above and below; mugs and glasses: side grasp, upright), drives in
front of the cupboard and slides it in level onto its shelf, toward the back, lets go
and backs out. Success = it rests inside its shelf's bay, upright (cups) or flat
(plates). Orientation conventions (cups opening up or down) are not attempted.

    MUJOCO_GL=egl python sim/design_study/shelf_trials.py --variant pitch
    MUJOCO_GL=egl python sim/design_study/shelf_trials.py --variant pitch --cab-z0 1.50 --counter-z 0.91   # a measured kitchen
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim" / "dishwasher_loading"))
sys.path.insert(0, str(REPO / "sim" / "dish_unloading"))

import dishwasher_loading.aharobot_loading as al  # noqa: E402
from dish_unloading import scene  # noqa: E402
from dish_unloading.items import ITEM_TYPES  # noqa: E402

g = al.g
Z = np.array([0.0, 0.0, 1.0])
Y = np.array([0.0, 1.0, 0.0])
SIDE = al.SIDE
TYPES = ["dinner_plate", "side_plate", "mug", "glass", "bowl"]


def item_low(m, d, b, iR):
    """Lowest point of body b below its origin if it were turned to iR."""
    Rnow = d.xmat[b].reshape(3, 3)
    low = 0.0
    for k in range(m.ngeom):
        if m.geom_bodyid[k] != b:
            continue
        gc = Rnow.T @ (d.geom_xpos[k] - d.xpos[b])
        gR = iR @ (Rnow.T @ d.geom_xmat[k].reshape(3, 3))
        if m.geom_type[k] == mujoco.mjtGeom.mjGEOM_MESH:  # its box can stick out centimetres
            i = m.geom_dataid[k]
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            low = min(low, float((iR @ gc)[2] + (v @ gR[2]).min()))
        else:
            low = min(low, (iR @ gc)[2] - (np.abs(gR) @ m.geom_aabb[k, 3:])[2])
    return low


def upright(R):
    """Same heading, item z straight up."""
    x = R[:, 0] - Z * (R[:, 0] @ Z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-3 else np.array([1.0, 0, 0])
    return np.stack([x, np.cross(Z, x), Z], axis=1)


def shelf_targets(zone, t):
    """Item origin xy spots on the shelf, deepest first."""
    spec = ITEM_TYPES[t]
    if spec.kind == "hollow" and t != "bowl":
        return scene.shelf_spots(zone, t)
    cx = (zone.lo[0] + zone.hi[0]) / 2
    r = spec.dims[0] if spec.kind == "plate" else spec.dims[1]
    ys = [zone.hi[1] - r - 0.01, (zone.lo[1] + zone.hi[1]) / 2, zone.lo[1] + r + 0.01]
    return [(cx, y) for y in ys if zone.lo[1] + r - 0.02 <= y]


# Side-grasp height on cups as a fraction of their height (loading uses 0.55). Trials
# 2026-12-28, pitch arm: the mug turned 89 deg in the fingers at 0.55 while lifting and
# stayed upright at 0.75.
PINCH_FRAC = {"mug": 0.75}


def pick(ctrl, env, it, t, tr):
    m, d = env.model, env.data
    pre, grasp, opening = al.grasp_poses(m, d, it.name, t)
    if t in PINCH_FRAC:
        dz = (PINCH_FRAC[t] - 0.55) * ITEM_TYPES[t].dims[2]
        pre, grasp = (pre[0] + dz * Z, pre[1]), (grasp[0] + dz * Z, grasp[1])
    tr.stage = "plan pick"
    plan = g.plan_base(m, d, SIDE, [pre, grasp], near=grasp[0], ignore=[it.name], keep_out=al.chassis_blocked)
    if plan is None:
        tr.notes.append("no base pose reaches the grasp")
        return False
    tr.stage = "drive to pick"
    g.drive_base(ctrl, *plan.base, clear_y=-1.0, keep_out=al.chassis_blocked)
    if ITEM_TYPES[t].kind == "hollow":
        q_hi = np.array(plan.qs[0], float)
        q_hi[0] = min(q_hi[0] + 0.20, 1.15)
        ctrl.move_joints(SIDE, q_hi, 1.5)
        g.set_gripper(ctrl, SIDE, opening)
        ctrl.move_joints(SIDE, plan.qs[0], 1.0)
    else:
        g.set_gripper(ctrl, SIDE, opening)
        ctrl.move_joints(SIDE, plan.qs[0], 1.5)
    tr.stage = "grasp"
    g.move_tcp_pose(ctrl, SIDE, *grasp, seconds=1.2)
    g.close_gripper(ctrl, SIDE)
    g.move_tcp_pose(ctrl, SIDE, grasp[0] + 0.15 * Z, grasp[1], seconds=1.2)
    ctrl.run(0.3)
    b = m.body(it.name).id
    ok = g.holding(m, d, SIDE, it.name) and d.xpos[b][2] > scene.COUNTER_Z + 0.05
    if not ok:
        tr.notes.append("lost or never held the item when lifting")
    tilt = np.degrees(np.arccos(np.clip(abs(d.xmat[b].reshape(3, 3)[:, 2] @ Z), -1, 1)))
    tr.notes.append(f"item axis {tilt:.0f} deg from vertical after lifting")
    return ok


def place_on_shelf(ctrl, env, it, t, tr, shelf=None):
    m, d = env.model, env.data
    b = m.body(it.name).id
    zone = scene.make_zones()[shelf or env.layout.type_to_zone[t]]
    rel = g.grasp_transform(m, d, SIDE, it.name)
    iR = upright(d.xmat[b].reshape(3, 3).copy())
    low = item_low(m, d, b, iR)
    tr.notes.append(f"shelf {zone.name}, floor {zone.lo[2]:.2f} m")
    tr.stage = "plan place"
    plan = None
    stats = {}
    for xy in shelf_targets(zone, t):
        ipos = np.array([xy[0], xy[1], zone.lo[2] - low + 0.008])
        place = g.tcp_for_item(rel, ipos, iR)
        # slide in level from the front of the bay
        pre_i = np.array([ipos[0], zone.lo[1] - 0.10 - (ipos[1] - zone.lo[1]) * 0.0, ipos[2] + 0.01])
        pre = g.tcp_for_item(rel, pre_i, iR)
        plan = g.plan_base(m, d, SIDE, [pre, place], near=ipos[:2], ignore=[it.name], keep_out=al.chassis_blocked,
                           radii=tuple(np.arange(0.45, 0.70, 0.04)), n_dirs=36, stats=stats)
        if plan is not None:
            tr.notes.append(f"spot y={xy[1]:.2f} ({xy[1] - zone.lo[1]:.2f} m into the shelf)")
            break
    if plan is None:
        tr.notes.append("no base pose reaches any spot on the shelf with this grasp")
        hits = sorted(stats.pop("hits", {}).items(), key=lambda kv: -kv[1])[:5]
        tr.notes.append(f"planner rejections: {stats}, top contacts: {hits}")
        return False
    tr.stage = "carry"
    p_now = g.tcp_pose(m, d, SIDE)[0]
    q_carry, err = ctrl.ik_pose(SIDE, np.array([p_now[0], p_now[1], max(p_now[2], 1.15)]), place[1])
    if err < 0.02:
        ctrl.move_joints(SIDE, q_carry, 2.0)
    g.drive_base(ctrl, *plan.base, clear_y=-1.0, keep_out=al.chassis_blocked)
    if not g.holding(m, d, SIDE, it.name):
        tr.notes.append("dropped while carrying")
        return False
    tr.stage = "place"
    ctrl.move_joints(SIDE, plan.qs[0], 2.0)
    ctrl.move_joints(SIDE, plan.qs[1], 2.0)
    g.set_gripper(ctrl, SIDE, 0.05, seconds=0.8)
    pr, Rr = g.tcp_pose(m, d, SIDE)
    back = pr - 0.14 * Y
    q_back, err = ctrl.ik_pose(SIDE, back, Rr)
    if err < 0.02:
        ctrl.move_joints(SIDE, q_back, 1.2)
    ctrl.run(1.5)
    c = d.xipos[b]
    Rf = d.xmat[b].reshape(3, 3)
    inside = bool(np.all(c[:2] > zone.lo[:2] - 0.01) and np.all(c[:2] < zone.hi[:2] + 0.01)
                  and zone.lo[2] - 0.01 < c[2] < zone.hi[2])
    level = bool(Rf[:, 2] @ Z > 0.9)
    tr.notes.append(f"rests at y={c[1]:.2f}, z={c[2]:.2f}, item z.up={Rf[:, 2] @ Z:.2f}")
    tr.success = inside and level
    tr.stage = "done"
    return tr.success


def run(seed, t, variant, cab_z0=None, on_step=None, counter_z=None, shelf=None, lift_extra=0.0):
    al.VARIANT = variant
    al.LIFT_EXTRA = lift_extra
    if counter_z is not None:
        scene.set_counter_height(counter_z)
    if cab_z0 is not None:
        scene.set_cupboard_height(cab_z0)
    env, it = al.build(seed, t)
    ctrl = al.Controller(env.model, env.data, on_step=on_step)
    tr = al.Trial(it.name, t)
    ctrl.run(1.0)
    tr.grasped = pick(ctrl, env, it, t, tr)
    if tr.grasped:
        place_on_shelf(ctrl, env, it, t, tr, shelf)
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pitch", choices=("stock", "pitch"))
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--counter-z", type=float, default=None, help="counter top height (m), default 0.90")
    ap.add_argument("--cab-z0", type=float, default=None, help="bottom shelf floor (m), default 1.40")
    ap.add_argument("--shelf", default=None,
                    help="put every item on this shelf, e.g. shelf_0_0 (bottom, left bay) or shelf_1_1, "
                         "instead of the layout's own")
    ap.add_argument("--lift-extra", type=float, default=0.0, help="HYPOTHETICAL taller lifts, metres")
    ap.add_argument("--gif", default=None, help="folder for GIFs")
    args = ap.parse_args()
    rows = []
    for seed in args.seeds:
        for t in args.types:
            frames, rend = [], [None]

            def on_step(m, d, k=[0]):
                k[0] += 1
                if k[0] % 100:
                    return
                if rend[0] is None:
                    rend[0] = mujoco.Renderer(m, 360, 480)
                rend[0].update_scene(d, "cupboard_cam")
                frames.append(rend[0].render())

            t0 = time.time()
            if not any(i.type == t for i in al.loading_layout(seed).items):
                continue  # this layout has none
            tr = run(seed, t, args.variant, args.cab_z0, on_step if args.gif else None, args.counter_z, args.shelf, args.lift_extra)
            row = dict(seed=seed, type=t, success=bool(tr.success), grasped=bool(tr.grasped), stage=tr.stage,
                       notes=tr.notes, wall_s=round(time.time() - t0, 1))
            print(json.dumps(row), flush=True)
            rows.append(row)
            if frames:
                import imageio

                os.makedirs(args.gif, exist_ok=True)
                imageio.mimsave(os.path.join(args.gif, f"shelf_{args.variant}{'_lift' if args.lift_extra else ''}_{t}_seed{seed}.gif"), frames,
                                duration=0.05, loop=0)
    n = sum(r["success"] for r in rows)
    print(f"put away {n} of {len(rows)}")


if __name__ == "__main__":
    main()
