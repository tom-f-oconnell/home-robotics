"""Load the dishwasher with the whole robot, choosing the pick with GraspGen-X or with the
hand-written rules. Same scenes, motions and success check as sim/dishwasher_loading.

    python robot_trials.py --robots tall_stock_gripper pitch --seeds 0 1 2 --types plate cutlery

For each dish, `rule` runs that task's own trial. `model` walks down GraspGen-X's ranking
and takes the first proposal that (1) keeps the hand clear of the counter, (2) this arm can
reach from some base position, and (3) can also be put into the rack held that way. The rest
of the trial is the same code. If none of the first --tries passes, the trial counts as failed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

import dishes
import hand_bench as hb

al, g = hb.al, hb.g
from dish_unloading.items import ITEM_TYPES  # noqa: E402


def proposals(name: str, gripper: str, poses, cloud, p0, R0, n: int):
    """The first n clearly different proposals the hand has room for, as (rank, pos, R,
    opening) in the world, for a dish lying at (p0, R0)."""
    t = dishes.select(name)
    staging = {"plate": "at_edge", "hollow": "upright", "cutlery": "flat"}[ITEM_TYPES[t].kind]
    m, d, _ = hb.build(name, staging, gripper)
    hand = hb.Hand(m, d)
    q = m.jnt_qposadr[m.body("dish").jntadr[0]]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R0.ravel())
    d.qpos[q:q + 7] = np.r_[p0, quat]
    pts = p0 + cloud @ R0.T
    out = []
    for k, T in enumerate(poses):
        pos, R = p0 + R0 @ T[:3, 3], R0 @ T[:3, :3].astype(float)
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if not hb.different(pos, R, [(o[1], o[2]) for o in out]):
            continue
        # at most two per direction of the hand: what an arm can reach depends mostly on that
        if sum(not hb.different(pos, R, [(pos, o[2])]) for o in out) >= 2:
            continue
        fit = hb.fit_grasp(m, d, hand, pos, R, pts)
        if fit is not None:
            out.append((k, fit[0], R, fit[1]))
        if len(out) >= n:
            break
    return out


BUDGET = 90.0  # s of planning per dish
QUICK = dict(n_dirs=12, yaw_offsets=(0.0, 0.5, -0.5), keep_out=al.chassis_blocked)


def choose(env, name, t, props):
    """First proposal the arm can both pick with and place with, or None."""
    t0 = time.time()
    m, d = env.model, env.data
    b = m.body(name).id
    p, R = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    why = []
    for k, pos, Rt, opening in props:
        for Q in (Rt, Rt @ np.diag([-1.0, -1.0, 1.0])):  # the fingers are interchangeable
            pick = [(pos - 0.10 * Q[:, 2], Q), (pos, Q)]
            if g.plan_base(m, d, al.SIDE, pick, near=pos, ignore=[name], radii=(0.30, 0.42, 0.54), self_collide=al.PLANNER,
                           **QUICK) is None:
                why.append("pick")
                if time.time() - t0 > BUDGET:
                    return None, None, None, why + ["out of time"]
                continue
            rel = (Q.T @ (p - pos), Q.T @ R)
            for pre, place in PLACE(env, name, t, rel, regrasped=True)[:4]:
                if g.plan_base(m, d, al.SIDE, [pre, place], near=place[0], ignore=[name],
                               radii=(0.35, 0.45, 0.55), self_collide=al.PLANNER, **QUICK) is not None:
                    return k, pick, opening, why
            why.append("place")
            if time.time() - t0 > BUDGET:
                return None, None, None, why + ["out of time"]
    return None, None, None, why


PLACE, RULE = al.place_candidates, al.grasp_poses


def job(args):
    robot, dish, seed, how, poses, cloud, n, planner, bowl_mode, hand, jitter, noslip, cup_mode, item_jitter, dishwasher = args
    t0 = time.time()
    t = dishes.select(dish)
    al.ITEM_JITTER = item_jitter
    al.scene.use_dishwasher(dishwasher)
    al.VARIANT, al.GRIPPER, al.BOWL_JITTER, al.NOSLIP = robot, hand, jitter, noslip
    # Without the planner the arm swings straight to the pre-grasp pose, and the hand often
    # knocks the plate away before it gets there.
    al.PLANNER = planner
    al.grasp_poses, al.place_candidates = RULE, PLACE
    row = dict(robot=robot, dish=dish, type=t, seed=seed, how=how)
    try:
        if how == "rule":
            roll = ITEM_TYPES[t].kind == "hollow" and (bowl_mode if t == "bowl" else cup_mode) == "roll_over"
            tr = al.run_trial(seed, t, regrasp="roll_over" if roll else bowl_mode if t == "bowl" else None,
                              wide_wrist=roll and al.WRIST_CONTROLLER)
        else:
            env, it = al.build(seed, t)
            al.Controller(env.model, env.data).run(1.0)
            b = env.model.body(it.name).id
            grip = "wide_flat_pads" if robot == "tall" else "stock"
            props = proposals(dish, grip, poses, cloud, env.data.xpos[b].copy(),
                              env.data.xmat[b].reshape(3, 3).copy(), n)
            rank, pick, opening, why = choose(env, it.name, t, props)
            row |= dict(rank=rank, offered=len(props), rejected={w: why.count(w) for w in set(why)})
            if pick is None:
                row |= dict(success=False, grasped=False, stage="choose", notes=[])
                return row | dict(wall_s=round(time.time() - t0, 1))
            al.grasp_poses = lambda *a: (pick[0], pick[1], opening)
            al.place_candidates = lambda env, name, t, rel, regrasped=False, **k: PLACE(env, name, t, rel, regrasped=True, **k)
            tr = al.run_trial(seed, t, regrasp=False)
        row |= dict(success=bool(tr.success), grasped=bool(tr.grasped), stage=tr.stage, notes=tr.notes[-8:])
    except ValueError as e:  # this layout has no such item
        row |= dict(success=None, notes=[str(e)])
    return row | dict(wall_s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["tall_stock_gripper", "pitch"])
    ap.add_argument("--dishes", nargs="+", help="default: all of the --types")
    ap.add_argument("--types", nargs="+", default=["plate", "cutlery", "hollow"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--how", nargs="+", default=["rule", "model"])
    ap.add_argument("--bowl-mode", default="held_two_hands", help="roll_over: one hand, needs --hand wide_flat_pads")
    ap.add_argument("--cup-mode", default="tip_over", choices=("tip_over", "roll_over"),
                    help="push cups over and re-pick them, or grip them across and roll the wrist")
    ap.add_argument("--item-jitter", type=float, default=0.0, help="the same for everything but bowls")
    ap.add_argument("--hand", help="gripper option (robot/aharobot/variants.py); default: the robot's own")
    ap.add_argument("--bowl-jitter", type=float, default=0.0, help="move each bowl's start by up to this many metres")
    ap.add_argument("--noslip", type=int, default=10, help="0 as in the first results: held dishes creep out of the fingers")
    ap.add_argument("--dishwasher", choices=("simple", "real"), default="simple")
    ap.add_argument("--tries", type=int, default=12)
    ap.add_argument("--clouds", default="outputs/clouds.npz")
    ap.add_argument("--grasps", default="outputs/grasps.npz")
    ap.add_argument("--out", default="outputs/robot_trials.json")
    ap.add_argument("--jobs", type=int, default=mp.cpu_count())
    ap.add_argument("--resume", action="store_true", help="keep the rows already in --out")
    ap.add_argument("--no-planner", action="store_true", help="swing the arm straight to each pose")
    args = ap.parse_args()
    model = "model" in args.how  # the rules need no proposals
    G, C = (np.load(args.grasps), np.load(args.clouds)) if model else ({}, {})
    todo = []
    for n in args.dishes or dishes.ALL:
        if not args.dishes and ITEM_TYPES[dishes.select(n)].kind not in args.types:
            continue
        for robot in args.robots:
            key = f"{n}|{'wide_flat_pads' if robot == 'tall' else 'stock'}|poses"
            grasps, cloud = (G[key][:1500], C[n]) if model else (None, None)
            todo += [(robot, n, s, how, grasps, cloud, args.tries, not args.no_planner, args.bowl_mode, args.hand,
                      args.bowl_jitter, args.noslip, args.cup_mode,
                      args.item_jitter, args.dishwasher) for s in args.seeds for how in args.how]
    # carry on from an earlier, interrupted run
    rows = json.loads(Path(args.out).read_text()) if args.resume else []
    done = {(r["robot"], r["dish"], r["seed"], r["how"]) for r in rows}
    todo = [j for j in todo if j[:4] not in done]
    with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=4) as pool:  # workers grow by ~100 MB a dish
        for r in pool.imap_unordered(job, todo, chunksize=1):
            if r["success"] is None:
                continue
            rows.append(r)
            print(json.dumps(r), flush=True)
            Path(args.out).write_text(json.dumps(rows, indent=1))
    for robot in args.robots:
        for how in args.how:
            q = [r for r in rows if r["robot"] == robot and r["how"] == how]
            print(f"{robot:20} {how:6} loaded {sum(r['success'] for r in q)} of {len(q)}, "
                  f"picked up {sum(r['grasped'] for r in q)}")


if __name__ == "__main__":
    main()
