"""Try single grasps with AhaRobot's hand on its own (no arm), with real contact and no welds
between hand and dish: approach, close, lift 15 cm, shake. Compares GraspGen-X's proposals
with the hand-written rules in sim/dishwasher_loading.

    python hand_bench.py --grasps outputs/grasps.npz --out outputs/hand_bench.json

This isolates the grasp: whether an arm can get the hand there is robot_trials.py's job.
The hand is the same on every robot in variants.py except "tall", which has wide flat pads
(--gripper wide_flat_pads).

A proposal is skipped, not counted as a failure, when the hand would hit the counter or
the dish on the way in: the model never sees the counter, and its makers filter the same
way. "best" is the top-scored proposal left; "tried" and "held" cover the first few
clearly different ones.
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

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "sim" / "dishwasher_loading"), str(REPO / "robot" / "aharobot")]
import grasping as g  # noqa: E402
import variants  # noqa: E402
from dish_unloading import grasp_choices, items, scene  # noqa: E402
from dish_unloading.scene import quat_from_axes  # noqa: E402
from dishwasher_loading import aharobot_loading as al  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])
TOP = scene.COUNTER_Z
APPROACH = 0.10  # m, straight-line approach along the hand's own axis


# ------------------------------------------------------------------------------- scene
def stagings(t: str) -> list[str]:
    kind = items.ITEM_TYPES[t].kind
    return {"plate": ["at_edge", "flat"], "hollow": ["upright", "upside_down"], "cutlery": ["flat"]}[kind]


def build(name: str, staging: str, gripper: str):
    """Counter, one settled dish, and the hand held by a mocap body. Returns model, data."""
    t = dishes.select(name)
    pos, quat = al.staged_pose(t)
    if staging == "flat" and items.ITEM_TYPES[t].kind == "plate":
        pos = [pos[0], 0.32, pos[2]]
    if staging == "upside_down":
        pos = [pos[0], pos[1], pos[2] + items.ITEM_TYPES[t].dims[2]]
        quat = quat_from_axes(x=[1, 0, 0], z=[0, 0, -1])
    x = al.STAGE[0]
    spec = mujoco.MjSpec.from_string(f"""<mujoco><compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/><size memory="100M"/>
      <default><default class="item"><geom friction="0.9 0.01 0.001" condim="4" solref="0.004 1"
        solimp="0.95 0.99 0.001"/></default></default>
      <asset>{items.asset_xml()}</asset><worldbody><light pos="{x} -1 2.5" dir="0 0.5 -1"/>
      <geom name="counter" type="box" pos="{x} 0.325 {TOP - 0.02}" size="0.8 0.325 0.02" friction="0.8 0.01 0.001"
        rgba=".6 .55 .5 1"/>
      {items.item_xml("dish", t, pos, quat)}
      <body name="goal" mocap="true"/><body name="hand"><freejoint/><inertial pos="0 0 0" mass="0.3"
        diaginertia="0.001 0.001 0.001"/></body></worldbody></mujoco>""")
    robot = variants.make_spec("stock", gripper=gripper)
    wrist = robot.body("link_r6")
    for j in list(wrist.joints):
        robot.delete(j)
    spec.body("hand").add_frame().attach_body(wrist, "", "")
    for b in spec.bodies:
        if b.name in ("hand", "link_r6", "link_r7r", "link_r7l"):
            b.gravcomp = 1
    e = spec.add_equality()
    e.type, e.objtype = mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
    e.name1, e.name2 = "goal", "hand"
    e.data[:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    e.solref = [0.01, 1]
    m = spec.compile()
    d = mujoco.MjData(m)
    return m, d, t


class Hand:
    def __init__(self, m, d):
        self.m, self.d = m, d
        mujoco.mj_forward(m, d)
        b, s = m.body("hand").id, m.site("r_tcp").id
        Rb = d.xmat[b].reshape(3, 3)
        self.rel = (Rb.T @ (d.site_xpos[s] - d.xpos[b]), Rb.T @ d.site_xmat[s].reshape(3, 3))
        self.q = m.jnt_qposadr[m.body("hand").jntadr[0]]
        self.f = [m.jnt_qposadr[m.joint(j).id] for j in ("joint_r7r", "joint_r7l")]
        self.act = m.actuator("r_gripper").id
        self.max_open = m.joint("joint_r7r").range[1]

    def body_pose(self, pos, R):
        Rb = R @ self.rel[1].T
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rb.ravel())
        return pos - Rb @ self.rel[0], q

    def put(self, pos, R, opening):
        """Teleport there (for collision checks and the start pose)."""
        p, q = self.body_pose(pos, R)
        self.d.qpos[self.q:self.q + 7] = np.r_[p, q]
        self.d.qpos[self.f] = [opening, -opening]
        self.goal(pos, R)
        mujoco.mj_forward(self.m, self.d)

    def goal(self, pos, R):
        self.d.mocap_pos[0], self.d.mocap_quat[0] = self.body_pose(pos, R)


def hits(m, d, tol=0.001):
    """How deep the hand is in the counter, and in the dish (m)."""
    hand = {m.body(n).id for n in ("link_r6", "link_r7r", "link_r7l")}
    dish = m.body("dish").id
    deep = [0.0, 0.0]
    for c in d.contact[: d.ncon]:
        b = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
        if b & hand and not b <= hand:
            k = int(dish in b)
            deep[k] = max(deep[k], -c.dist)
    return deep


def clear(m, d, hand, pos, R, opening) -> bool:
    for back in (0.0, 0.02, 0.04, 0.07, APPROACH):
        hand.put(pos - back * R[:, 2], R, opening)
        c, o = hits(m, d)
        if c > 0.002 or o > 0.002:
            return False
    return True


def between_fingers(points, pos, R, opening) -> int:
    """How many of the seen points (world frame) are where the fingertips will close."""
    q = (points - pos) @ R
    return int(((abs(q[:, 0]) < 0.010) & (abs(q[:, 1]) < opening) & (q[:, 2] > -0.03) & (q[:, 2] < 0.010)).sum())


def fit_grasp(m, d, hand, pos, R, points):
    """Smallest change that makes a proposal clear of the counter and the dish: how wide to
    open first (the model leaves that to us), and backing off by up to 3 cm along the
    approach. Anything lying flat needs the second: the model's grasps put the fingertips
    past the item, into a counter it doesn't know about. Something must still be between
    the fingertips afterwards. Returns (pos, opening) or None."""
    for back in (0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030):
        p = pos - back * R[:, 2]
        if between_fingers(points, p, R, hand.max_open) < 8:
            return None
        for o in (1.0, 0.75, 0.5, 0.33):
            if clear(m, d, hand, p, R, o * hand.max_open):
                return p, o * hand.max_open
    return None


def run(m, d, hand, pos, R, opening, on_step=None) -> dict:
    """Execute one grasp from the settled state in d. Success = still held after the shake."""
    dish = m.body("dish").id
    z0 = d.xpos[dish][2]

    def go(p0, p1, secs, R1=R):
        n = int(secs / m.opt.timestep)
        for k in range(n):
            s = (k + 1) / n
            s = s * s * (3 - 2 * s)
            hand.goal(p0 + s * (p1 - p0), R1)
            mujoco.mj_step(m, d)
            if on_step:
                on_step(m, d)

    pre = pos - APPROACH * R[:, 2]
    hand.put(pre, R, opening)
    d.ctrl[hand.act] = opening
    go(pre, pos, 1.0)
    moved = float(np.linalg.norm(d.xpos[dish][2] - z0))
    d.ctrl[hand.act] = 0.0
    go(pos, pos, 0.8)

    def rel():
        s = m.site("r_tcp").id
        Rt = d.site_xmat[s].reshape(3, 3)
        return Rt.T @ (d.xpos[dish] - d.site_xpos[s]), Rt.T @ d.xmat[dish].reshape(3, 3)

    a = rel()
    up = pos + 0.15 * Z
    go(pos, up, 1.0)
    go(up, up, 0.3)
    lifted = g.holding(m, d, "r", "dish") and d.xpos[dish][2] > z0 + 0.08
    b = rel()
    if lifted:  # shake: 4 cm each way in 0.35 s, about 2.5 m/s^2 peak
        for v in ([0.04, 0, 0], [0, 0.04, 0], [0, 0, 0.04]):
            go(up, up + np.array(v), 0.35)
            go(up + np.array(v), up, 0.35)
        go(up, up, 0.2)
    held = bool(lifted and g.holding(m, d, "r", "dish"))

    def turn(p, q):
        return float(np.degrees(np.arccos(np.clip((np.trace(p[1].T @ q[1]) - 1) / 2, -1, 1))))

    return dict(held=held, lifted=bool(lifted), swing_deg=round(turn(a, b), 1),
                shake_deg=round(turn(b, rel()), 1) if held else None, nudged_mm=round(moved * 1e3, 1))


# ------------------------------------------------------------------------------ grasps
def different(pos, R, chosen, dist=0.02, ang=np.radians(25)):
    for p, Q in chosen:
        flip = Q @ np.diag([-1.0, -1.0, 1.0])  # the two fingers are interchangeable
        a = min(np.arccos(np.clip((np.trace(R.T @ X) - 1) / 2, -1, 1)) for X in (Q, flip))
        if np.linalg.norm(p - pos) < dist and a < ang:
            return False
    return True


def job(args):
    name, staging, gripper, poses, scores, cloud, n_try, max_check = args
    t0 = time.time()
    m, d, t = build(name, staging, gripper)
    hand = Hand(m, d)
    hand.put(np.array([al.STAGE[0], -0.6, TOP + 0.6]), np.eye(3), 0.03)
    for _ in range(500):
        mujoco.mj_step(m, d)
    state = mujoco.MjData(m)
    mujoco.mj_copyData(state, m, d)
    b = m.body("dish").id
    p0, R0 = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    row = dict(dish=name, type=t, staging=staging, gripper=gripper)

    def attempt(pos, R, opening):
        mujoco.mj_copyData(d, m, state)
        return run(m, d, hand, pos, R, opening)

    # the hand-written rule, where it applies (none is written for a plate flat on the counter)
    if staging in ("at_edge", "upright") or t in items.CUTLERY + ("chef_knife",):
        _, (pos, R), opening = al.grasp_poses(m, d, "dish", t)
        row["rule"] = attempt(pos, R, opening)
    elif staging == "upside_down":  # the unloading task's rules: first one that is clear
        for _, pos, R, opening in grasp_choices.grasp_poses(t, p0, R0, max_open=2 * hand.max_open):
            if clear(m, d, hand, pos, R, opening):
                row["rule"] = attempt(pos, R, opening)
                break
        else:
            row["rule"] = dict(held=False, note="every rule grasp hits something")
    if poses is not None:
        chosen, tries, blocked = [], [], 0
        for k in range(min(len(poses), max_check)):
            pos, R = p0 + R0 @ poses[k][:3, 3], R0 @ poses[k][:3, :3].astype(float)
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
            if not different(pos, R, chosen):
                continue
            mujoco.mj_copyData(d, m, state)
            # the model leaves the pre-opening to us: try fully open, then narrower
            fit = fit_grasp(m, d, hand, pos, R, p0 + cloud @ R0.T)
            if fit is None:
                blocked += 1
                continue
            pos, op = fit
            chosen.append((pos, R))
            tries.append(dict(rank=k, score=round(float(scores[k]), 3), pos=pos.round(4).tolist(),
                              R=R.round(4).tolist(), opening=round(float(op), 3)) | attempt(pos, R, op))
            if len(tries) >= n_try:
                break
        row |= dict(tries=tries, blocked=blocked, best=tries[0]["held"] if tries else None)
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grasps", default="outputs/grasps.npz")
    ap.add_argument("--clouds", default="outputs/clouds.npz", help="the points the grasps were made from")
    ap.add_argument("--dishes", nargs="+", default=dishes.ALL)
    ap.add_argument("--gripper", default="stock", choices=("stock", "wide_flat_pads"))
    ap.add_argument("--tries", type=int, default=5, help="how many clearly different proposals to execute")
    ap.add_argument("--check", type=int, default=1500, help="how far down the ranking to look for clear ones")
    ap.add_argument("--out", default="outputs/hand_bench.json")
    ap.add_argument("--jobs", type=int, default=mp.cpu_count())
    args = ap.parse_args()
    G, C = np.load(args.grasps), np.load(args.clouds)
    todo = []
    for n in args.dishes:
        t = dishes.select(n)
        for s in stagings(t):
            key = f"{n}|{args.gripper}|"
            todo.append((n, s, args.gripper, G[key + "poses"], G[key + "scores"], C[n], args.tries, args.check))
    rows = []
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for r in pool.imap_unordered(job, todo, chunksize=1):
            rows.append(r)
            print(f"{r['dish']:24} {r['staging']:12} rule {str(r.get('rule', {}).get('held', '-')):6} "
                  f"model best {str(r['best']):6} {sum(x['held'] for x in r['tries'])}/{len(r['tries'])} "
                  f"(blocked {r['blocked']}, {r['wall_s']} s)", flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    ruled = [r for r in rows if "rule" in r]
    print(f"\nrule: {sum(r['rule']['held'] for r in ruled)} of {len(ruled)} held; model's best on the same "
          f"{sum(bool(r['best']) for r in ruled)} of {len(ruled)}; model's best overall "
          f"{sum(bool(r['best']) for r in rows)} of {len(rows)}; all tries "
          f"{sum(x['held'] for r in rows for x in r['tries'])} of {sum(len(r['tries']) for r in rows)}")


if __name__ == "__main__":
    main()
