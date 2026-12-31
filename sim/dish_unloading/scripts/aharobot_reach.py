"""Which unloading spots can AhaRobot reach, and from where?

For each spot (dishwasher racks, cupboard shelves, organiser slots, knife block) it
searches base positions in front of the counter and both arms, solves IK for the
TCP with robot/aharobot/aharobot_utils.Controller.ik, and checks that nothing on the
robot overlaps a fixture. Kinematics only: no dynamics, no grasping.

    MUJOCO_GL=egl python scripts/aharobot_reach.py
"""

from __future__ import annotations

import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading import scene  # noqa: E402
from dish_unloading.robot import aharobot_controller, robot_variants, scene_with_aharobot  # noqa: E402

ROBOTS = robot_variants().ROBOTS

TOL = 0.02  # m, IK position error counted as reached


def targets(drawer_open=True):
    t = {}
    # dishwasher racks pulled out (rack frame origin + a point 5 cm above mid-depth)
    for rack, z in (("lower", scene.LOWER_RACK_Z), ("upper", scene.UPPER_RACK_Z)):
        o = scene.rack_world_origin(rack, scene.RACK_OUT_Q)
        for name, dx, dy, h in (("back", 0, 0.2, 0.12), ("middle", 0, 0, 0.12), ("front", 0, -0.2, 0.12)):
            t[f"{rack}_rack_{name}"] = o + [dx, dy, h]
    zones = scene.make_zones()
    for zn, z in zones.items():
        if z.group == "shelf":
            c = (z.lo + z.hi) / 2
            t[f"{zn}_front"] = np.array([c[0], z.lo[1] + 0.08, z.lo[2] + 0.06])
            t[f"{zn}_back"] = np.array([c[0], z.hi[1] - 0.08, z.lo[2] + 0.06])
        elif z.group == "organiser" and zn in ("slot_0", "slot_4"):
            c = (z.lo + z.hi) / 2
            t[zn] = scene.drawer_world_pose() + [c[0], 0, 0.05]
        elif zn == "block_1":
            t["knife_block"] = scene.BLOCK_POS + (z.lo + z.hi) / 2 + [0, 0, 0.15]
    return t


IK_SEEDS = {  # by kind of arms; first joints of the right arm (lift, then arm joints 2...); left arm mirrored
    "scara": [  # lift, shoulder yaw, elbow yaw
        (0.3, 0.6, 1.2), (0.8, 0.6, 1.2), (1.15, 0.6, 1.2), (0.8, -0.6, 1.2), (0.8, 0.0, 0.3), (1.15, 1.2, -1.0),
    ],
    "pitch": [  # lift, shoulder yaw, shoulder pitch (+ = down), elbow pitch, wrist pitch
        (1.15, 0.0, -0.3, 0.3, 0.0), (1.15, 0.0, -1.0, 1.6, -0.6), (0.9, 0.0, -0.6, 0.6, 0.0),
        (1.15, 0.0, 0.0, -0.5, 0.5), (0.4, 0.0, -0.6, 1.8, 0.4), (0.8, 0.4, -0.8, 1.4, -0.6),
        (1.15, 0.0, -1.4, 2.4, -1.0),
    ],
}
# stowed pose for joints r1..r7l, l1..l7l, per variant
KEYS = {
    "scara": [0.5, 0.236, 0.863, 1.099, 0, 0, 0.03, -0.03, 0.5, -0.236, -0.864, 2.041, 0, 0, 0.03, -0.03],
    "pitch": [0.5, 0, -1.3, 2.5, 0.4, 0, 0.03, -0.03, 0.5, 0, -1.3, 2.5, 0.4, 0, 0.03, -0.03],
}
ARMS = "scara"
AXES = {"down": np.array([0, 0, -1.0]), "forward": np.array([0, 1.0, 0]), "any": None}


def _ik(ctl, d, side, pos, axis, iters=300):
    """Damped least squares on the TCP position, plus (optionally) pointing the
    gripper's z axis along `axis`. Same method as aharobot_utils.Controller.ik."""
    m = ctl.m
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    site = m.site(f"{side}_tcp").id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    cols = ctl.dadr[side]
    lo = m.jnt_range[ctl.jids[side], 0]
    hi = m.jnt_range[ctl.jids[side], 1]
    for _ in range(iters):
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_comPos(m, d2)
        rows = [np.asarray(pos) - d2.site_xpos[site]]
        mujoco.mj_jacSite(m, d2, jp, jr, site)
        jacs = [jp[:, cols]]
        if axis is not None:
            z = d2.site_xmat[site].reshape(3, 3)[:, 2]
            rows.append(0.3 * np.cross(z, axis))
            jacs.append(0.3 * jr[:, cols])
        e = np.concatenate(rows)
        if np.linalg.norm(e) < 1e-4:
            break
        J = np.vstack(jacs)
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(J.shape[0]), e)
        d2.qpos[ctl.qadr[side]] = np.clip(d2.qpos[ctl.qadr[side]] + np.clip(dq, -0.2, 0.2), lo, hi)
    mujoco.mj_kinematics(m, d2)
    z = d2.site_xmat[site].reshape(3, 3)[:, 2]
    ang_ok = axis is None or z @ axis > np.cos(np.deg2rad(15))
    return d2.qpos[ctl.qadr[side]].copy(), np.linalg.norm(np.asarray(pos) - d2.site_xpos[site]), ang_ok


def solve_ik(ctl, d, side, p, mode):
    """IK from several starting poses; returns (q, pos_err, angle_ok) of the best."""
    best = (None, np.inf, False)
    start = d.qpos.copy()
    sign = 1 if side == "r" else -1
    adr = ctl.qadr[side]
    for seed in IK_SEEDS[ARMS]:
        d.qpos[:] = start
        top = ctl.m.jnt_range[ctl.jids[side][0], 1]
        d.qpos[adr[0]] = seed[0] * top / 1.2
        for k, v in enumerate(seed[1:], start=1):
            # yaw joints mirror between arms; the pitch variant's pitch joints do not
            mirror = sign if (ARMS == "scara" or k == 1) else 1
            d.qpos[adr[k]] = mirror * v
        q, err, ang_ok = _ik(ctl, d, side, p, AXES[mode])
        if (ang_ok, -err) > (best[2], -best[1]):
            best = (q, err, ang_ok)
        if ang_ok and err < 1e-3:
            break
    d.qpos[:] = start
    return best


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--lift-extra", type=float, default=None,
                    help="HYPOTHETICAL: lengthen the lifts by this many metres (default: the robot's own)")
    ap.add_argument("--only", default="", help="comma-separated target name prefixes")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--variant", "--robot", default="stock", choices=tuple(ROBOTS),
                    help="a robot from robot/aharobot/variants.py")
    ap.add_argument("--counter-z", type=float, default=None, help="counter top height (m), default 0.90")
    ap.add_argument("--cab-z0", type=float, default=None,
                    help="bottom shelf floor height (m); default scene.CAB_Z[0]")
    args = ap.parse_args()
    global ARMS
    ARMS = ROBOTS[args.variant].arms
    if args.counter_z is not None:
        scene.set_counter_height(args.counter_z)
    if args.cab_z0 is not None:
        scene.set_cupboard_height(args.cab_z0)
    lay = scene.sample_layout(0)
    xml = scene.build_mjcf(lay)
    if args.lift_extra is None:
        args.lift_extra = ROBOTS[args.variant].lift_extra
    m = scene_with_aharobot(xml, lift_extra=args.lift_extra, variant=args.variant)
    d = mujoco.MjData(m)
    au = aharobot_controller()
    robot_bodies = set()
    root = m.body("base_link").id
    for b in range(m.nbody):
        p = b
        while p != 0 and p != root:
            p = m.body_parentid[p]
        if p == root:
            robot_bodies.add(b)
    item_bodies = {m.body(i.name).id for i in lay.items}
    key = np.array(KEYS[ARMS])

    state = {"open": True}

    def set_q(bx, by):
        d.qpos[:] = m.qpos0
        # dishwasher and drawer open only for their own targets; shut for the
        # cupboard and knife block so the base can get close to the counter
        if state["open"]:
            d.qpos[m.joint("lower_rack_slide").qposadr[0]] = scene.RACK_OUT_Q
            d.qpos[m.joint("drawer_slide").qposadr[0]] = scene.DRAWER_OPEN_Q
        for j, v in (("base_x", bx), ("base_y", by), ("base_yaw", np.pi / 2)):
            d.qpos[m.joint(j).qposadr[0]] = v
        d.qpos[m.joint("joint_r1").qposadr[0]: m.joint("joint_r1").qposadr[0] + 16] = key
        # both lifts up so the arms clear the counter while the base pose is checked
        d.qpos[m.joint("joint_r1").qposadr[0]] = d.qpos[m.joint("joint_l1").qposadr[0]] = 1.05

    def collides():
        mujoco.mj_forward(m, d)
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = b1 in robot_bodies, b2 in robot_bodies
            if r1 != r2 and c.dist < -0.003:
                other = b2 if r1 else b1
                if other not in item_bodies and m.body(other).name != "world" or \
                        (m.body(other).name == "world" and m.geom(c.geom2 if r1 else c.geom1).name != "floor"):
                    return True
        return False

    def search(p, modes=("down", "forward", "any")):
        """First (base, arm) reaching p without hitting a fixture, trying gripper
        orientations in the order given."""
        best = None
        for by in np.arange(-0.08, -0.70, -0.12):
            bxs = list(np.arange(p[0] - 0.7, p[0] + 0.71, 0.1))
            if args.variant == "pitch_noyaw":
                # no shoulder yaw: the arm only moves in its own vertical plane, so the
                # base has to line that plane up with the target
                set_q(p[0], by)
                mujoco.mj_kinematics(m, d)
                bxs = [p[0] - (d.site(f"{s_}_tcp").xpos[0] - p[0]) + dx for s_ in "rl" for dx in (0.0, -0.01, 0.01)]
            for bx in bxs:
                set_q(bx, by)
                if collides():  # base pose itself hits something
                    continue
                ctl = au.Controller(m, d)
                for mode in modes:
                    for side in "rl":
                        save = d.qpos.copy()
                        q, err, ang_ok = solve_ik(ctl, d, side, p, mode)
                        d.qpos[ctl.qadr[side]] = q
                        # keep the idle arm at the same lift height, clear of the counter
                        other = "l" if side == "r" else "r"
                        d.qpos[ctl.qadr[other][0]] = max(q[0], 0.75)
                        ok = err < TOL and ang_ok and not collides()
                        d.qpos[:] = save
                        if ok and (best is None or modes.index(mode) < modes.index(best["gripper"])):
                            best = dict(base=[round(float(bx), 2), round(float(by), 2)], side=side,
                                        gripper=mode, lift=round(float(q[0]), 3), err=round(float(err), 4))
                    if best and best["gripper"] == modes[0]:
                        return best
        return best
        return best

    results = {}
    for name, p in targets().items():
        if args.only and not any(name.startswith(o) for o in args.only.split(",")):
            continue
        state["open"] = not (name.startswith("shelf") or name.startswith("knife"))
        best = search(p)
        results[name] = {"target": np.round(p, 3).tolist(), "reachable": best is not None, **(best or {})}
        print(name, results[name], flush=True)

    # Highest point AhaRobot can reach over a bare stretch of counter (x = -0.7), by
    # depth past the counter front, gripper pointing level into the cupboard (within
    # 15 degrees). A shelf has to sit a few cm below this for a dish to go onto it.
    results["max_height_by_depth"] = {}
    state["open"] = False
    for depth in (() if args.no_sweep else (0.05, 0.15, 0.25, 0.35)):
        top = None
        for z in np.arange(1.10 + args.lift_extra, 2.2, 0.03):
            if search(np.array([-0.7, depth, z]), modes=("forward",)) is None:
                break
            top = round(float(z), 2)
        results["max_height_by_depth"][depth] = top
        print("max height at depth", depth, top, flush=True)
    out = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out, exist_ok=True)
    tag = f"_lift+{args.lift_extra:.2f}" if args.lift_extra else ""
    tag += "" if args.variant == "stock" else f"_{args.variant}"
    tag += "" if args.cab_z0 is None else f"_cab{args.cab_z0:.2f}"
    tag += "" if args.counter_z is None else f"_counter{args.counter_z:.2f}"
    with open(os.path.join(out, f"aharobot_reach{tag}.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
