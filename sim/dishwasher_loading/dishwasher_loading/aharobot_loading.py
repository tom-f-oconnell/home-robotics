"""AhaRobot loads the dishwasher with its own fingers (real contact, no welds).

One trial = one item staged on the counter left of the dishwasher. The robot plans a
base pose, drives there, grasps the item, lifts it, drives to beside the open door, puts
it at a stable rack pose (the pose the unloading task starts from, spun about the item's
symmetry axis if that makes it reachable), lets go, and the loading task's success
check scores it.

Grasps per kind of item (TCP frame: z = approach, y = finger opening):
  * cutlery and chef knife lying flat: top-down pinch across the handle;
  * plates: staged overhanging the counter's front edge by 8 cm (a person or a "slide to
    edge" push would have to do that first), pinched at the overhang with the fingers
    above and below the plate, approaching toward the wall;
  * mugs and glasses standing: side grasp around the body, away from the handle;
  * bowls: their 15 cm rim is wider than the 12 cm opening, so a top-down pinch of the
    near rim wall (one finger inside the bowl).

Racks: for lower-rack items the lower rack is pulled out; for upper-rack items the
upper rack is out and the lower one pushed in. Moving racks with the robot is not done.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .env import DishLoadingEnv, loading_layout

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "robot" / "aharobot"))
import grasping as g  # noqa: E402
from aharobot_utils import Controller  # noqa: E402

from dish_unloading import scene  # noqa: E402
from dish_unloading.items import CUTLERY, ITEM_TYPES  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])
STAGE = np.array([-0.62, 0.0])  # x, and counter front edge y
START_BASE = (-0.62, -1.0, np.pi / 2)
SIDE = "r"
PLATE_OVERHANG = 0.08  # how far plates are staged over the counter's front edge

# chassis footprint in the base frame (x forward), from aharobot.xml base_chassis
CHASSIS = ((-0.583, 0.069), (-0.276, 0.276))
DOOR = ((scene.DW_X[0] - 0.03, scene.DW_X[1] + 0.03), (-0.64, 0.0))


def chassis_blocked(x, y, yaw) -> bool:
    """True if the chassis footprint overlaps the counter (y > 0) or the open door."""
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for a in np.linspace(*CHASSIS[0], 6):
        for b in np.linspace(*CHASSIS[1], 5):
            pts.append((x + c * a - s * b, y + s * a + c * b))
    pts = np.array(pts)
    if np.any(pts[:, 1] > -0.01):
        return True
    in_door = (pts[:, 0] > DOOR[0][0]) & (pts[:, 0] < DOOR[0][1]) & (pts[:, 1] > DOOR[1][0])
    return bool(np.any(in_door))


@dataclass
class Trial:
    item: str
    type: str
    stage: str = "start"
    grasped: bool = False
    success: bool = False
    notes: list = field(default_factory=list)


def staged_pose(t: str):
    """Counter pose for one item of type t (position of body origin, quaternion)."""
    z0 = scene.COUNTER_Z + 0.001
    spec = ITEM_TYPES[t]
    if spec.kind == "plate":
        r, th = spec.dims
        return [STAGE[0], STAGE[1] + r - PLATE_OVERHANG, z0 + th / 2 + 0.002], [1, 0, 0, 0]
    if spec.kind == "hollow":
        rb, rt, h, w = spec.dims
        quat = scene.quat_from_axes(x=[1, 0, 0], z=[0, 0, 1])  # mug handle toward +x
        return [STAGE[0], 0.20, z0 + 0.001], quat
    return [STAGE[0], 0.12, z0 + 0.008], scene.quat_from_axes(x=[1, 0, 0], z=[0, 0, 1])


def attach_robot(scene_xml: str, wide_wrist: bool = False) -> mujoco.MjModel:
    """Like dish_unloading.robot.scene_with_aharobot, optionally widening the last wrist
    joint (joint_*6) from the upstream +-90 degrees to +-180 degrees."""
    parent = mujoco.MjSpec.from_string(scene_xml)
    child = mujoco.MjSpec.from_file(str(REPO / "robot" / "aharobot" / "aharobot.xml"))
    if wide_wrist:
        for j in ("joint_r6", "joint_l6"):
            child.joint(j).range = [-np.pi, np.pi]
        for a in ("r6", "l6"):
            child.actuator(a).ctrlrange = [-np.pi, np.pi]
    parent.worldbody.add_frame().attach_body(child.body("base_link"), "", "")
    return parent.compile()


def build(seed: int, item_type: str, wide_wrist: bool = False):
    """Scene with one item of `item_type` on the counter and AhaRobot."""
    lay = loading_layout(seed)
    cands = [i for i in lay.items if i.type == item_type]
    if not cands:
        raise ValueError(f"seed {seed} has no {item_type}")
    it = cands[0]
    pos, quat = staged_pose(item_type)
    it.pos, it.quat = np.array(pos, float), np.array(quat, float)
    lay.items = [it]
    lay.rack_targets = {it.name: lay.rack_targets[it.name]}
    m = attach_robot(scene.build_mjcf(lay, gripper=False), wide_wrist)
    d = mujoco.MjData(m)
    upper = lay.rack_targets[it.name].where == "dishwasher_upper"
    d.qpos[m.joint("lower_rack_slide").qposadr[0]] = 0.0 if upper else scene.RACK_OUT_Q
    d.qpos[m.joint("upper_rack_slide").qposadr[0]] = scene.RACK_OUT_Q if upper else 0.0
    mujoco.mj_resetDataKeyframe  # noqa: B018  (keyframes are not merged; set pose by hand)
    home = dict(joint_r1=1.0, joint_r2=0.236, joint_r3=0.863, joint_r4=1.099, joint_r7r=0.03, joint_r7l=-0.03,
                joint_l1=1.0, joint_l2=-0.236, joint_l3=-0.864, joint_l4=2.041, joint_l7r=0.03, joint_l7l=-0.03)
    for j, v in home.items():
        d.qpos[m.joint(j).qposadr[0]] = v
    for j, v in zip(("base_x", "base_y", "base_yaw"), START_BASE):
        d.qpos[m.joint(j).qposadr[0]] = v
    for a in range(m.nu):
        jn = m.joint(m.actuator_trnid[a, 0]).name
        if not jn.startswith("base"):
            d.ctrl[a] = d.qpos[m.joint(jn).qposadr[0]]
    mujoco.mj_forward(m, d)
    env = DishLoadingEnv()
    env.model, env.data, env.layout = m, d, lay
    env.grasped = None
    env._item_names = [it.name]
    env._item_type = {it.name: item_type}
    return env, it


def grasp_poses(m, d, name: str, t: str):
    """(pre-grasp, grasp, opening) TCP poses for the item as it lies now."""
    spec = ITEM_TYPES[t]
    b = m.body(name).id
    p = d.xpos[b].copy()
    R = d.xmat[b].reshape(3, 3)
    if spec.kind == "plate":
        r, th = spec.dims
        approach = np.array([0.0, 1.0, 0.0])
        Rt = g.tcp_frame(approach, Z)
        # pinch as deep as the overhang allows: a longer contact line along the fingers
        # resists the plate's weight torque far better than the fingertips alone
        pos = p + np.array([0, -r + PLATE_OVERHANG - 0.015, 0])
        return (pos - 0.10 * approach, Rt), (pos, Rt), 0.035
    if spec.kind == "hollow":
        rb, rt, h, w = spec.dims
        if t == "bowl":
            Rt = g.tcp_frame(-Z, [0, 1.0, 0])
            pos = p + np.array([0, -rt + 0.006, h - 0.045])
            return (pos + 0.10 * Z, Rt), (pos, Rt), 0.03
        # side grasp, approach perpendicular to the handle (local x), from the front
        a = R[:, 1].copy()
        a[2] = 0
        a /= np.linalg.norm(a)
        if a[1] < 0:
            a = -a
        Rt = g.tcp_frame(a, np.cross(a, Z))  # keeps the TCP x axis pointing up
        # The fingertips touch ~2.5 cm above the TCP, so 0.55 h puts the pinch a little above
        # the centre of mass. Pinching at the CoM height tipped the glass over as the fingers
        # closed (the first finger to touch pushes it below its centre of mass).
        pos = p + Z * (0.55 * h)
        return (pos - 0.12 * a, Rt), (pos, Rt), 0.055
    # cutlery / knives lying flat: pinch across the handle, top-down
    L = spec.dims[0]
    ax = R[:, 0]
    pos = p - ax * (0.30 * L)
    pos[2] = max(pos[2], scene.COUNTER_Z + 0.008)
    Rt = g.tcp_frame(-Z, np.cross(Z, ax))
    return (pos + 0.10 * Z, Rt), (pos, Rt), 0.03


def place_candidates(env, name, t, rel):
    """TCP (pre-place, place) pairs for the item's rack target, spun about symmetry axes."""
    m, d = env.model, env.data
    tgt = env.layout.rack_targets[name]
    rack = "lower_rack" if tgt.where == "dishwasher_lower" else "upper_rack"
    o, Rr = env.frame_pose(rack)
    p_t = o + Rr @ tgt.pos + np.array([0, 0, 0.006])
    R_t = Rr @ g.quat_to_R(tgt.quat)
    spec = ITEM_TYPES[t]
    spins = np.linspace(0, 2 * np.pi, 12, endpoint=False) if spec.kind in ("plate", "hollow") else [0.0]
    out = []
    for s in spins:
        Ri = R_t @ g.rot_about([0, 0, 1], s)
        tp, tR = g.tcp_for_item(rel, p_t, Ri)
        if spec.kind == "hollow":
            # turn the item over by rolling about the approach axis; turning it about the pinch
            # axis lets gravity pivot it between the fingertips (seen in trials with the glass)
            if abs(tR[2, 2]) > 0.3:
                continue
            pref = -abs(tR[2, 2])
        else:
            pref = -tR[2, 2]  # prefer approach pointing down
        out.append(((tp + 0.12 * Z, tR), (tp, tR), pref))
    out.sort(key=lambda c: -c[2])
    return [(a, b) for a, b, _ in out]


def run_trial(seed: int, item_type: str, on_step=None, wide_wrist: bool = False) -> Trial:
    env, it = build(seed, item_type, wide_wrist)
    m, d = env.model, env.data
    ctrl = Controller(m, d, on_step=on_step)
    tr = Trial(it.name, item_type)
    ctrl.run(1.0)  # let the item settle on the counter

    pre, grasp, opening = grasp_poses(m, d, it.name, item_type)
    tr.stage = "plan pick"
    plan = g.plan_base(m, d, SIDE, [pre, grasp], near=grasp[0], ignore=[it.name], keep_out=chassis_blocked)
    if plan is None:
        tr.notes.append("no base pose reaches the grasp")
        return tr
    tr.stage = "drive to pick"
    g.drive_base(ctrl, *plan.base, clear_y=-1.0, keep_out=chassis_blocked)
    # swing the arm round above the item, then lower to the pre-grasp pose: a straight joint
    # move from the carry pose can sweep the fingers through a tall item and tip it over
    if ITEM_TYPES[item_type].kind == "hollow":
        q_hi = np.array(plan.qs[0], float)
        q_hi[0] = min(q_hi[0] + 0.20, 1.15)  # lift joint
        ctrl.move_joints(SIDE, q_hi, 1.5)
        g.set_gripper(ctrl, SIDE, opening)  # open up here, clear of the item
        ctrl.move_joints(SIDE, plan.qs[0], 1.0)
    else:
        g.set_gripper(ctrl, SIDE, opening)
        ctrl.move_joints(SIDE, plan.qs[0], 1.5)
    tr.stage = "grasp"
    g.move_tcp_pose(ctrl, SIDE, *grasp, seconds=1.2)
    g.close_gripper(ctrl, SIDE)
    up = (grasp[0] + 0.15 * Z, grasp[1])
    g.move_tcp_pose(ctrl, SIDE, *up, seconds=1.2)
    ctrl.run(0.3)
    tr.grasped = g.holding(m, d, SIDE, it.name) and d.xpos[m.body(it.name).id][2] > scene.COUNTER_Z + 0.05
    if not tr.grasped:
        tr.notes.append("lost or never held the item when lifting")
        return tr
    rel = g.grasp_transform(m, d, SIDE, it.name)
    tilt = np.degrees(np.arccos(np.clip(abs(rel[1][:, 2] @ g.tcp_pose(m, d, SIDE)[1].T @ Z), 0, 1)))
    tr.notes.append(f"item axis {tilt:.0f} deg from vertical in the hand after lifting")

    tr.stage = "plan place"
    plan2 = None
    stats: dict = {}
    for pre_p, place_p in place_candidates(env, it.name, item_type, rel)[:6]:
        plan2_R.R = place_p[1]
        tgt_xy = place_p[0]
        plan2 = g.plan_base(m, d, SIDE, [pre_p, place_p], near=tgt_xy, ignore=[it.name], keep_out=chassis_blocked,
                            radii=(0.35, 0.45, 0.55), stats=stats)
        if plan2 is not None:
            break
    if plan2 is None:
        tr.notes.append("no base pose reaches the rack target with this grasp")
        tr.notes.append(f"rejections: {stats}")
        return tr
    tr.stage = "carry"
    # Carry in the place orientation (plates then hang on edge below the fingers, which
    # loads the pinch far less than holding them flat by the rim).
    p_now = g.tcp_pose(m, d, SIDE)[0]
    carry = (np.array([p_now[0], p_now[1], max(p_now[2], 1.15)]), plan2_R(plan2, m, d))
    q_carry, err = ctrl.ik_pose(SIDE, *carry)
    if err > 0.02:
        q_carry = ctrl.ik_pose(SIDE, *tcp_carry(m, d))[0]
        tr.notes.append("couldn't reorient before driving")
    ctrl.move_joints(SIDE, q_carry, 2.0)
    if not g.holding(m, d, SIDE, it.name):
        tr.notes.append("dropped while reorienting")
    g.drive_base(ctrl, *plan2.base, clear_y=-1.0, keep_out=chassis_blocked)
    if getattr(ctrl, "path_blocked", False):
        tr.notes.append("no collision-free drive path to the rack base pose")
    if not g.holding(m, d, SIDE, it.name):
        tr.notes.append("dropped while driving")
    tr.stage = "place"
    ctrl.move_joints(SIDE, plan2.qs[0], 2.0)
    ctrl.move_joints(SIDE, plan2.qs[1], 1.5)
    g.set_gripper(ctrl, SIDE, 0.05, seconds=0.8)
    back = g.tcp_pose(m, d, SIDE)
    g.move_tcp_pose(ctrl, SIDE, back[0] - 0.10 * back[1][:, 2] + 0.05 * Z, back[1], seconds=1.0)
    ctrl.run(1.5)
    res = env.evaluate()[0]
    tr.success = res.success
    tr.stage = "done"
    if not res.success:
        tr.notes.append(f"placed but check failed: in_rack={res.correct_zone} settled={res.settled} "
                        f"oriented={res.oriented}")
    return tr


def plan2_R(plan, m, d):
    return plan2_R.R


plan2_R.R = np.eye(3)


def tcp_carry(m, d):
    """Current TCP lifted to 1.15 m: carry height above the counter."""
    p, R = g.tcp_pose(m, d, SIDE)
    p = p.copy()
    p[2] = max(p[2], 1.15)
    return p, R
