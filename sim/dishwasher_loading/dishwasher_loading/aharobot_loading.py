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
  * mugs and glasses: pushed over onto their side, re-picked along their axis from the
    base end, then tipped opening-down (see tip_over / regrasp_lying);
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
# AhaRobot's arm controller (hilookas/astra_controller, arm_controller.py JOINT_MIN/MAX)
# lets joint 6 turn +-0.875*pi (+-157.5 deg); the URDF says +-90 deg.
WRIST_CONTROLLER = 0.875 * np.pi
REGRASP_TYPES = ("mug", "glass")  # pushed over onto their side, then re-picked
WIRE_RACK = False  # True: open wire rack bases and bowl tines (scene.WIRE_RACKS)
SINK = False  # True: a sink with a drain left of the counter (scene.SINK)
BOWL_JITTER = 0.0  # >0: move the bowl's start by up to this much in x and y (per-seed)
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
    joint (joint_*6) from the URDF's +-90 degrees: wide_wrist=True gives +-180 degrees, a
    number gives that limit in radians (WRIST_CONTROLLER is what AhaRobot's own arm
    controller allows)."""
    parent = mujoco.MjSpec.from_string(scene_xml)
    child = mujoco.MjSpec.from_file(str(REPO / "robot" / "aharobot" / "aharobot.xml"))
    if wide_wrist:
        lim = np.pi if wide_wrist is True else float(wide_wrist)
        for j in ("joint_r6", "joint_l6"):
            child.joint(j).range = [-lim, lim]
        for a in ("r6", "l6"):
            child.actuator(a).ctrlrange = [-lim, lim]
    parent.worldbody.add_frame().attach_body(child.body("base_link"), "", "")
    return parent.compile()


def build(seed: int, item_type: str, wide_wrist: bool | float = False, start_lying: bool = False):
    """Scene with one item of `item_type` on the counter and AhaRobot. start_lying stages a
    cup or glass on its side (opening toward -x), to test re-picking on its own."""
    lay = loading_layout(seed)
    cands = [i for i in lay.items if i.type == item_type]
    if not cands:
        raise ValueError(f"seed {seed} has no {item_type}")
    it = cands[0]
    pos, quat = staged_pose(item_type)
    if start_lying:
        rb, rt, h, w = ITEM_TYPES[item_type].dims
        pos = [STAGE[0] + h / 2, 0.20, scene.COUNTER_Z + max(rb, rt) + 0.003]
        quat = scene.quat_from_axes(x=[0, 0, 1], z=[-1, 0, 0])
    it.pos, it.quat = np.array(pos, float), np.array(quat, float)
    lay.items = [it]
    lay.rack_targets = {it.name: lay.rack_targets[it.name]}
    scene.WIRE_RACKS = WIRE_RACK
    scene.SINK = SINK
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


def place_candidates(env, name, t, rel, regrasped: bool = False):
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
        if spec.kind == "hollow" and not regrasped:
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


def run_trial(seed: int, item_type: str, on_step=None, wide_wrist: bool | float = False,
              regrasp: bool | None = None, start_lying: bool = False) -> Trial:
    env, it = build(seed, item_type, wide_wrist, start_lying)
    m, d = env.model, env.data
    ctrl = Controller(m, d, on_step=on_step)
    tr = Trial(it.name, item_type)
    if item_type == "bowl" and BOWL_JITTER > 0:
        j = m.body(it.name).jntadr[0]
        a = m.jnt_qposadr[j]
        rng = np.random.default_rng(1000 + seed)
        d.qpos[a] += rng.uniform(-BOWL_JITTER, BOWL_JITTER)
        d.qpos[a + 1] = np.clip(d.qpos[a + 1] + rng.uniform(-BOWL_JITTER, BOWL_JITTER), 0.12, 0.45)
        mujoco.mj_forward(m, d)
        tr.notes.append(f"bowl starts at x {d.qpos[a]:.2f}, y {d.qpos[a + 1]:.2f}")
    ctrl.run(1.0)  # let the item settle on the counter
    # bowls: regrasp=True turns it over in the air (flop_bowl, the bowl stays hooked on the
    # inner finger); regrasp="edge" turns it over at the counter edge (flop_bowl_edge)
    flop = item_type == "bowl" and regrasp in (True, "edge", "rack_edge", "wire", "under_rim", "two_hands")
    edge = regrasp == "edge"
    rack_edge = regrasp == "rack_edge"
    wire = regrasp == "wire"
    under_rim = regrasp == "under_rim"
    two_hands = regrasp == "two_hands"
    if item_type == "bowl" and regrasp == "sink":
        # upside-down bowl in the sink beside the drain: slide it until its rim hangs over
        # the drain opening, then pick it with the lower finger in the drain under the rim
        rb, rt, h, w = ITEM_TYPES["bowl"].dims
        dc = scene.DRAIN_C
        target = np.array([dc[0], dc[1] + scene.DRAIN_HALF + rt - SINK_OVERHANG, dc[2]])
        turn_upside_down_in_place(env, it.name, at=target + SINK_START,
                                  surface_z=dc[2])
        ctrl.run(1.0)
        gap = ("sink drain", target)
        if not slide_to_gap(ctrl, env, it.name, tr, gaps=[gap], surface_z=dc[2]):
            return tr
        tr.grasped = regrasp_under_rim_drain(ctrl, env, it.name, tr)
        tr.success = tr.grasped
        tr.stage = "done"
        return tr
    if item_type == "bowl" and regrasp in ("slide", "slide_two_hands"):
        # start from an upside-down bowl lying flat on the counter, slide it to a gap
        # under its rim (the counter's front edge), and pick it there under the rim
        turn_upside_down_in_place(env, it.name)
        ctrl.run(1.0)
        if not slide_to_gap(ctrl, env, it.name, tr):
            return tr
        if regrasp == "slide_two_hands":
            return bowl_two_hands(ctrl, env, it, tr)
        tr.grasped = regrasp_under_rim(ctrl, env, it.name, tr)
        tr.stage = "done"
        return tr
    if regrasp is None:
        regrasp = item_type in REGRASP_TYPES
    if flop:
        regrasp = False  # bowls are turned over in the hand (flop_bowl), not pushed over
    if regrasp and not start_lying and not tip_over(ctrl, env, it.name, item_type, tr):
        return tr
    if regrasp or start_lying:
        tr.grasped = regrasp_lying(ctrl, env, it.name, item_type, tr)
        if not tr.grasped:
            return tr
        return place_held(ctrl, env, it, item_type, tr, g.grasp_transform(m, d, SIDE, it.name), True)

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
    if flop:
        if rack_edge:
            return bowl_into_rack_at_edge(ctrl, env, it, rel, tr)
        if wire:
            return bowl_into_wire_rack(ctrl, env, it, rel, tr)
        if two_hands:
            if not flop_bowl_edge(ctrl, env, it.name, rel, tr):
                return tr
            return bowl_two_hands(ctrl, env, it, tr)
        if under_rim:
            # turn it over at the counter edge, re-pick it under the overhanging rim, and
            # put it in the wire rack tilted, front rim up
            if not flop_bowl_edge(ctrl, env, it.name, rel, tr) or not regrasp_under_rim(ctrl, env, it.name, tr):
                return tr
            return place_bowl_tilted(ctrl, env, it, tr, g.grasp_transform(m, d, SIDE, it.name))
        turn = flop_bowl_edge if edge else flop_bowl
        if not turn(ctrl, env, it.name, rel, tr) or not regrasp_foot(ctrl, env, it.name, tr):
            return tr
        return place_held(ctrl, env, it, item_type, tr, g.grasp_transform(m, d, SIDE, it.name), True)
    return place_held(ctrl, env, it, item_type, tr, rel, False)


def place_held(ctrl, env, it, item_type, tr, rel, regrasped) -> Trial:
    """Carry the held item to its rack pose, let go and score it."""
    m, d = env.model, env.data
    tr.stage = "plan place"
    plan2 = None
    stats: dict = {}
    for pre_p, place_p in place_candidates(env, it.name, item_type, rel, regrasped=regrasped)[:6]:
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


def _ik_here(ctrl, env, poses, item):
    """Joint targets for the TCP poses from where the base is now, or None if IK misses or
    the arm would hit something (itself included)."""
    m, d = env.model, env.data
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    qs = []
    for pos, R in poses:
        q, err = ctrl.ik_pose(SIDE, pos, R)
        d2.qpos[ctrl.qadr[SIDE]] = q
        mujoco.mj_forward(m, d2)
        if err > 0.006 or g.robot_collisions(m, d2, [item], self_collide=True):
            return None
        qs.append(q)
    return qs


def _reach_any(ctrl, env, cands, item, tr, what, n_plan=4):
    """First candidate pose list reachable from here; else re-plan the base for the first
    few candidates and drive there. Returns (index, joint targets) or None."""
    m, d = env.model, env.data
    for i, poses in enumerate(cands):
        qs = _ik_here(ctrl, env, poses, item)
        if qs is not None:
            return i, qs
    st: dict = {}
    for i, poses in enumerate(cands[:n_plan]):
        plan = g.plan_base(m, d, SIDE, poses, near=poses[-1][0], ignore=[item], keep_out=chassis_blocked,
                           self_collide=True, stats=st)
        if plan is not None:
            g.drive_base(ctrl, *plan.base, clear_y=-1.0, keep_out=chassis_blocked)
            return i, plan.qs
    hits = sorted(st.get("hits", {}).items(), key=lambda kv: -kv[1])[:4]
    tr.notes.append(f"no base pose reaches the {what} (most common clashes: {hits})")
    return None


def tip_over(ctrl, env, item, t, tr) -> bool:
    """Push a standing cup over onto its side with the closed hand (a vertical paddle,
    approach pointing down), toward -x: away from a mug's handle, so the handle ends up on
    top. Turning it over in the hand instead needs a 180 deg wrist roll, and laying it on
    its side with a 90 deg roll fails: the rolled wrist housing hits the counter unless the
    cup is let go from 8 cm, and from there a glass lands on its heavy base."""
    m, d = env.model, env.data
    tr.stage = "tip over"
    b = m.body(item).id
    rb, rt, h, w = ITEM_TYPES[t].dims
    p = d.xpos[b].copy()
    v = np.array([-1.0, 0.0, 0.0])
    R = g.tcp_frame(-Z, v)  # fingers close along the push direction: a narrow paddle
    # Come down outside a mug's handle. Push well below the rim: pushing at the rim's top
    # edge presses the mug down as well and it slides along instead of tipping.
    handle = 0.045 if ITEM_TYPES[t].handle else 0.0
    z = p[2] + PUSH_HEIGHT * h
    start = p - (rt + 0.03 + handle) * v + np.array([0, 0, z - p[2]])
    end = start + (2 * rt + 0.08 + handle) * v
    got = _reach_any(ctrl, env, [[(start + 0.10 * Z, R), (start, R), (end, R)]], item, tr, "push")
    if got is None:
        return False
    qs = got[1]
    g.close_gripper(ctrl, SIDE, seconds=0.4)
    ctrl.move_joints(SIDE, qs[0], 2.0)
    ctrl.move_joints(SIDE, qs[1], 1.0)
    ctrl.move_joints(SIDE, qs[2], 1.5)
    ctrl.move_joints(SIDE, qs[0], 1.0)
    ctrl.run(1.5)
    axis = d.xmat[b].reshape(3, 3)[:, 2]
    if abs(axis[2]) > 0.3:
        tr.notes.append(f"didn't fall onto its side when pushed (axis z {axis[2]:.2f})")
        return False
    return True


def flop_bowl(ctrl, env, item, rel, tr) -> bool:
    """Turn a rim-pinched bowl over by tilting it past vertical, opening down, a little
    above the counter, and letting go: it lands upside down. The tilt is a wrist pitch, so
    the stock +-90 deg roll limit doesn't come into it."""
    m, d = env.model, env.data
    tr.stage = "flop"
    b = m.body(item).id
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    R_now = d.xmat[b].reshape(3, 3).copy()
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rim = np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)]
    foot = np.c_[rb * np.cos(ang), rb * np.sin(ang), np.zeros_like(ang)]
    pts = np.r_[rim, foot]
    up_R = g.rot_about(np.cross(R_now[:, 2], Z), np.arccos(np.clip(R_now[2, 2], -1, 1))) @ R_now  # level
    cands = []
    for th in np.radians([115, 125, 135]):
        for phi in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            k = np.array([np.cos(phi), np.sin(phi), 0.0])
            Rn = g.rot_about(k, th) @ up_R
            low = (pts @ Rn.T)[:, 2].min()
            pos = np.array([STAGE[0], 0.25, scene.COUNTER_Z + 0.004 - low])
            tp, tR = g.tcp_for_item(rel, pos, Rn)
            cands.append([(tp + 0.10 * Z, tR), (tp, tR)])
    got = _reach_any(ctrl, env, cands, item, tr, "tilted bowl pose")
    if got is None:
        return False
    qs = got[1]
    ctrl.move_joints(SIDE, qs[0], 2.0)
    ctrl.move_joints(SIDE, qs[1], 1.0)
    g.set_gripper(ctrl, SIDE, GRIPPER_OPEN_MAX, seconds=0.5)
    # one finger is inside the bowl: slide it out past the rim, the way the opening faces,
    # before lifting, or the bowl stays hooked on it
    Rb = d.xmat[b].reshape(3, 3).copy()
    out = Rb[:, 2]  # opening direction
    back = g.tcp_pose(m, d, SIDE)
    # first move off the wall toward the bowl's axis (opening direction of the fingers),
    # so the outer finger doesn't drag the wall along, then out through the opening
    centre = d.xpos[b] + Rb[:, 2] * h * 0.6
    y = back[1][:, 1]
    side = np.sign((centre - back[0]) @ y) or 1.0
    p1 = back[0] + 0.025 * side * y
    g.move_tcp_pose(ctrl, SIDE, p1, back[1], seconds=0.6)
    p2 = p1 + 0.12 * out
    p2[2] = max(p2[2], scene.COUNTER_Z + 0.03)
    g.move_tcp_pose(ctrl, SIDE, p2, back[1], seconds=1.0)
    g.move_tcp_pose(ctrl, SIDE, p2 + 0.12 * Z, back[1], seconds=1.0)
    ctrl.run(1.5)
    if d.xmat[b][8] > -0.8:
        tr.notes.append(f"bowl didn't land upside down (axis z {d.xmat[b][8]:.2f})")
        return False
    return True


RELEASE_PULL = 0.07
TWO_HAND_ACCEL = 0.2  # m/s^2 while both hands carry the bowl (default drive: 0.5)
FOOT_GRIP_DEPTH = 0.03  # left hand, below the foot top; 1.2 cm slipped off during the drive
UNDER_RIM_DEPTH = 0.035  # how far the fingers reach in under the rim
BOWL_TILTS = (25, 15, 30)  # degrees off upside down, front rim up
RELEASE_MODE = "down"
OVERHANG = 0.04  # TCP this far past the edge; the bowl centre stays ~2 cm in from it


def flop_bowl_edge(ctrl, env, item, rel, tr, overhang=OVERHANG, x=None, edge_y=0.0, top_z=None,
                   what="counter") -> bool:
    """Turn a rim-pinched bowl upside down at the counter's front edge.

    Set it down opening-down with the pinched part of the rim hanging past the edge, so
    the finger inside the bowl can drop straight down past the counter and out, instead of
    having to lift the bowl off it (what hooks it in flop_bowl). The bowl's centre of mass
    stays well on the counter. Turning the bowl over is a wrist pitch, so the stock +-90 deg
    roll limit doesn't come into it."""
    m, d = env.model, env.data
    tr.stage = f"flop at {what} edge"
    b = m.body(item).id
    x = STAGE[0] if x is None else x
    top_z = scene.COUNTER_Z if top_z is None else top_z
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    R_now = d.xmat[b].reshape(3, 3).copy()
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rim = np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)]
    up_R = g.rot_about(np.cross(R_now[:, 2], Z), np.arccos(np.clip(R_now[2, 2], -1, 1))) @ R_now  # level
    cands = []
    for th in np.radians([180, 165, 150, 140, 130, 120]):
        for k in ([0, 1.0, 0], [0, -1.0, 0]):  # about y: the robot-side pinch stays on the robot side
            Rn = g.rot_about(k, th) @ up_R
            low = (rim @ Rn.T)[:, 2].min()
            tp0, tR = g.tcp_for_item(rel, np.zeros(3), Rn)
            # bowl centre so the TCP (on the rim) is `overhang` past the counter's edge
            pos = np.array([x, edge_y - overhang - tp0[1], top_z + 0.006 - low])
            if pos[1] < edge_y + 0.01:  # the pinch must be on the robot's side of the bowl
                continue
            tp, tR = g.tcp_for_item(rel, pos, Rn)
            cands.append([(tp + 0.10 * Z - 0.06 * np.array([0, 1.0, 0]), tR), (tp + 0.03 * Z, tR), (tp, tR)])
    if not cands:
        tr.notes.append("the pinch isn't on the robot's side of the bowl for any flip")
        return False
    got = _reach_any(ctrl, env, cands, item, tr, f"upside-down bowl at the {what} edge")
    if got is None:
        return False
    qs = got[1]
    ctrl.move_joints(SIDE, qs[0], 2.0)
    ctrl.move_joints(SIDE, qs[1], 1.0)
    ctrl.move_joints(SIDE, qs[2], 1.0)
    g.set_gripper(ctrl, SIDE, 0.035, seconds=0.5)
    # pull the fingers back out along their length, the way they went in: the inside
    # finger leaves past the rim, below the counter top beyond its edge. (Moving straight
    # down instead pulled the bowl off the counter with the inside finger.)
    back = g.tcp_pose(m, d, SIDE)
    a = back[1][:, 2]
    if RELEASE_MODE == "down":
        p1 = back[0] - 0.06 * Z
    else:
        p1 = back[0] - RELEASE_PULL * a
    g.move_tcp_pose(ctrl, SIDE, p1, back[1], seconds=1.0)
    g.move_tcp_pose(ctrl, SIDE, p1 - 0.08 * np.array([0, 1.0, 0]), back[1], seconds=1.0)
    ctrl.run(1.5)
    axis_z = d.xmat[b][8]
    tr.notes.append(f"after the flip at the {what} edge: axis z {axis_z:.2f}, centre y {d.xpos[b][1]:.3f}")
    return axis_z < -0.8 and d.xpos[b][1] > edge_y


def bowl_into_rack_at_edge(ctrl, env, it, rel, tr) -> Trial:
    """Turn a rim-pinched bowl over straight into the upper rack, at the rack's front edge:
    the same move as flop_bowl_edge, with the pinched rim over the front of the pulled-out
    rack so the inside finger can drop out past it. Real racks are wire, with gaps a
    finger could also go through; this sim's rack base is solid."""
    m, d = env.model, env.data
    o, Rr = env.frame_pose("upper_rack")
    h = scene.RACK_HALF
    ok = False
    for lx in (0.18, -0.18):  # beside the front handle
        ok = flop_bowl_edge(ctrl, env, it.name, rel, tr, x=float(o[0] + lx), edge_y=float(o[1] - h),
                            top_z=float(o[2] + 0.04), what="rack")
        if ok or tr.notes[-1].startswith("after the flip"):
            break
    res = env.evaluate()[0]
    tr.success = res.success
    tr.stage = "done"
    if not res.success:
        tr.notes.append(f"check failed: in_rack={res.correct_zone} settled={res.settled} oriented={res.oriented}")
    return tr


def bowl_into_wire_rack(ctrl, env, it, rel, tr) -> Trial:
    """Turn a rim-pinched bowl over straight onto its spot in an open wire upper rack
    (WIRE_RACK), then move the hand straight down: the inside finger leaves between the
    wires, as it does past the counter edge in flop_bowl_edge. The pinch is lined up with
    a gap between the front-to-back wires."""
    m, d = env.model, env.data
    o, Rr = env.frame_pose("upper_rack")
    tgt = env.layout.rack_targets[it.name]
    h = scene.RACK_HALF
    n = int(2 * h / scene.WIRE_PITCH)
    pitch = 2 * h / n
    lx = -h + (np.floor((tgt.pos[0] + h) / pitch) + 0.5) * pitch  # nearest gap centre
    cy = o[1] + tgt.pos[1]
    ok = flop_bowl_edge(ctrl, env, it.name, rel, tr, overhang=0.0, x=float(o[0] + lx),
                        edge_y=float(cy - 0.068), top_z=float(o[2] + scene.WIRE_R), what="wire rack")
    res = env.evaluate()[0]
    tr.success = res.success
    tr.stage = "done"
    if not res.success:
        tr.notes.append(f"check failed: in_rack={res.correct_zone} settled={res.settled} oriented={res.oriented}")
    return tr


# Places where an upside-down bowl's rim can hang over a gap, so a finger fits under it.
# Each is (name, edge point, direction out over the gap) for a straight edge, such as the
# counter's front edge (nan = any x), or (name, target bowl-centre point) for a small
# opening such as a sink drain. slide_to_gap picks the one needing the shortest slide.
GAPS = [("counter edge", np.array([np.nan, 0.0, scene.COUNTER_Z]), np.array([0, -1.0, 0]))]
SLIDE_OVERHANG = 0.055  # rim past the counter edge after sliding (the edge flip leaves 5.9 cm)
SINK_OVERHANG = 0.035  # rim into the 8.4 cm drain opening, leaving ~5 cm open for the finger
# Test start: the bowl covering the drain, 8 cm in front of where it needs to be. Starting
# it beside the drain put the hand within 7 cm of a sink wall, where the 12 cm wide wrist
# housing hits the wall at basin-floor height.
SINK_START = np.array([0.0, -0.08, 0.0])
SLIDE_STEP = 0.03


def turn_upside_down_in_place(env, item, at=None, surface_z=None):
    """Test setup: put the bowl upside down, flat, where it lies (or at `at`)."""
    m, d = env.model, env.data
    j = m.body(item).jntadr[0]
    a, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    if at is not None:
        d.qpos[a:a + 2] = at[:2]
    d.qpos[a + 2] = (scene.COUNTER_Z if surface_z is None else surface_z) + h + 0.003
    d.qpos[a + 3:a + 7] = [0, 1.0, 0, 0]  # 180 deg about x
    d.qvel[va:va + 6] = 0
    mujoco.mj_forward(m, d)


def _gap_target(c, gap, rt, overhang):
    """Bowl-centre position that puts the rim `overhang` over this gap."""
    if len(gap) == 2:
        return gap[1].copy()
    name, edge, out = gap
    e = edge.copy()
    e[np.isnan(e)] = c[np.isnan(e)]
    t = c + (float((e - c) @ out) - (rt - overhang)) * out
    t[2] = c[2]
    return t


def slide_to_gap(ctrl, env, item, tr, gaps=GAPS, overhang=SLIDE_OVERHANG, tries=3,
                 surface_z=None) -> bool:
    """Slide an upside-down bowl along its surface to the nearest gap, until its rim hangs
    over the gap. The closed hand, fingers down, presses on the far side of the bowl just
    above the rim and pulls it along in short straight steps; the bowl lags the hand a few
    cm, so it measures and pushes again."""
    m, d = env.model, env.data
    tr.stage = "slide to gap"
    b = m.body(item).id
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    sz = scene.COUNTER_Z if surface_z is None else surface_z
    c0 = d.xpos[b].copy()
    gap = min(gaps, key=lambda gp: np.linalg.norm((_gap_target(c0, gp, rt, overhang) - c0)[:2]))
    name = gap[0]
    g.close_gripper(ctrl, SIDE)
    for k in range(tries):
        c = d.xpos[b].copy()
        tgt = _gap_target(c, gap, rt, overhang)
        mv = (tgt - c) * np.array([1.0, 1.0, 0])
        need = float(np.linalg.norm(mv))
        if need <= 0.008:
            break
        u = mv / need
        R = g.tcp_frame(-Z, np.cross(Z, u))  # fingers down, closed, side by side across the push
        start = c - (rt + 0.02) * u
        start[2] = sz + 0.03
        n = int(np.ceil(need / SLIDE_STEP))
        poses = [(start + 0.10 * Z, R), (start, R)] + [(start + need * (i + 1) / n * u, R) for i in range(n)]
        got = _reach_any(ctrl, env, [poses], item, tr, f"far side of the bowl to slide it to the {name}")
        if got is None:
            return False
        qs = got[1]
        ctrl.move_joints(SIDE, qs[0], 2.0)
        ctrl.move_joints(SIDE, qs[1], 1.0)
        for q in qs[2:]:
            ctrl.move_joints(SIDE, q, 0.8)
        p, Rn = g.tcp_pose(m, d, SIDE)
        g.move_tcp_pose(ctrl, SIDE, p + 0.10 * Z, Rn, seconds=1.0)
        ctrl.run(1.0)
    c2 = d.xpos[b].copy()
    off = float(np.linalg.norm((_gap_target(c2, gap, rt, overhang) - c2)[:2]))
    tr.notes.append(f"slid {np.linalg.norm((c2 - c0)[:2]) * 100:.1f} cm to the {name} in {k + 1} pushes; "
                    f"{off * 100:.1f} cm short of the target; axis z {d.xmat[b][8]:.2f}")
    return d.xmat[b][8] < -0.8 and off < 0.02 and c2[2] > sz


def regrasp_under_rim_drain(ctrl, env, item, tr) -> bool:
    """Pick an upside-down bowl whose rim hangs over the sink drain: the hand comes from
    the robot's side, tilted down, opening up and down, so the lower finger dips into the
    open part of the drain and slides in under the rim."""
    m, d = env.model, env.data
    tr.stage = "regrasp under rim at drain"
    b = m.body(item).id
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    c = d.xpos[b].copy()
    rim_front_y = c[1] - rt
    fz = scene.SINK_FLOOR_Z
    cands = []
    tilts = [60, 70, 45, 50, 30]  # steep first: flatter ones put the arm into the counter top
    for tilt in np.radians(tilts):
        a = np.array([0, np.cos(tilt), -np.sin(tilt)])  # approach
        o = np.array([0, np.sin(tilt), np.cos(tilt)])  # opening (lower finger at -o)
        R = g.tcp_frame(a, o)
        for depth, dz in ((0.03, 0.015), (0.02, 0.01), (0.03, 0.005)):
            pos = np.array([c[0], rim_front_y + depth, fz + dz])
            cands.append([(pos - 0.06 * a + 0.04 * Z, R), (pos - 0.06 * a, R), (pos, R)])
    g.set_gripper(ctrl, SIDE, 0.025)
    got = _reach_any(ctrl, env, cands, item, tr, "rim over the drain", n_plan=len(cands))
    if got is None:
        return False
    i, qs = got
    tr.notes.append(f"drain grasp candidate {i} (tilt {tilts[i // 3]} deg)")
    for q, sec in zip(qs, (2.0, 1.0, 1.2)):
        ctrl.move_joints(SIDE, q, sec)
    g.close_gripper(ctrl, SIDE)
    p, R = g.tcp_pose(m, d, SIDE)
    g.move_tcp_pose(ctrl, SIDE, p + 0.12 * Z - 0.04 * np.array([0, 1.0, 0]), R, seconds=1.2)
    ctrl.run(0.5)
    ok = g.holding(m, d, SIDE, item) and d.xpos[b][2] > fz + h + 0.06
    tr.notes.append(("held under the rim at the drain" if ok else "lost or never held the bowl at the drain")
                    + f"; bowl axis z {d.xmat[b][8]:.2f}")
    return ok


def regrasp_under_rim(ctrl, env, item, tr) -> bool:
    """Pick an upside-down bowl that overhangs the counter's front edge (as flop_bowl_edge
    leaves it) by its overhanging rim, from the side: the hand comes in level, fingers
    opening up and down, the lower finger under the rim inside the bowl and the upper one
    on the outside of the wall. This is the "finger under the rim" grasp; past the edge
    there is room for the lower finger below the rim."""
    m, d = env.model, env.data
    tr.stage = "regrasp under rim"
    b = m.body(item).id
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    c = d.xpos[b].copy()  # foot centre, on top
    rim_front_y = c[1] - rt
    if rim_front_y > -0.02:
        tr.notes.append(f"the rim only overhangs the edge by {-rim_front_y * 100:.1f} cm")
        return False
    R = g.tcp_frame([0, 1.0, 0], Z)
    pos = np.array([c[0], rim_front_y + UNDER_RIM_DEPTH, scene.COUNTER_Z + 0.02])
    pos[1] = min(pos[1], -0.012)  # the lower finger must stay past the counter edge
    got = _reach_any(ctrl, env, [[(pos - 0.10 * np.array([0, 1.0, 0]), R), (pos, R)]], item, tr,
                     "rim of the upside-down bowl from the side")
    if got is None:
        return False
    qs = got[1]
    g.set_gripper(ctrl, SIDE, 0.025)
    ctrl.move_joints(SIDE, qs[0], 2.0)
    ctrl.move_joints(SIDE, qs[1], 1.2)
    g.close_gripper(ctrl, SIDE)
    g.move_tcp_pose(ctrl, SIDE, pos + 0.10 * Z - 0.05 * np.array([0, 1.0, 0]), R, seconds=1.2)
    ctrl.run(0.5)
    if not (g.holding(m, d, SIDE, item) and d.xpos[b][2] > scene.COUNTER_Z + 0.08):
        tr.notes.append("lost or never held the bowl when picking it under the rim")
        return False
    tr.notes.append(f"held under the rim; bowl axis z {d.xmat[b][8]:.2f}")
    return True


def place_bowl_tilted(ctrl, env, it, tr, rel) -> Trial:
    """Put an upside-down bowl held by its front rim into the wire rack tilted, front
    rim up (opening facing down and toward the front), so the lower finger is free below
    the raised rim and can slide straight out backwards before anything rests on it."""
    m, d = env.model, env.data
    tr.stage = "plan place"
    tgt = env.layout.rack_targets[it.name]
    o, Rr = env.frame_pose("upper_rack")
    p_t = o + Rr @ tgt.pos
    R_inv = Rr @ g.quat_to_R(tgt.quat)
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rim = np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)]
    cands = []
    for tilt in np.radians(BOWL_TILTS):
        for spin in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            Ri = g.rot_about([1.0, 0, 0], -tilt) @ R_inv @ g.rot_about([0, 0, 1], spin)
            low = (rim @ Ri.T)[:, 2].min()
            pos = p_t.copy()
            pos[2] = o[2] + scene.WIRE_R + 0.01 - low
            tp, tR = g.tcp_for_item(rel, pos, Ri)
            if tR[1, 2] < 0.5:  # approach has to point into the rack (+y), roughly level
                continue
            cands.append(((tp - 0.12 * np.array([0, 1.0, 0]) + 0.05 * Z, tR), (tp, tR), tR[1, 2]))
    cands.sort(key=lambda c: -c[2])
    plan2 = None
    for pre_p, place_p, _ in cands[:8]:
        plan2 = g.plan_base(m, d, SIDE, [pre_p, place_p], near=place_p[0], ignore=[it.name],
                            keep_out=chassis_blocked, radii=(0.35, 0.45, 0.55))
        if plan2 is not None:
            break
    if plan2 is None:
        tr.notes.append(f"no base pose reaches a tilted rack pose ({len(cands)} candidates)")
        return tr
    tr.stage = "carry"
    p_now, R_now = g.tcp_pose(m, d, SIDE)
    q_carry, err = ctrl.ik_pose(SIDE, np.array([p_now[0], p_now[1], max(p_now[2], 1.1)]), R_now)
    ctrl.move_joints(SIDE, q_carry, 1.5)
    g.drive_base(ctrl, *plan2.base, clear_y=-1.0, keep_out=chassis_blocked)
    if not g.holding(m, d, SIDE, it.name):
        tr.notes.append("dropped while driving")
    tr.stage = "place"
    ctrl.move_joints(SIDE, plan2.qs[0], 2.0)
    ctrl.move_joints(SIDE, plan2.qs[1], 1.5)
    g.set_gripper(ctrl, SIDE, 0.02, seconds=0.6)
    back = g.tcp_pose(m, d, SIDE)
    # straight back out along the approach, under the raised rim, then up
    g.move_tcp_pose(ctrl, SIDE, back[0] - 0.10 * back[1][:, 2], back[1], seconds=1.2)
    g.move_tcp_pose(ctrl, SIDE, back[0] - 0.10 * back[1][:, 2] + 0.08 * Z, back[1], seconds=1.0)
    ctrl.run(1.5)
    res = env.evaluate()[0]
    tr.success = res.success
    tr.stage = "done"
    b = m.body(it.name).id
    tr.notes.append(f"in the rack: axis z {d.xmat[b][8]:.2f}")
    if not res.success:
        tr.notes.append(f"check failed: in_rack={res.correct_zone} settled={res.settled} oriented={res.oriented}")
    return tr


def plan_both(m, d, poses: dict, near, ignore, radii=(0.30, 0.38, 0.46, 0.54, 0.62),
              yaw_offsets=(0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4), tol=0.006):
    """Base pose from which both arms reach their TCP pose lists {side: [(pos, R), ...]}
    without hitting anything or each other. Returns (base, {side: [q, ...]}) or None."""
    d2 = mujoco.MjData(m)
    c = Controller(m, d2)
    best = None
    near = np.asarray(near, float)[:2]
    touch = g.FINGERS["r"] + g.FINGERS["l"]
    for r in radii:
        for k in range(24):
            a = 2 * np.pi * k / 24
            bx, by = near + r * np.array([np.cos(a), np.sin(a)])
            facing = np.arctan2(near[1] - by, near[0] - bx)
            for off in yaw_offsets:
                yaw = facing + off
                if chassis_blocked(bx, by, yaw):
                    continue
                d2.qpos[:] = d.qpos
                g._set_base(m, d2, bx, by, yaw)
                d2.qpos[c.qadr["r"][0]] = d2.qpos[c.qadr["l"][0]] = 1.0
                mujoco.mj_forward(m, d2)
                if g.robot_collisions(m, d2, ignore):
                    continue
                qs, tot, ok = {s_: [] for s_ in poses}, 0.0, True
                n = max(len(v) for v in poses.values())
                for i in range(n):
                    for side, lst in poses.items():
                        pos, R = lst[min(i, len(lst) - 1)]
                        q, err = c.ik_pose(side, pos, R, iters=150)
                        if err > tol:
                            ok = False
                            break
                        d2.qpos[c.qadr[side]] = q
                        qs[side].append(q)
                        tot += err
                    if not ok:
                        break
                    mujoco.mj_forward(m, d2)
                    if g.robot_collisions(m, d2, ignore, touch_ok=touch if i == n - 1 else (), self_collide=True):
                        ok = False
                        break
                if ok and (best is None or tot < best[0]):
                    best = (tot, (bx, by, yaw), qs)
            if best is not None and best[0] < 2 * tol * len(poses):
                return best[1], best[2]
        if best is not None:
            return best[1], best[2]
    return None


def move_both(ctrl, targets: dict, seconds: float):
    """Move both arms' joints to {side: q} together (Controller.move_joints moves one)."""
    m, d = ctrl.m, ctrl.d
    q0 = {s_: np.array([d.ctrl[a] for a in ctrl.aids[s_]]) for s_ in targets}
    n = max(1, int(seconds / m.opt.timestep))
    for i in range(n):
        a = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)
        for s_, q in targets.items():
            for aid, v in zip(ctrl.aids[s_], q0[s_] + a * (np.asarray(q) - q0[s_])):
                d.ctrl[aid] = v
        mujoco.mj_step(m, d)
        if ctrl.on_step:
            ctrl.on_step(m, d)


def bowl_two_hands(ctrl, env, it, tr) -> Trial:
    """With the bowl upside down at the counter edge (flop_bowl_edge): the right hand takes
    it under the overhanging rim and the left hand clamps the foot from above, so it can't
    pivot in the rim pinch. Both carry it to the wire rack and set it down tilted, front rim
    up; the right hand lets go and slides out under the raised rim, then the left lets go
    and lifts away."""
    m, d = env.model, env.data
    b = m.body(it.name).id
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    Y = np.array([0, 1.0, 0])
    c = d.xpos[b].copy()  # foot centre, on top
    rim_front_y = c[1] - rt
    r_pos = np.array([c[0], min(rim_front_y + UNDER_RIM_DEPTH, -0.012), scene.COUNTER_Z + 0.02])
    R_r = g.tcp_frame(Y, Z)
    l_pos = c - FOOT_GRIP_DEPTH * Z
    # Left fingers close front to back: the bowl would swing about the rim pinch, which
    # moves the foot front to back, so the fingers block that directly rather than by
    # friction. (Closing side to side, the foot slipped out during the drive.)
    R_l = g.tcp_frame(-Z, [0, 1.0, 0])
    tr.stage = "plan two-hand pick"
    plan = plan_both(m, d, {"r": [(r_pos - 0.10 * Y, R_r), (r_pos, R_r)],
                            "l": [(l_pos + 0.12 * Z, R_l), (l_pos, R_l)]}, c, [it.name])
    if plan is None:
        tr.notes.append("no base pose lets both hands reach the bowl at the counter edge")
        return tr
    base, qs = plan
    g.drive_base(ctrl, *base, clear_y=-1.0, keep_out=chassis_blocked)
    tr.stage = "two-hand pick"
    g.set_gripper(ctrl, "l", 0.05)
    g.set_gripper(ctrl, "r", 0.025)
    move_both(ctrl, {"r": qs["r"][0], "l": qs["l"][0]}, 2.0)
    move_both(ctrl, {"r": qs["r"][1], "l": qs["l"][1]}, 1.2)
    g.close_gripper(ctrl, "r")
    g.close_gripper(ctrl, "l")
    rel = {s_: g.grasp_transform(m, d, s_, it.name) for s_ in "rl"}
    up = {}
    for s_ in "rl":
        p, R = g.tcp_pose(m, d, s_)
        up[s_] = ctrl.ik_pose(s_, p + 0.12 * Z, R)[0]
    move_both(ctrl, up, 1.5)
    ctrl.run(0.5)
    if not (g.holding(m, d, "r", it.name) or g.holding(m, d, "l", it.name)) or d.xpos[b][2] < scene.COUNTER_Z + 0.10:
        tr.notes.append("lost the bowl lifting it with both hands")
        return tr
    tr.notes.append(f"lifted with both hands; bowl axis z {d.xmat[b][8]:.2f}; holding r={g.holding(m, d, 'r', it.name)} "
                    f"l={g.holding(m, d, 'l', it.name)}")
    rel = {s_: g.grasp_transform(m, d, s_, it.name) for s_ in "rl"}
    # rack pose: upside down at its target, tilted front rim up
    tgt = env.layout.rack_targets[it.name]
    o, Rr = env.frame_pose("upper_rack")
    p_t = o + Rr @ tgt.pos
    R_inv = Rr @ g.quat_to_R(tgt.quat)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rim = np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)]
    # keep the bowl's current spin about its axis (the hands are where they are)
    Rb = d.xmat[b].reshape(3, 3).copy()
    tr.stage = "plan two-hand place"
    plan2 = None
    for tilt in np.radians(BOWL_TILTS):
        best_spin = None
        for spin in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            Ri = g.rot_about([1.0, 0, 0], -tilt) @ R_inv @ g.rot_about([0, 0, 1], spin)
            dev = np.linalg.norm(Ri - Rb)
            if best_spin is None or dev < best_spin[0]:
                best_spin = (dev, Ri)
        Ri = best_spin[1]
        pos = p_t.copy()
        pos[2] = o[2] + scene.WIRE_R + 0.008 - (rim @ Ri.T)[:, 2].min()
        poses = {}
        for s_ in "rl":
            tp, tR = g.tcp_for_item(rel[s_], pos, Ri)
            poses[s_] = [(tp + 0.12 * Z, tR), (tp, tR)]
        plan2 = plan_both(m, d, poses, p_t, [it.name])
        if plan2 is not None:
            break
    if plan2 is None:
        tr.notes.append("no base pose lets both hands put the bowl in the rack")
        return tr
    base2, qs2 = plan2
    tr.stage = "two-hand carry"
    g.drive_base(ctrl, *base2, clear_y=-1.0, keep_out=chassis_blocked, accel=TWO_HAND_ACCEL, yaw_accel=0.6)
    tr.notes.append(f"after the drive: bowl axis z {d.xmat[b][8]:.2f}; holding r={g.holding(m, d, 'r', it.name)} "
                    f"l={g.holding(m, d, 'l', it.name)}")
    if getattr(ctrl, "path_blocked", False):
        tr.notes.append("no collision-free drive path to the rack base pose")
    tr.stage = "two-hand place"
    move_both(ctrl, {"r": qs2["r"][0], "l": qs2["l"][0]}, 2.0)
    move_both(ctrl, {"r": qs2["r"][1], "l": qs2["l"][1]}, 1.5)
    # right hand: open a little and slide straight back out under the raised rim
    g.set_gripper(ctrl, "r", 0.02, seconds=0.6)
    p, R = g.tcp_pose(m, d, "r")
    g.move_tcp_pose(ctrl, "r", p - 0.10 * R[:, 2], R, seconds=1.2)
    g.move_tcp_pose(ctrl, "r", p - 0.10 * R[:, 2] + 0.10 * Z, R, seconds=1.0)
    # left hand: open and lift straight up off the foot
    g.set_gripper(ctrl, "l", 0.05, seconds=0.6)
    p, R = g.tcp_pose(m, d, "l")
    g.move_tcp_pose(ctrl, "l", p + 0.10 * Z, R, seconds=1.0)
    ctrl.run(1.5)
    res = env.evaluate()[0]
    tr.success = res.success
    tr.stage = "done"
    tr.notes.append(f"in the rack: axis z {d.xmat[b][8]:.2f}")
    if not res.success:
        tr.notes.append(f"check failed: in_rack={res.correct_zone} settled={res.settled} oriented={res.oriented}")
    return tr


def regrasp_foot(ctrl, env, item, tr) -> bool:
    """Pick an upside-down bowl from above by its foot. The walls flare out downward, so
    the bowl wedges into the fingers rather than sliding out."""
    m, d = env.model, env.data
    tr.stage = "regrasp"
    b = m.body(item).id
    p = d.xpos[b].copy()  # foot centre, now on top
    pos = p - 0.015 * Z
    R = g.tcp_frame(-Z, [1.0, 0.0, 0.0])
    got = _reach_any(ctrl, env, [[(pos + 0.12 * Z, R), (pos, R)]], item, tr, "upside-down bowl")
    if got is None:
        return False
    qs = got[1]
    ctrl.move_joints(SIDE, qs[0], 2.0)
    g.set_gripper(ctrl, SIDE, 0.05)
    ctrl.move_joints(SIDE, qs[1], 1.2)
    g.close_gripper(ctrl, SIDE)
    g.move_tcp_pose(ctrl, SIDE, pos + 0.15 * Z, R, seconds=1.2)
    ctrl.run(0.3)
    if not (g.holding(m, d, SIDE, item) and d.xpos[b][2] > scene.COUNTER_Z + 0.12):
        tr.notes.append("lost or never held the bowl when re-picking it")
        return False
    return True


def regrasp_lying(ctrl, env, item, t, tr) -> bool:
    """Pick a cup lying on its side by the base end, approaching along its axis, so that
    tipping the approach down afterwards leaves the cup hanging opening-down."""
    m, d = env.model, env.data
    tr.stage = "regrasp"
    b = m.body(item).id
    p = d.xpos[b].copy()
    u = d.xmat[b].reshape(3, 3)[:, 2].copy()  # base -> opening
    u[2] = 0
    u /= np.linalg.norm(u)
    R = g.tcp_frame(u, np.cross(u, Z))
    pos = p + REGRASP_DEPTH * u
    pre = pos - 0.12 * u
    got = _reach_any(ctrl, env, [[(pre + 0.12 * Z, R), (pre, R), (pos, R)]], item, tr, "lying cup")
    if got is None:
        return False
    qs = got[1]
    ctrl.move_joints(SIDE, qs[0], 2.0)
    g.set_gripper(ctrl, SIDE, 0.055)
    ctrl.move_joints(SIDE, qs[1], 1.0)
    ctrl.move_joints(SIDE, qs[2], 1.2)
    g.close_gripper(ctrl, SIDE)
    g.move_tcp_pose(ctrl, SIDE, pos + 0.15 * Z, R, seconds=1.2)
    ctrl.run(0.3)
    if not (g.holding(m, d, SIDE, item) and d.xpos[b][2] > scene.COUNTER_Z + 0.08):
        tr.notes.append("lost or never held the cup when re-picking it")
        return False
    return True


REGRASP_DEPTH = 0.04  # how far past the cup's base the fingers pinch
GRIPPER_OPEN_MAX = 0.06
PUSH_HEIGHT = 0.45  # TCP height for pushing a cup over, as a fraction of its height



def plan2_R(plan, m, d):
    return plan2_R.R


plan2_R.R = np.eye(3)


def tcp_carry(m, d):
    """Current TCP lifted to 1.15 m: carry height above the counter."""
    p, R = g.tcp_pose(m, d, SIDE)
    p = p.copy()
    p[2] = max(p[2], 1.15)
    return p, R
