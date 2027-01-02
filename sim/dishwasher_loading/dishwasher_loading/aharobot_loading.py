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

import functools
import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .env import DishLoadingEnv, loading_layout

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "robot" / "aharobot"))
import grasping as g  # noqa: E402
import together  # noqa: E402
import variants  # noqa: E402
from aharobot_utils import Controller  # noqa: E402
from compute import first, job  # noqa: E402

from dish_unloading import items, scanned, scene  # noqa: E402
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
BOWL_AT = None  # (x, y, z): start the bowl here instead, for example on the sink floor
PLATE_OVERHANG = 0.08  # how far plates are staged over the counter's front edge
VARIANT = "stock"  # a name from robot/aharobot/variants.py: "stock", "tall", "pitch", ...
LIFT_EXTRA = None  # m; overrides the variant's extra lift travel
RISER = None  # m; overrides the variant's post between lift carriage and arm
RISER_ARMS = None  # which arms have that post: "r", "l" or "rl"
GRIPPER = None  # overrides the variant's gripper (variants.GRIPPERS)
PLANNER = False  # True: big arm moves are planned around obstacles (robot/aharobot/planning.py), arm poses
# that press on the robot itself are rejected, and the idle arm is parked at the top
CUP_FROM_INSIDE = True  # tip cups over with the fingers inside; False: push from outside
EYES = None  # None: item poses come from the simulator. Else a seeing.Eyes: from the head camera
MUG_BACK = 0.015  # m, see build()
FREE_SPOTS = False  # True: plates and cutlery may go to another free slot if theirs can't be reached
GLASS_X = 0.15  # rack x of the glass spot used instead of the far left one, see build()
SAFETY = None  # (ctrl, env, item) -> safe_stop.SafeStop: run_trial then loads with load_safely
NOSLIP = 10  # MuJoCo's extra friction passes per step; at 0 held items creep out of closed fingers
TURN_MUGS = False  # with ITEM_JITTER: turn mugs too, so the handle may point anywhere
ITEM_JITTER = 0.0  # >0: move the item's start by up to this much (m), and turn cutlery up to 25 degrees


def item_pose(ctrl, env, item, moment: str):
    """(position, rotation) of an item standing on the counter: from the simulator, or from
    the head camera when EYES is set. moment: "pick", or "tipped" (just pushed over)."""
    if EYES is not None:
        return EYES.look(ctrl, env, item, moment)
    b = env.model.body(item).id
    return env.data.xpos[b].copy(), env.data.xmat[b].reshape(3, 3).copy()


def held_pose(m, d, item):
    """The item in the hand's frame, after a pick."""
    return EYES.held(m, d, SIDE, item) if EYES is not None else g.grasp_transform(m, d, SIDE, item)

# chassis footprint in the base frame (x forward), from aharobot.xml base_chassis
CHASSIS = variants.base_extent()
DOOR_X = (scene.DW_X[0] - 0.03, scene.DW_X[1] + 0.03)


def drive(ctrl, base, tr=None, first=None, then=None, grip=None, side=None, patient=True) -> None:
    """To a base pose by the counter or the dishwasher. On the way the arm goes to joints `first` (straight away) and `then`
    (for the arrival), and the fingers open to `grip`: all together if together.ON and there's a clear way, else one after the other."""
    side = side or SIDE
    if together.ON and together.go(ctrl, base, chassis_blocked, side, first, then, None if grip is None else {side: grip}):
        return g.look_on_arrival(ctrl, *base)
    arm = (lambda q: _patient_move(ctrl, q, 2.0, tr or Trial("", ""))) if patient else (lambda q: ctrl.move_joints(side, q, 1.5))
    if first is not None:
        arm(first)
    g.drive_base(ctrl, *base, clear_y=clear_y(), keep_out=chassis_blocked)
    if grip is not None:
        g.set_gripper(ctrl, side, grip)
    if then is not None:
        arm(then)


def clear_y() -> float:
    """Base y of the corridor in front of the open door, where the robot drives sideways."""
    return -1.0 + scene.DOOR_FRONT_Y + 0.62


def pre_height() -> float:
    """How far above its spot an item is brought in, so it clears the rack's walls."""
    return max(0.12, scene.RACK_WALL + 0.03)


def set_sink_depth(depth: float):
    """Depth of the optional sink (scene works out its floor and drain heights at import,
    so all three are set here)."""
    scene.SINK_DEPTH = depth
    scene.SINK_FLOOR_Z = scene.COUNTER_Z - depth
    scene.DRAIN_C = np.array([(scene.SINK_X[0] + scene.SINK_X[1]) / 2,
                              (scene.SINK_Y[0] + scene.SINK_Y[1]) / 2, scene.SINK_FLOOR_Z])


def chassis_blocked(x, y, yaw) -> bool:
    """True if the chassis footprint overlaps the counter (y > 0) or the open door."""
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = _footprint()
    px, py = x + c * a - s * b, y + s * a + c * b
    if py.max() > -0.01:
        return True
    return bool(np.any((px > DOOR_X[0]) & (px < DOOR_X[1]) & (py > scene.DOOR_FRONT_Y - 0.02)))


def _blocked_many(poses):
    """chassis_blocked for each row (x, y, yaw)."""
    x, y, yaw = np.asarray(poses, float).T[:, :, None]
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = _footprint()
    px, py = x + c * a - s * b, y + s * a + c * b
    return (py.max(1) > -0.01) | np.any((px > DOOR_X[0]) & (px < DOOR_X[1]) & (py > scene.DOOR_FRONT_Y - 0.02), axis=1)


chassis_blocked.many = _blocked_many


@functools.lru_cache
def _footprint():
    return variants.base_points()


def _higher(ctrl, q, item, base=None, up=0.12):
    """Arm pose `q` with the lift up to `up` higher, to come down from; as much as leaves the arm
    clear of the robot itself (the pitch arm's elbow can meet the head)."""
    m = ctrl.m
    d2 = mujoco.MjData(m)
    d2.qpos[:] = ctrl.d.qpos
    for dz in (up, up / 2):
        q_hi = np.array(q, float)
        q_hi[0] = min(q_hi[0] + dz, 1.15)
        d2.qpos[ctrl.qadr[SIDE]] = q_hi
        if base is not None:
            g._set_base(m, d2, *base)
        mujoco.mj_forward(m, d2)
        if not g.robot_collisions(m, d2, [item], self_collide=True):
            return q_hi
    return np.array(q, float)


# Where roll_over can do with a mug's handle: angle from pointing at the robot, counterclockwise
# seen from above. The pitch arm only gets round the mug from the robot's left, so the handle
# has to be to the robot's right or behind.
HANDLE_OK = np.radians([75, 285])
HANDLE_OK_PITCH = np.radians([75, 183])


def turn_handle_away(ctrl, env, item, t, tr, most=3) -> bool:
    """If a mug's handle points to where the hand has to come in, pinch the rim from above and
    turn the mug on the spot until it is out of the way. It slips in the fingers and turns less
    than they do, so look again afterwards, and turn it again if need be, up to `most` times."""
    m, d = env.model, env.data
    c, Ri = item_pose(ctrl, env, item, "pick")
    rb, rt, h, w = ITEM_TYPES[t].dims
    at = np.arctan2(Ri[1, 0], Ri[0, 0])
    off = (at + np.pi / 2) % (2 * np.pi)  # handle's angle from pointing at the robot (-y)
    lo, hi = HANDLE_OK_PITCH if ctrl.pitch_arm else HANDLE_OK
    if lo <= off <= hi:
        return True
    if not most:
        tr.notes.append("the handle is still in the way")
        return False
    tr.stage = "turn the handle away"
    cands, turns = [], []
    spare = np.radians(25)
    ways = [(end - off + np.pi) % (2 * np.pi) - np.pi for end in (lo + spare, hi - spare)]
    for turn in sorted(ways, key=abs):  # the shorter way first
        n = int(np.ceil(abs(turn) / np.radians(15)))
        for start in np.radians([90, -90, 60, -60, 120, -120, 180]):  # pinch here, from the handle
            poses = []
            for k in range(n + 1):
                a = at + start + turn * k / n
                out = np.array([np.cos(a), np.sin(a), 0.0])
                poses.append((c + (rt - w / 2) * out + (h - 0.015) * Z, g.tcp_frame(-Z, out)))
            for f in (0, np.pi):  # either finger inside
                F = g.rot_about(Z, f)
                q = [(p, F @ R) for p, R in poses]
                cands.append([(q[0][0] + 0.10 * Z, q[0][1]), *q])
                turns.append(turn)
    for i, poses in enumerate(cands):
        plan = g.plan_base(m, d, SIDE, poses, near=c, ignore=[item], keep_out=chassis_blocked, self_collide=True,
                           **COARSE)
        # the wrist must turn all the way without meeting its limit and going round the other way
        if plan is not None and np.abs(np.diff([q[5] for q in plan.qs[1:]])).max() < np.radians(40):
            break
    else:
        tr.notes.append("no base pose lets the wrist turn the mug far enough")
        return False
    qs = plan.qs
    drive(ctrl, plan.base, tr, then=_higher(ctrl, qs[0], item, plan.base), grip=0.018, patient=False)
    ctrl.move_joints(SIDE, qs[0], 1.0)
    out = (cands[i][1][0] - c) * [1, 1, 0]
    if not lower_onto_rim(ctrl, cands[i][1], -out / np.linalg.norm(out), tr):
        return turn_handle_away(ctrl, env, item, t, tr, most - 1)
    g.close_gripper(ctrl, SIDE)
    for pose in cands[i][2:]:
        straight(ctrl, pose, 0.6)
    g.set_gripper(ctrl, SIDE, 0.018)
    p, R = g.tcp_pose(m, d, SIDE)
    straight(ctrl, (p + 0.12 * Z, R), 1.0)
    if EYES is not None:
        EYES.fresh = None  # it isn't where it was
    tr.notes.append(f"turned the hand {np.degrees(turns[i]):.0f} deg to get the mug's handle out of the way")
    return turn_handle_away(ctrl, env, item, t, tr, most - 1)


def feel_rim(ctrl, env, item, t, tr, ways) -> bool:
    """Pinch the item's rim from above and let go again, on one of the sides `ways` (unit vectors
    from its middle): the arm then knows to the millimetre where it is along that way too. The
    camera is about a centimetre off, and roll_over's fingers need better than that."""
    m, d = env.model, env.data
    rb, rt, h, w = ITEM_TYPES[t].dims
    cands = []
    for u in ways:
        at, R = EYES.pos + (rt - 0.006) * u + (h - 0.015) * Z, g.tcp_frame(-Z, abs(u))
        cands.append([(at + 0.12 * Z, R), (at, R)])
    got = _reach_any(ctrl, env, cands, item, tr, "the rim to feel it", from_here=False)
    if got is None:
        return False
    i, qs = got
    ctrl.move_joints(SIDE, qs[0], 1.5)
    g.set_gripper(ctrl, SIDE, 0.03)
    straight(ctrl, cands[i][1], 1.2)
    g.close_gripper(ctrl, SIDE)
    if g.holding(m, d, SIDE, item):
        EYES.pinched(g.tcp_pose(m, d, SIDE)[0], -ways[i], t)
    g.set_gripper(ctrl, SIDE, 0.03)
    straight(ctrl, cands[i][0], 1.0)
    return True


def solve_base(ctrl, options, ignore, stats=None, tries=1500, open_to=None, placing=False):
    """For when plan_base's rings found nothing: solve base and arm together, for any of
    `options` (lists of TCP poses). Returns (plan, option index) or None."""
    return g.solve_base(**_to_solve(ctrl, options, ignore, stats, tries, open_to, placing))


def _to_solve(ctrl, options, ignore, stats, tries, open_to=None, placing=False) -> dict:
    m, d = ctrl.m, ctrl.d
    start = [float(d.qpos[m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw")]
    there = together.reachable(start, chassis_blocked) if together.ON else lambda *b: False

    def blocked(*b):
        return g.base_path(start, *b, clear_y(), chassis_blocked) is None and not there(*b)

    return dict(m=m, d=d, side=SIDE, options=options, ignore=ignore, keep_out=chassis_blocked, tries=tries, stats=stats, open_to=open_to,
                path_blocked=blocked, placing=placing)


@dataclass
class Trial:
    item: str
    type: str
    stage: str = "start"
    grasped: bool = False
    success: bool = False
    notes: list = field(default_factory=list)
    picked: list = field(default_factory=list)  # hand poses above and at the pick, to put it back
    put_at: object = None  # where the robot thinks it put the item back, when it finds items by camera
    planner: object = None  # the ArmPlanner used, if any; its .log lists every planned move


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
    limit = np.pi if wide_wrist is True else float(wide_wrist)
    return variants.attach(scene_xml, VARIANT, lift_extra=LIFT_EXTRA or None, gripper=GRIPPER, riser=RISER,
                           riser_arms=RISER_ARMS,
                           wrist_limit=limit).compile()


def build(seed: int, item_type: str, wide_wrist: bool | float = False, start_lying: bool = False, others=()):
    """Scene with one item of `item_type` on the counter and AhaRobot. start_lying stages a
    cup or glass on its side (opening toward -x), to test re-picking on its own. others: more
    scene.PlacedItem to put in the scene, such as dishes that are already in the cupboard."""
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
    lay.items = [it, *others]
    lay.rack_targets = {it.name: lay.rack_targets[it.name]}
    scene.WIRE_RACKS = WIRE_RACK
    adjust_targets(lay)
    upper = lay.rack_targets[it.name].where == "dishwasher_upper"
    env = make_env(lay, upper, wide_wrist)
    env._item_names = [it.name]
    env._item_type = {it.name: item_type}
    return env, it


def adjust_targets(lay) -> None:
    """Move rack places that the arm can't use."""
    for tgt in lay.rack_targets.values():
        if WIRE_RACK and tgt.type == "mug" and scene.DISHWASHER == "simple":
            # The wire rack's bowl tines end 3 mm from a mug standing in its spot. A firmly held mug
            # comes down on their tips and is levered over, so aim further back.
            tgt.pos[1] += MUG_BACK
        if tgt.type == "glass" and scene.DISHWASHER == "real" and tgt.pos[0] < -0.15:
            # The hand is too wide for the glass spot in the corner by the left and back walls. The
            # row has as much room at its other end.
            tgt.pos[0] = GLASS_X


GLAZE = 0.4  # friction of plates on each other and on the counter (a guess); else 0.8 to 0.9


def make_env(lay, upper: bool, wide_wrist: bool | float = False, sleep: bool = False,
             glaze: bool = False):
    """Simulate `lay` with AhaRobot at its start, and the upper or lower rack pulled out. sleep:
    dishes at rest cost nothing, for scenes with many. glaze: plates slide on each other as easily
    as glazed ones (GLAZE)."""
    scene.SINK = SINK
    m = attach_robot(scene.build_mjcf(lay, gripper=False), wide_wrist)
    m.opt.noslip_iterations = NOSLIP
    if glaze:  # MuJoCo takes the larger one of two surfaces, so racks and fingers hold plates as before
        for i in range(m.ngeom):
            if m.geom(i).name == "counter_top" or m.body(m.geom_bodyid[i]).name.startswith(tuple(scene.PLATE_ROWS)):
                m.geom_friction[i, 0] = GLAZE
    if sleep:
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        m.opt.sleep_tolerance = 5e-3  # plates tremble a little in wire racks
    d = mujoco.MjData(m)
    d.qpos[m.joint("lower_rack_slide").qposadr[0]] = 0.0 if upper else scene.RACK_OUT_Q
    d.qpos[m.joint("upper_rack_slide").qposadr[0]] = scene.RACK_OUT_Q if upper else 0.0
    mujoco.mj_resetDataKeyframe  # noqa: B018  (keyframes are not merged; set pose by hand)
    for j, v in variants.home(VARIANT).items():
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
    env._item_names = [i.name for i in lay.items]
    env._item_type = {i.name: i.type for i in lay.items}
    return env


def free_spots(env, name):
    """Other rack places where this kind of plate or cutlery could go: free slots in its row of
    tines, or compartments of the basket, emptiest first."""
    m, d, lay = env.model, env.data, env.layout
    tgt = lay.rack_targets[name]
    o, Rr = env.frame_pose("lower_rack")
    there = {n: Rr.T @ (d.xpos[m.body(n).id] - o) for n in env._item_names if n != name}
    if tgt.type in scene.PLATE_ROWS:
        x0, y = scene.PLATE_ROWS[tgt.type]
        near = [p[0] for p in there.values() if abs(p[1] - y) < 0.12 and abs(p[2] - tgt.pos[2]) < 0.1]
        xs = [x0 + scene.PLATE_PITCH * k for k in range(5)]
        return [np.array([x, *tgt.pos[1:]]) for x in xs
                if abs(x - tgt.pos[0]) > 0.01 and all(abs(x - n) > 0.8 * scene.PLATE_PITCH for n in near)]
    if tgt.type in CUTLERY:
        if scene.BASKET_SORTED:  # an empty place among those for its kind
            cells = scene.basket_cells()
            taken = [basket_cell(env, n) for n in there if env._item_type[n] in CUTLERY]
            mine = [k for k in range(len(cells)) if scene.basket_kind(k) == tgt.type]
            return [np.array([np.mean(cells[k][:2]), np.mean(cells[k][2:]), tgt.pos[2]])
                    for k in sorted(mine, key=taken.count) if not (scene.BASKET_WELLS and k in taken)]
        bx, by = scene.BASKET_X, scene.BASKET_Y
        boxes = [(bx[i:i + 2], by[j:j + 2]) for i in range(len(bx) - 1) for j in range(len(by) - 1)]
        full = [sum(b[0][0] < p[0] < b[0][1] and b[1][0] - 0.02 < p[1] < b[1][1] + 0.02 for p in there.values()) for b in boxes]
        return [np.array([np.mean(boxes[k][0]), np.mean(boxes[k][1]) + 0.02, tgt.pos[2]]) for k in np.argsort(full, kind="stable")]
    return []


def basket_cell(env, name) -> int | None:
    """Which place in the cutlery basket (scene.basket_cells) the lower end of a piece stands in, if any."""
    d, b = env.data, env.model.body(name).id
    o, Rr = env.frame_pose("lower_rack")
    R = d.xmat[b].reshape(3, 3)
    p = Rr.T @ (d.xpos[b] - np.sign(R[2, 0]) * R[:, 0] * ITEM_TYPES[env._item_type[name]].dims[0] / 2 - o)
    if not -0.02 < p[2] < 0.10:  # not in the basket, or lying across it
        return None
    return next((k for k, (x0, x1, y0, y1) in enumerate(scene.basket_cells()) if x0 <= p[0] <= x1 and y0 <= p[1] <= y1), None)


def _room_on_way(ctrl, points, R) -> float:
    """The least room between the robot's own parts while the hand goes straight from point to point, turned as R."""
    d2 = mujoco.MjData(ctrl.m)
    d2.qpos[:] = ctrl.d.qpos
    mujoco.mj_forward(ctrl.m, d2)
    room = np.inf
    for q in ik_chain(Controller(ctrl.m, d2), d2, SIDE, densify([g.tcp_pose(ctrl.m, d2, SIDE), *((p, R) for p in points)])[1:])[0]:
        d2.qpos[ctrl.qadr[SIDE]] = q
        room = min(room, ctrl.self_check.gap(d2)[0])
    return room


def put_back(ctrl, item, tr) -> bool:
    """Put a held item down again where it was picked up."""
    m, d = ctrl.m, ctrl.d
    if not tr.picked or not g.holding(m, d, SIDE, item):
        return False
    pre, at = [(p + 0.004 * Z, R) for p, R in tr.picked]
    room = ROOM_TO_LET_GO if ITEM_TYPES[tr.type].kind == "plate" else None
    ways = [[pre, at]]
    if room is not None:  # stand where the hand can also come back out from under the plate without folding the arm up
        ways.insert(0, [pre, at, (at[0] - 0.12 * Y, at[1]), (at[0] - 0.12 * Y + 0.10 * Z, at[1])])
    for way in ways:
        plan = g.plan_base(m, d, SIDE, way, near=at[0], ignore=[item], keep_out=chassis_blocked, self_collide=True, open_to=room)
        if plan is not None:
            break
    else:
        plan = (solve_base(ctrl, [[pre, at]], [item], open_to=room) or (None,))[0]
    if plan is None:
        return False
    drive(ctrl, plan.base, tr, then=plan.qs[0])
    straight(ctrl, at, 1.5)
    g.set_gripper(ctrl, SIDE, 0.05 if ITEM_TYPES[tr.type].kind != "hollow" else hand_open(m), seconds=0.8)
    if ITEM_TYPES[tr.type].kind == "plate":  # level, out from under it: going up, the lower finger flips it off the counter
        clear = g.tcp_pose(m, d, SIDE)[0] - 0.12 * Y
        if _room_on_way(ctrl, [clear, clear + 0.10 * Z], at[1]) >= g.SELF_ROOM:
            straight(ctrl, (clear, at[1]), 1.5)
        else:  # the arm would fold into itself: the whole robot goes back instead
            x, y, yaw = (float(d.qpos[m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw"))
            g.drive_base(ctrl, x, y - 0.12, yaw, clear_y=None)
            clear = g.tcp_pose(m, d, SIDE)[0]
        straight(ctrl, (clear + 0.10 * Z, at[1]), 1.0)
    else:
        straight(ctrl, pre, 1.0)
    _let_be(ctrl, item, tr)
    if EYES is not None:
        tr.put_at = at[0] + at[1] @ EYES.rel[0]
    return True


def result(env, name):
    """The success check for one item, whatever else is in the scene."""
    return next(r for r in env.evaluate() if r.name == name)


def grasp_poses(m, d, name: str, t: str, pose=None, other_end: bool = False):
    """(pre-grasp, grasp, opening) TCP poses for the item as it lies now, or at `pose` (p, R).
    other_end: hold cutlery by its head instead of its handle."""
    spec = ITEM_TYPES[t]
    b = m.body(name).id
    p, R = (d.xpos[b].copy(), d.xmat[b].reshape(3, 3)) if pose is None else pose
    if spec.kind == "plate":
        r, th = spec.dims
        approach = np.array([0.0, 1.0, 0.0])
        Rt = g.tcp_frame(approach, Z)
        # pinch as deep as the overhang allows: a longer contact line along the fingers
        # resists the plate's weight torque far better than the fingertips alone
        pos = p + np.array([0, -r + PLATE_OVERHANG - 0.015, 0])
        pos[1] = min(pos[1], -finger_reach(m) - 0.002)  # not into the counter's edge or a pile under it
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
    ax = -R[:, 0] if other_end else R[:, 0]
    pos = p - ax * ((0.20 if other_end else 0.30) * L)  # clear of a spoon's bowl
    pos[2] = max(pos[2], scene.COUNTER_Z + (0.014 if finger_reach(m) > 0.018 else 0.008))
    Rt = g.tcp_frame(-Z, np.cross(Z, ax))
    return (pos + 0.10 * Z, Rt), (pos, Rt), 0.03


LEAN_IN = 0.012  # m: cutlery whose middle stands this far inwards of its lower end falls towards the rack's middle


def leans_out() -> bool:
    """Can cutlery fall outwards over the basket's wall? In the real dishwasher's narrow open basket long pieces then
    end up past the rack's side, where they catch on the dishwasher's front edge and stop the rack."""
    return scene.DISHWASHER == "real" and not scene.BASKET_WELLS


def place_candidates(env, name, t, rel, regrasped: bool = False, any_turn: bool = False, lean: bool = False):
    """TCP (pre-place, place) pairs for the item's rack target, spun about symmetry axes.
    any_turn: cutlery may stand in its compartment turned any way about the vertical.
    lean: where another dish leans into a plate's slot, lean it the same way and slide it in along its own plane.
    Cutlery: only ways that make it fall towards the rack's middle (see leans_out)."""
    m, d = env.model, env.data
    tgt = env.layout.rack_targets[name]
    rack = "lower_rack" if tgt.where == "dishwasher_lower" else "upper_rack"
    o, Rr = env.frame_pose(rack)
    p_t = o + Rr @ tgt.pos + np.array([0, 0, 0.006])
    R_t = Rr @ g.quat_to_R(tgt.quat)
    spec = ITEM_TYPES[t]
    spins = np.linspace(0, 2 * np.pi, 12, endpoint=False) if spec.kind in ("plate", "hollow") else [0.0]
    turn = any_turn and spec.kind == "cutlery"
    if turn:
        spins = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    out = []
    way = Z
    if spec.kind == "plate" and FREE_SPOTS:
        foot = p_t - spec.dims[0] * Z
        for a in np.radians([0, 5, -5, 10, -10] if lean else [0]):
            T = g.rot_about(Rr[:, 1], a)
            at, way = foot + T @ (p_t - foot), T @ Z
            if _item_fits(m, d, name, at, T @ R_t, pre_height(), side=0.003, dishes_only=True, way=way):
                p_t, R_t = at, T @ R_t
                break
        else:
            return []  # another dish leans into this slot
    for s in spins:
        Ri = g.rot_about(Z, s) @ R_t if turn else R_t @ g.rot_about([0, 0, 1], s)
        ats = [p_t]
        if turn and t == "chef_knife":
            # held a few degrees off level, it needs the hand tipped past straight down, which the
            # wrist can't do: put it down as it hangs under an upright hand instead
            z = g.tcp_for_item(rel, p_t, Ri)[1][:, 2]
            off = np.arccos(np.clip(-z[2], -1, 1))
            if 1e-3 < off < np.radians(8):
                axis = np.cross(z, -Z)
                Ri = g.rot_about(axis / np.linalg.norm(axis), off) @ Ri
        if turn and t in CUTLERY:
            # Its lower end has to stay in its compartment: aim that at the middle, or a bit
            # beside it if other pieces are there already.
            low = -np.sign(R_t[2, 0]) * spec.dims[0] / 2
            end = (Rr.T @ (p_t + low * R_t[:, 0] - o))[:2]
            mid = [np.mean(b[max(0, min(len(b) - 2, np.searchsorted(b, e) - 1)):][:2])
                   for b, e in zip((np.array(scene.BASKET_X), np.array(scene.BASKET_Y)), end)]
            beside = ((0, 0), (0.018, 0), (-0.018, 0), (0, 0.02), (0, -0.02))
            inwards = (-low * Ri[:, 0]) @ Rr[:, 0] * -np.sign(np.mean(scene.BASKET_X))  # its middle from its lower end
            if lean and inwards < LEAN_IN:
                continue
            if scene.BASKET_WELLS:
                c = min(scene.basket_cells(), key=lambda c: abs(end[0] - (c[0] + c[1]) / 2) + abs(end[1] - (c[2] + c[3]) / 2))
                mid, beside = [(c[0] + c[1]) / 2, (c[2] + c[3]) / 2], ((0, 0), (0.005, 0), (-0.005, 0), (0, 0.005), (0, -0.005))
            ats = []
            # where the hand can't get low enough, let go up to 5 cm higher: it drops into the compartment
            for up, (dx, dy) in itertools.product((0.0, 0.025, 0.05), beside):
                e = o + Rr @ np.array([mid[0] + dx, mid[1] + dy, 0])
                ats.append(np.array([*e[:2], p_t[2] + up]) - low * Ri[:, 0] * [1, 1, 0])
        elif turn:  # chef knife: a little to the side or nearer, or let go up to 2 cm higher
            ats = [p_t + Rr @ np.array([dx, dy, dz]) for dz in (0.0, 0.01, 0.02) for dy in (0.0, -0.01) for dx in (0.0, 0.04, -0.04)]
        if spec.kind == "cutlery" and scene.DISHWASHER == "real":  # not onto the basket's edge or another dish
            ats = [at for at in ats if _item_fits(m, d, name, at, Ri, pre_height(), side=0.003)]
        for at in ats:
            tp, tR = g.tcp_for_item(rel, at, Ri)
            if spec.kind == "hollow" and not regrasped:
                # turn the item over by rolling about the approach axis; turning it about the pinch
                # axis lets gravity pivot it between the fingertips (seen in trials with the glass)
                if abs(tR[2, 2]) > 0.3:
                    continue
                pref = -abs(tR[2, 2])
            else:
                pref = -tR[2, 2]  # prefer approach pointing down
            out.append(((tp + pre_height() * way, tR), (tp, tR), pref - 10 * max(0.0, at[2] - p_t[2])))
    out.sort(key=lambda c: -c[2])
    return [(a, b) for a, b, _ in out]


def jitter_item(env, name, t, seed):
    """Move the staged item, so that its place has to be found. Plates keep their overhang."""
    m, d = env.model, env.data
    a = m.jnt_qposadr[m.body(name).jntadr[0]]
    rng = np.random.default_rng(5000 + seed)
    dx, dy, turn = rng.uniform(-1, 1, 3)
    kind = ITEM_TYPES[t].kind
    d.qpos[a] += ITEM_JITTER * dx
    d.qpos[a + 1] += 0.01 * dy if kind == "plate" else ITEM_JITTER * dy
    if kind == "cutlery" or (TURN_MUGS and ITEM_TYPES[t].handle):
        R = g.rot_about(Z, (np.radians(25) if kind == "cutlery" else np.pi) * turn) @ g.quat_to_R(d.qpos[a + 3:a + 7])
        mujoco.mju_mat2Quat(d.qpos[a + 3:a + 7], R.ravel())
    mujoco.mj_forward(m, d)


def run_trial(seed: int, item_type: str, on_step=None, wide_wrist: bool | float = False,
              regrasp: bool | None = None, start_lying: bool = False) -> Trial:
    env, it = build(seed, item_type, wide_wrist, start_lying)
    m, d = env.model, env.data
    ctrl = Controller(m, d, on_step=on_step)
    if PLANNER:
        from planning import ArmPlanner

        ctrl.planner = ArmPlanner(ctrl)
    tr = Trial(it.name, item_type, planner=ctrl.planner)
    if item_type == "bowl" and BOWL_JITTER > 0:
        j = m.body(it.name).jntadr[0]
        a = m.jnt_qposadr[j]
        rng = np.random.default_rng(1000 + seed)
        d.qpos[a] += rng.uniform(-BOWL_JITTER, BOWL_JITTER)
        d.qpos[a + 1] = np.clip(d.qpos[a + 1] + rng.uniform(-BOWL_JITTER, BOWL_JITTER), 0.12, 0.45)
        mujoco.mj_forward(m, d)
        tr.notes.append(f"bowl starts at x {d.qpos[a]:.2f}, y {d.qpos[a + 1]:.2f}")
    if item_type == "bowl" and BOWL_AT is not None:
        a = m.jnt_qposadr[m.body(it.name).jntadr[0]]
        d.qpos[a:a + 3] = BOWL_AT
        mujoco.mj_forward(m, d)
        tr.notes.append(f"bowl starts at x {BOWL_AT[0]:.2f}, y {BOWL_AT[1]:.2f}, "
                        f"{(BOWL_AT[2] - scene.COUNTER_Z) * 100:+.1f} cm from the counter top")
    if ITEM_JITTER > 0:
        jitter_item(env, it.name, item_type, seed)
    ctrl.run(1.0)  # let the item settle on the counter
    if SAFETY is not None:
        ctrl.safety = SAFETY(ctrl, env, it.name)
        return load_safely(ctrl, env, it, tr, regrasp, start_lying)
    return load_item(ctrl, env, it, tr, regrasp, start_lying)


def _in_rack(env, p, name, above) -> bool:
    """Is `p` over or in the rack that `name` goes into, less than `above` over its place there?"""
    tgt = env.layout.rack_targets[name]
    o, Rr = env.frame_pose("lower_rack" if tgt.where == "dishwasher_lower" else "upper_rack")
    q = Rr.T @ (p - o)
    return bool(np.all(np.abs(q[:2]) < 0.32) and q[2] < tgt.pos[2] + above)


def load_safely(ctrl, env, it, tr, regrasp=None, start_lying=False) -> Trial:
    """load_item under ctrl.safety (robot/aharobot/safe_stop.py): not started without enough battery and room around it,
    held still near somebody, and put back where it was picked up if the chore has to end early. An item that is already going
    down into the rack is let go there first: that is quicker and safer than taking it out again."""
    from safe_stop import NotStarted, StopChore, Spot, item_pose, kind_of, mass

    m, d, S = env.model, env.data, ctrl.safety
    name = it.name
    below = pre_height() - 0.03  # where it has started on its way down

    def busy():  # the hand or the item is between the tines
        return any(_in_rack(env, p, name, h) for p, h in (
            (item_pose(m, d, name)[0], below), (g.tcp_pose(m, d, SIDE)[0], below + 0.05)))

    S.defer = busy
    try:
        S.item(name, kind_of(it.type), mass(m, name), SIDE)
        return load_item(ctrl, env, it, tr, regrasp, start_lying)
    except NotStarted as why:
        tr.stage = "not started"
        tr.notes.append(str(why))
        return tr
    except StopChore as why:
        tr.notes.append(f"stopped while at '{tr.stage}': {why}")
        tr.stage = f"stopped: {why}"
    if S.holding():
        p, R = S.picked
        tr.picked = [(p + 0.12 * Z, R), (p, R)]

        def put(spot):
            _lift_clear(ctrl)
            return put_back(ctrl, name, tr)

        tr.notes.append(S.put_down([Spot("where it was", tuple(p[:2]), 15.0)], put))
    else:
        S.retreat(lambda: _lift_clear(ctrl))
        tr.success = result(env, name).success
    return tr


def _lift_clear(ctrl, z=1.15) -> None:
    """Straight up with the lift, until the hand is above the counter and the racks, before anything else moves."""
    q = np.array([ctrl.d.ctrl[a] for a in ctrl.aids[SIDE]])
    up = np.clip(z - g.tcp_pose(ctrl.m, ctrl.d, SIDE)[0][2], 0, ctrl.m.jnt_range[ctrl.jids[SIDE][0], 1] - q[0])
    if up > 0.005:
        q[0] += up
        ctrl.move_joints(SIDE, q, max(0.6, up / 0.2), transit=False)


def load_item(ctrl, env, it, tr, regrasp: bool | str | None = None, start_lying: bool = False) -> Trial:
    """Put one item that stands at the staging spot in its place in the rack. What `regrasp` can
    be is described in the README; other dishes may already be in the racks."""
    m, d, item_type = env.model, env.data, it.type
    if PLANNER and item_type != "bowl":  # one-handed: the idle hand would be in the way
        ctrl.planner.park("l" if SIDE == "r" else "r")
    # bowls: regrasp=True turns it over in the air (flop_bowl, the bowl stays hooked on the
    # inner finger); regrasp="edge" turns it over at the counter edge (flop_bowl_edge)
    flop = item_type == "bowl" and regrasp in (True, "edge", "rack_edge", "wire", "under_rim", "two_hands",
                                               "held_flip", "held_two_hands")
    edge = regrasp == "edge"
    rack_edge = regrasp == "rack_edge"
    wire = regrasp == "wire"
    under_rim = regrasp == "under_rim"
    two_hands = regrasp == "two_hands"
    regrasp_mode = regrasp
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
    if regrasp == "roll_over" and ITEM_TYPES[item_type].kind == "hollow":
        return roll_over(ctrl, env, it, item_type, tr)
    if regrasp is None:
        regrasp = item_type in REGRASP_TYPES
    if flop:
        regrasp = False  # bowls are turned over in the hand (flop_bowl), not pushed over
    if regrasp and not start_lying and not (tip_over_inside if CUP_FROM_INSIDE else tip_over)(ctrl, env, it.name, item_type, tr):
        return tr
    if regrasp or start_lying:
        tr.grasped = regrasp_lying(ctrl, env, it.name, item_type, tr)
        if not tr.grasped:
            return tr
        return place_held(ctrl, env, it, item_type, tr, held_pose(m, d, it.name), True)

    slid = False
    if ITEM_TYPES[item_type].kind == "plate":
        y = item_pose(ctrl, env, it.name, "pick")[0][1]
        slid = y > ITEM_TYPES[item_type].dims[0] - PLATE_OVERHANG + 0.012
        if slid and not slide_plate_out(ctrl, env, it.name, item_type, tr):
            return tr
    # Cutlery is held by the end that will point up: some pieces go in the basket handle down,
    # and held by the handle they would need the hand upside down inside the basket.
    head_up = item_type in CUTLERY and g.quat_to_R(env.layout.rack_targets[it.name].quat)[2, 0] > 0
    pre, grasp, opening = grasp_poses(m, d, it.name, item_type, item_pose(ctrl, env, it.name, "pick"), head_up)
    tr.stage = "plan pick"
    if slid:  # open now, so that the plan has room for the fingers beside the forearm
        g.set_gripper(ctrl, SIDE, opening)
    plan = g.plan_base(m, d, SIDE, [pre, grasp], near=grasp[0], ignore=[it.name], keep_out=chassis_blocked,
                       self_collide=True)
    if plan is None:
        plan = (solve_base(ctrl, [[pre, grasp]], [it.name]) or (None,))[0]
    if plan is None:
        tr.notes.append("no base pose reaches the grasp")
        return tr
    tr.stage = "drive to pick"
    hollow = ITEM_TYPES[item_type].kind == "hollow"
    q_hi = np.array(plan.qs[0], float)
    if hollow:
        q_hi[0] = min(q_hi[0] + 0.20, 1.15)  # lift joint
    at_once = together.ON and not slid
    if slid:  # get the hand ready further back: a finger swinging past the plate can lift its rim
        x, y, yaw = plan.base
        drive(ctrl, (x, y - 0.30, yaw), tr, then=plan.qs[0])
    if at_once:
        drive(ctrl, plan.base, tr, then=q_hi, grip=opening, patient=False)
    else:
        g.drive_base(ctrl, *plan.base, clear_y=None if slid else clear_y(), keep_out=chassis_blocked)
    # swing the arm round above the item, then lower to the pre-grasp pose: a straight joint
    # move from the carry pose can sweep the fingers through a tall item and tip it over
    if at_once:
        if hollow:
            ctrl.move_joints(SIDE, plan.qs[0], 1.0)
    elif hollow:
        ctrl.move_joints(SIDE, q_hi, 1.5)
        g.set_gripper(ctrl, SIDE, opening)  # open up here, clear of the item
        ctrl.move_joints(SIDE, plan.qs[0], 1.0)
    else:
        g.set_gripper(ctrl, SIDE, opening)
        if not slid:
            ctrl.move_joints(SIDE, plan.qs[0], 1.5)
    tr.stage = "grasp"
    g.move_tcp_pose(ctrl, SIDE, *grasp, seconds=1.2)
    if EYES is not None:
        EYES.closing(m, d, SIDE, grasp)
    p, R = g.tcp_pose(m, d, SIDE)
    off = f"hand {np.round(1000 * (p - grasp[0])).tolist()} mm and {np.degrees(np.arccos(np.clip((np.sum(R * grasp[1]) - 1) / 2, -1, 1))):.0f} deg off"
    at = d.xpos[m.body(it.name).id].copy()
    g.close_gripper(ctrl, SIDE)
    off += f", item moved {np.round(1000 * (d.xpos[m.body(it.name).id] - at)).tolist()} mm on closing"
    # lift 15 cm, or for an item picked from a sink floor, until the hand is 15 cm above
    # the counter top (never less than 15 cm, so picks from the counter are as before)
    rise = max(0.15, scene.COUNTER_Z + 0.15 - float(grasp[0][2]))
    up = (grasp[0] + rise * Z, grasp[1])
    g.move_tcp_pose(ctrl, SIDE, *up, seconds=1.2 * rise / 0.15)
    ctrl.run(0.3)
    tr.grasped = g.holding(m, d, SIDE, it.name) and d.xpos[m.body(it.name).id][2] > scene.COUNTER_Z + 0.05
    if not tr.grasped:
        tr.notes.append(f"lost or never held the item when lifting ({off})")
        return tr
    rel = held_pose(m, d, it.name)
    tr.picked = [up, grasp]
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
        if regrasp_mode in ("held_flip", "held_two_hands"):
            # turn it over at the counter edge with the left hand holding its foot while
            # the right hand lets go; "held_flip" stops there (did it stay on the counter?)
            ok = flop_bowl_edge_held(ctrl, env, it.name, rel, tr)
            if regrasp_mode == "held_flip" or not ok:
                tr.success = ok and regrasp_mode == "held_flip"
                tr.stage = "done" if ok else tr.stage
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


def _let_be(ctrl, item, tr) -> None:
    """Back further away from the item while it's still between the open fingers, where closing
    them would pick it up again."""
    m, d = ctrl.m, ctrl.d
    hand = {m.body(f"link_{SIDE}{k}").id for k in ("6", "7l", "7r")}
    b = m.body(item).id
    fingers = [m.jnt_qposadr[m.body_jntadr[m.body(f"link_{SIDE}7{k}").id]] for k in "lr"]
    for k in range(6):
        d2 = mujoco.MjData(m)
        caught = False
        for share in (1.0, 0.5, 0.0):  # as open as now, half closed, closed
            d2.qpos[:] = d.qpos
            d2.qpos[fingers] = share * d.qpos[fingers]
            mujoco.mj_forward(m, d2)
            caught |= any({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} & hand and b in m.geom_bodyid[[c.geom1, c.geom2]]
                          for c in d2.contact[:d2.ncon])
        if not caught:
            return
        p, R = g.tcp_pose(m, d, SIDE)
        way = -R[:, 2] if k % 2 == 0 else Z
        if k == 0:
            tr.notes.append(f"{item} is still between the fingers, backing off further")
        g.move_tcp_pose(ctrl, SIDE, p + 0.05 * way, R, seconds=0.5)


def _clear_pose(ctrl, q, item, room=False) -> bool:
    """Whether the arm at `q` touches nothing, itself and the item it holds included (the
    hand may touch the item). room: and keeps g.SELF_ROOM from the rest of the robot."""
    m = ctrl.m
    rel = g.grasp_transform(m, ctrl.d, SIDE, item)
    d2 = mujoco.MjData(m)
    d2.qpos[:] = ctrl.d.qpos
    d2.qpos[ctrl.qadr[SIDE]] = q
    mujoco.mj_forward(m, d2)
    if room and g.self_gap(m, d2, SIDE) < g.SELF_ROOM:
        return False
    p, R = g.tcp_pose(m, d2, SIDE)
    a = m.jnt_qposadr[m.body(item).jntadr[0]]
    d2.qpos[a:a + 3] = p + R @ rel[0]
    mujoco.mju_mat2Quat(d2.qpos[a + 3:a + 7], (R @ rel[1]).ravel())
    mujoco.mj_forward(m, d2)
    hand = {f"link_{SIDE}6", *g.FINGERS[SIDE]}
    own = {m.body(b).name for b in g.subtree(m, item)}
    return all(mine in hand and other in own for mine, other in g.robot_collisions(m, d2, self_collide=True))


def _patient_move(ctrl, q, seconds, tr, exact=False) -> None:
    """move_joints, but give the motion planner more time before falling back to a blind move:
    that swung the forearm into the robot's own wide fingers, or the hand into the bowl.
    exact: end with the arm bent as in q, also when the hand hardly moves (move_joints may then
    only match the hand's place)."""
    if ctrl.planner is not None and (exact or ctrl.is_big_move(SIDE, q)):
        usual = ctrl.planner.timeout
        try:
            for ctrl.planner.timeout in (usual, 5 * usual, 15 * usual):
                if ctrl.planner.move(SIDE, q):
                    return
        finally:
            ctrl.planner.timeout = usual
        tr.notes.append(f"no planned way there ({ctrl.planner.last['why']})")
    ctrl.move_joints(SIDE, q, seconds)


FAR_OFF = 0.15  # m from above its place: more than this isn't the item turning in the hand, the arm didn't arrive
LEANS = (12, 18, 0, 25, 32)  # degrees a cup or bowl may lean when it goes in behind a high rack wall, best first
def _step_clear(ctrl, item, tr, step=0.012, most=4):
    """After letting go: a bowl may lean on one of the open fingers, which would lift it out
    again. Move the hand sideways, towards that finger, until nothing touches the item."""
    m, d = ctrl.m, ctrl.d
    b = m.body(item).id
    ctrl.run(0.3)
    for k in range(most + 1):
        p, R = g.tcp_pose(m, d, SIDE)
        sides = [np.sign((c.pos - p) @ R[:, 1]) for c in d.contact[:d.ncon]
                 if b in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])
                 and {m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name} & set(FINGER_BODIES)]
        if not sides or k == most:
            break
        g.move_tcp_pose(ctrl, SIDE, p + np.sign(sum(sides) or 1.0) * step * R[:, 1], R, seconds=0.3)
    if k:
        tr.notes.append(f"stepped sideways {k} times to get a finger out from under it")


FINGER_BODIES = (f"link_{SIDE}7l", f"link_{SIDE}7r")


def _carry_clear(ctrl, item, carry, base):
    """Joints for carrying the held item near the pose `carry` (or turned as it is now) that
    touch nothing, here or once the robot stands at `base`: of the first few found, the ones
    that turn the arm least (it can get stuck on the way to a folded-over pose). None if there are none."""
    m, d = ctrl.m, ctrl.d
    p, R = carry
    now = g.tcp_pose(m, d, SIDE)[1]
    fwd = p[:2] - d.xpos[m.body("base_link").id][:2]
    fwd = np.r_[fwd / np.linalg.norm(fwd), 0]
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    here = [float(d.qpos[m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw")]
    shifts = sorted(itertools.product((0, -0.1, -0.2, 0.1, 0.2), (0, 0.1), (0, 0.1, -0.1, 0.2, -0.2)),
                    key=lambda o: sum(map(abs, o)))
    q0 = d.qpos[ctrl.qadr[SIDE]].copy()
    for turn, room in ((R, g.SELF_ROOM), (now, g.SELF_ROOM), (R, -1.0), (now, -1.0)):  # with room to the robot itself if there's a way
        found = []
        for out, up, left in shifts:
            q, err = ctrl.ik_pose(SIDE, p + out * fwd + up * Z + left * np.cross(Z, fwd), turn)
            if err > 0.02:
                continue
            d2.qpos[ctrl.qadr[SIDE]] = q
            if room > 0 and g.self_gap(m, d2, SIDE) < room:
                continue
            for at in (here, base):
                for j, v in zip(("base_x", "base_y", "base_yaw"), at):
                    d2.qpos[m.joint(j).qposadr[0]] = v
                mujoco.mj_forward(m, d2)
                if g.robot_collisions(m, d2, [item], self_collide=True):
                    break
            else:
                found.append((np.abs(q - q0)[1:].max(), q))
                if len(found) >= 12:
                    break
        if found:
            return min(found, key=lambda f: f[0])[1]
    return None


COARSE = dict(n_dirs=12, yaw_offsets=(0.0, 0.5, -0.5), aligned_first=True)  # plan_base options for a quick look


def _unspun(goal, rel, now):
    """`goal` (item poses planned with the item held as `rel`), turned about the item's own axis for how it's held `now`.
    For round things: the camera can't see how far they're turned, so `rel` may be half a turn off, and the hand
    would go under the plate to turn it to where it makes no difference."""
    M = rel[1].T @ now[1]
    T = g.rot_about(Z, np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))
    return [(p, R @ T) for p, R in goal]


def _same_way(ctrl, above, down) -> bool:
    """Whether the arm gets from where it is to `above` and straight on down to `down` without folding over to another
    way of reaching them, which swings what it holds through everything around."""
    q, err = ctrl._ik_once(SIDE, above[0], False, 150, None, above[1])
    return err < 0.01 and ctrl._ik_once(SIDE, down[0], False, 150, ("cmd", q), down[1])[1] < 0.01


def _steady(ctrl, pos, R, seconds) -> bool:
    """move_tcp_pose in short steps, each close to the last. False, and it stays where it is, if that gets it no further."""
    p0 = g.tcp_pose(ctrl.m, ctrl.d, SIDE)[0]
    n = max(1, int(np.ceil(np.linalg.norm(pos - p0) / 0.03)))
    for k in range(1, n + 1):
        q, err = ctrl._ik_once(SIDE, p0 + (pos - p0) * k / n, False, 150, None, R)
        if err > 0.012 or np.abs(q - ctrl.d.qpos[ctrl.qadr[SIDE]])[1:].max() > 0.6:
            return False
        ctrl.move_joints(SIDE, q, seconds / n, transit=False)
    return True


def lowest_x(t, p, R) -> float:
    """x of the lowest point of a plate's middle plane."""
    n = R[:, 2]
    v = -Z + n[2] * n
    return float(p[0] + ITEM_TYPES[t].dims[0] * v[0] / np.linalg.norm(v))


def _way_back(ctrl, p, R, opening, up_first=False):
    """Where the open hand goes after letting go: 10 cm back and 5 cm up, or less far back and higher if the arm would fold into itself.
    The first way on which the arm keeps g.SELF_ROOM from the rest of the robot, else the one with most room.
    opening: what the fingers were told (m each); in the cutlery basket they only get there once they're out of it.
    up_first: straight up if that will do. Pulled back inside the basket, the hand gets caught and the arm bends."""
    d2, adr = mujoco.MjData(ctrl.m), ctrl.qadr[SIDE]
    q0 = ctrl.d.qpos[adr].copy()
    best = None
    ways = ((0.10, 0.05), (0.07, 0.05), (0.05, 0.05), (0.03, 0.08), (0.0, 0.12), (0.0, 0.08))
    for out, up in ways[4:] + ways[:4] if up_first else ways:
        to = p - out * R[:, 2] + up * Z
        q = ctrl.ik_pose(SIDE, to, R)[0]
        d2.qpos[:] = ctrl.d.qpos
        room = np.inf
        for t in np.linspace(0, 1, 9)[1:]:
            d2.qpos[adr] = q0 + t * (q - q0)
            g.open_fingers(ctrl.m, d2, SIDE, opening)
            room = min(room, ctrl.self_check.gap(d2)[0])
        if best is None or room > best[0] + 1e-4:
            best = room, to
        if room >= g.SELF_ROOM:
            break
    return best[1]


def place_held(ctrl, env, it, item_type, tr, rel, regrasped, release: float = 0.05,
               cands=None, groups=None, passes=(400, 1500)) -> Trial:
    """Carry the held item to its rack pose (or one of `cands`), let go and score it.
    groups: lists of candidates to use instead, best first, for racks with high walls: base
    and arm are solved together for one list after the other, with as many random starts as
    each of `passes`."""
    m, d = env.model, env.data
    tr.stage = "plan place"
    if scene.BASKET_WELLS and item_type in CUTLERY:
        release = min(release, 0.03)  # others may stand 5 cm away
        tgt, free = env.layout.rack_targets[it.name], free_spots(env, it.name) if FREE_SPOTS else []
        if free and all(np.linalg.norm(f - tgt.pos) > 0.01 for f in free):
            tgt.pos = free[0]  # an earlier piece took its own
    plan2 = item_goal = None
    stats: dict = {}
    given = cands is not None
    room = ROOM_TO_LET_GO if ITEM_TYPES[item_type].kind == "plate" else None
    tried = {}
    loose = restless(env, it.name) if FREE_SPOTS and groups and ctrl.belief else set()
    if loose:
        tr.notes.append("not where the robot has them: " + ", ".join(sorted(m.body(o).name for o in loose)))

    asked = []

    def ways():
        for tries, (k, group) in itertools.product(passes, enumerate(groups or ())):
            if FREE_SPOTS:  # among other dishes: only where the opening fingers won't push a neighbour over, and where it will stay as it's put
                group = [c for c in group if fingers_clear(env, it.name, *c[1], release)]
                if not group:
                    continue
            asked.append((k, group))
            how = _to_solve(ctrl, [list(c) for c in group], [it.name], stats, tries, placing=True)
            stand = _to_stand(env, it.name, None, None, loose) if FREE_SPOTS else None
            yield place_there, dict(how=how, stand=stand, rel=rel, handle=bool(ITEM_TYPES[item_type].handle), m=m, d=d, tried=tried, stats=stats)

    way = first(ways())
    if way is not None:
        (k, group), got = asked[way[0]], way[1]
        plan2, cands = got[0], group
        plan2_R.R = cands[got[1]][1][1]
        tr.notes.append(f"base and arm solved together for the rack, choice {k + 1} of {len(groups)}")
        if tried:
            tr.notes.append(f"{sum(tried.values())} of {len(tried)} ways to set it down would stand")
        item_goal = [(p + R @ rel[0], R @ rel[1]) for p, R in cands[got[1]]]
    if groups:
        tries = []
    elif given:  # many: search them coarsely, then all at once, before searching the first few in full
        tries = [(c, COARSE) for c in cands] + [(None, None)] + [(c, {}) for c in cands[:12]]
    else:
        cands = place_candidates(env, it.name, item_type, rel, regrasped=regrasped)
        tries = [(c, {}) for c in cands[:6]]
    if item_type in CUTLERY and leans_out():
        tries = []  # as the target has it, it may fall either way
    def all_at_once():
        nonlocal plan2, item_goal
        got = solve_base(ctrl, [list(c) for c in cands], [it.name], stats, open_to=room, placing=True)
        if got is not None:
            plan2 = got[0]
            plan2_R.R = cands[got[1]][1][1]
            tr.notes.append("base and arm solved together for the rack")
            item_goal = [(p + R @ rel[0], R @ rel[1]) for p, R in cands[got[1]]]

    for cand, how in tries:
        if cand is None:
            all_at_once()
        else:
            plan2_R.R = cand[1][1]
            plan2 = g.plan_base(m, d, SIDE, list(cand), near=cand[1][0], ignore=[it.name], keep_out=chassis_blocked,
                                radii=(0.35, 0.45, 0.55), stats=stats, self_collide=True, placing=True, open_to=room, **how)
            if plan2 is not None and scene.DISHWASHER == "real" and ITEM_TYPES[item_type].kind == "plate":
                item_goal = [(p + R @ rel[0], R @ rel[1]) for p, R in cand]  # narrow slots: line it up first
        if plan2 is not None:
            break
    if not given and not groups:
        own = env.layout.rack_targets[it.name].pos
        spots = [own] + (free_spots(env, it.name) if FREE_SPOTS else [])
        plate = ITEM_TYPES[item_type].kind == "plate"
        leans = (False, True) if plate and FREE_SPOTS else (True, False) if item_type in CUTLERY and leans_out() else (False,)
        for lean, spot in itertools.product(leans, spots):
            if plan2 is not None:
                break
            env.layout.rack_targets[it.name].pos = spot
            cands = place_candidates(env, it.name, item_type, rel, regrasped=regrasped, any_turn=True, lean=lean)
            if cands:
                all_at_once()
            if plan2 is not None and spot is not own:
                tr.notes.append(f"its own place can't be reached, taking the free one at {np.round(spot[:2], 2).tolist()}")
            if plan2 is not None and lean and plate:
                tr.notes.append("leaning like the plate beside it")
    if plan2 is None:
        if tried:
            tr.notes.append(f"{sum(tried.values())} of {len(tried)} ways to set it down would stand")
        tr.notes.append("no base pose reaches the rack target with this grasp")
        tr.notes.append(f"rejections: {stats}")
        return tr
    tr.stage = "carry"
    if ITEM_TYPES[item_type].kind == "plate":
        c = d.xpos[m.body(it.name).id]
        if any(abs(o - c)[:2].max() < 0.35 and o[2] > scene.COUNTER_Z - 0.02
               for o in (d.xpos[m.body(n).id] for n in env._item_names if n != it.name)):
            # turned on edge here, it would knock into the dishes on the counter
            x, y, yaw = (float(d.qpos[m.joint(j).qposadr[0]]) for j in ("base_x", "base_y", "base_yaw"))
            g.drive_base(ctrl, x, y - 0.30, yaw, clear_y=None)
    # Carry in the place orientation (plates then hang on edge below the fingers, which
    # loads the pinch far less than holding them flat by the rim).
    p_now = g.tcp_pose(m, d, SIDE)[0]
    carry = (np.array([p_now[0], p_now[1], max(p_now[2], 1.15)]), plan2_R(plan2, m, d))
    q_carry, err = ctrl.ik_pose(SIDE, *carry)
    clear = _carry_clear(ctrl, it.name, carry, plan2.base) if groups else None
    if clear is not None:
        q_carry = clear
    elif err > 0.02:
        q_carry = ctrl.ik_pose(SIDE, *tcp_carry(m, d))[0]
        tr.notes.append("couldn't reorient before driving")
    elif ctrl.planner is not None and not _clear_pose(ctrl, q_carry, it.name, room=True):
        # folded onto itself: hold it a bit further out, higher or to the side instead
        fwd = p_now[:2] - d.xpos[m.body("base_link").id][:2]
        fwd = np.r_[fwd / np.linalg.norm(fwd), 0]
        for room, (out, up, left) in itertools.product((True, False), sorted(
                itertools.product((-0.1, 0, 0.1, 0.2), (0, 0.1), (0, 0.1, -0.1, 0.2, -0.2)), key=lambda o: sum(map(abs, o)))):
            q, err = ctrl.ik_pose(SIDE, carry[0] + out * fwd + up * Z + left * np.cross(Z, fwd), carry[1])
            if err < 0.02 and _clear_pose(ctrl, q, it.name, room):
                q_carry = q
                break
        else:
            # or as it will be above the rack, which is known to fit, with the lift anywhere
            for lift in (1.15, 1.05, 0.95, plan2.qs[0][0]):
                q = np.r_[lift, plan2.qs[0][1:]]
                if _clear_pose(ctrl, q, it.name):
                    q_carry = q
                    tr.notes.append("carried with the arm as above the rack")
                    break
            else:
                tr.notes.append("arm folded onto itself while carrying")
    if together.ON and together.go(ctrl, plan2.base, chassis_blocked, SIDE, q_carry, plan2.qs[0]):
        g.look_on_arrival(ctrl, *plan2.base)
        if not g.holding(m, d, SIDE, it.name):
            tr.notes.append("dropped on the way")
        tr.stage = "place"
    else:
        _patient_move(ctrl, q_carry, 2.0, tr, exact=clear is not None)
        if not g.holding(m, d, SIDE, it.name):
            tr.notes.append("dropped while reorienting")
        g.drive_base(ctrl, *plan2.base, clear_y=clear_y(), keep_out=chassis_blocked)
        if getattr(ctrl, "path_blocked", False):
            tr.notes.append("no collision-free drive path to the rack base pose")
        if not g.holding(m, d, SIDE, it.name):
            tr.notes.append("dropped while driving")
        tr.stage = "place"
        _patient_move(ctrl, plan2.qs[0], 2.0, tr)
    if item_goal is None:
        ctrl.move_joints(SIDE, plan2.qs[1], 1.5)
    else:
        # Tighter spots: look at how the item sits in the hand now (it can turn while carried),
        # line it up above its place, then go straight down.
        now = g.grasp_transform(m, d, SIDE, it.name)
        off = np.linalg.norm(d.xpos[m.body(it.name).id] - item_goal[0][0])
        tr.notes.append(f"item {off * 100:.1f} cm off above its place, before lining it up")
        if off > FAR_OFF:  # the arm never got there, so going on would only press it against what stopped it
            tr.notes.append("too far off, not let go")
            _patient_move(ctrl, q_carry, 2.0, tr)
            tr.stage = "plan place"
            return tr
        plate = ITEM_TYPES[item_type].kind == "plate"
        if plate or item_type in ("bowl", "glass"):
            item_goal = _unspun(item_goal, rel, now)
        above, down = (g.tcp_for_item(now, *goal) for goal in item_goal)
        short = max(ctrl.ik_pose(SIDE, *goal)[1] for goal in (above, down)) > 0.01 or plate and not _same_way(ctrl, above, down)
        if short and FREE_SPOTS and not given and not groups:
            # it has turned in the hand since the base was placed: go back and stand where this can be reached
            held = now
            cands = place_candidates(env, it.name, item_type, held, regrasped=regrasped, any_turn=True, lean=True)
            got = solve_base(ctrl, [list(c) for c in cands], [it.name], stats, open_to=room, placing=True) if cands else None
            if got is not None:
                drive(ctrl, got[0].base, tr, q_carry, got[0].qs[0])
                plan2 = got[0]
                now = g.grasp_transform(m, d, SIDE, it.name)
                item_goal = [(p + R @ held[0], R @ held[1]) for p, R in cands[got[1]]]
                off = np.linalg.norm(d.xpos[m.body(it.name).id] - item_goal[0][0])
                tr.notes.append(f"stood elsewhere for how it hangs now: {off * 100:.1f} cm off")
                above, down = (g.tcp_for_item(now, *goal) for goal in item_goal)
                short = max(ctrl.ik_pose(SIDE, *goal)[1] for goal in (above, down)) > 0.01
        if plate:
            to, aside = above[0], 0.0
            ok = _steady(ctrl, to, above[1], 1.0)
            # Its lowest point has 3 mm of room on each side between the tines, and a plate held
            # 2 degrees off upright has it 5 mm to one side: line up that point, not the middle.
            for _ in range(2):
                aside = aside + lowest_x(item_type, *item_goal[0]) - lowest_x(
                    item_type, d.xpos[m.body(it.name).id], d.xmat[m.body(it.name).id].reshape(3, 3))
                ok = ok and _steady(ctrl, above[0] + aside * X, above[1], 0.4)
            for k in range(1, 5):
                to = above[0] + (down[0] - above[0]) * k / 4 + aside * X
                ok = ok and _steady(ctrl, to, down[1], 0.4) and np.linalg.norm(g.tcp_pose(m, d, SIDE)[0] - to) < 0.012
            if not ok and np.linalg.norm(d.xpos[m.body(it.name).id] - item_goal[1][0]) > MISSED_PLATE:  # else its edge rubs on a tine, just above its place
                tr.notes.append("a joint reached its limit on the way down, back up and down as planned instead")
                _steady(ctrl, above[0], above[1], 0.8)
                ctrl.move_joints(SIDE, plan2.qs[0], 1.0)
                ctrl.move_joints(SIDE, plan2.qs[1], 2.0)
        elif off < 0.02 and short:
            tr.notes.append("a joint is at its limit there, going down as planned instead")
            ctrl.move_joints(SIDE, plan2.qs[1], 2.0)
        else:
            g.move_tcp_pose(ctrl, SIDE, *above, seconds=1.0)
            for k in range(1, 5):
                to = above[0] + (down[0] - above[0]) * k / 4
                g.move_tcp_pose(ctrl, SIDE, to, down[1], seconds=0.4)
                if np.linalg.norm(g.tcp_pose(m, d, SIDE)[0] - to) > 0.012 and off < 0.02:
                    tr.notes.append("a joint reached its limit on the way down, back up and down as planned instead")
                    g.move_tcp_pose(ctrl, SIDE, *above, seconds=0.8)
                    ctrl.move_joints(SIDE, plan2.qs[0], 1.0)
                    ctrl.move_joints(SIDE, plan2.qs[1], 2.0)
                    break
        missed = lambda: float(np.linalg.norm(d.xpos[m.body(it.name).id] - item_goal[1][0]))  # noqa: E731
        small = scene.BASKET_WELLS and item_type in CUTLERY  # has to be let go above the right well
        most = MISSED_PLATE if plate else MISSED  # a plate let go beside its slot leans into the others' too
        if (ITEM_TYPES[item_type].kind == "hollow" or small or plate and FREE_SPOTS) and missed() > most:
            tr.notes.append(f"{100 * missed():.0f} cm from its place, back up and down as planned instead")
            if plate:
                _steady(ctrl, *above, 1.0)
            else:
                g.move_tcp_pose(ctrl, SIDE, *above, seconds=1.0)
            ctrl.move_joints(SIDE, plan2.qs[0], 1.5)
            ctrl.move_joints(SIDE, plan2.qs[1], 2.0)
            if missed() > most:
                tr.notes.append(f"still {100 * missed():.0f} cm from its place, not let go")
                ctrl.move_joints(SIDE, plan2.qs[0], 2.0)
                _patient_move(ctrl, q_carry, 2.0, tr)
                tr.stage = "line up" if plate else "plan place"  # a plate: there was a way, so it's worth another try
                return tr
        off = d.xpos[m.body(it.name).id] - item_goal[1][0]
        tr.notes.append(f"let go {np.round(off * 100, 1).tolist()} cm from its place")
    g.set_gripper(ctrl, SIDE, release, seconds=0.8)
    if groups and item_type == "bowl":  # a cup could be pushed over
        _step_clear(ctrl, it.name, tr)
    back = g.tcp_pose(m, d, SIDE)
    if groups and plan2 is not None:  # out the way it came in: straight back, the wrist catches the rack's front wall and the cups fall
        for k in range(1, 5):
            g.move_tcp_pose(ctrl, SIDE, back[0] + pre_height() * k / 4 * Z, back[1], seconds=0.35)
    else:
        g.move_tcp_pose(ctrl, SIDE, _way_back(ctrl, *back, release, up_first=item_type in CUTLERY), back[1], seconds=1.0)
    if FREE_SPOTS:
        _let_be(ctrl, it.name, tr)
    ctrl.run(1.5)
    res = result(env, it.name)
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


def _reach_any(ctrl, env, cands, item, tr, what, n_plan=4, from_here=True, grip=None):
    """First candidate pose list reachable from here; else re-plan the base for the first
    few candidates and drive there. Returns (index, joint targets) or None. With
    from_here=False the base is always re-planned, for the best candidate that has one.
    grip: on the way, open the fingers that wide and bring the hand above the first pose."""
    m, d = env.model, env.data
    for i, poses in enumerate(cands if from_here else ()):
        qs = _ik_here(ctrl, env, poses, item)
        if qs is not None:
            return i, qs
    st: dict = {}
    for i, poses in enumerate(cands[:n_plan]):
        plan = g.plan_base(m, d, SIDE, poses, near=poses[-1][0], ignore=[item], keep_out=chassis_blocked,
                           self_collide=True, stats=st)
        if plan is not None:
            drive(ctrl, plan.base, tr, then=None if grip is None else _higher(ctrl, plan.qs[0], item, plan.base), grip=grip, patient=False)
            return i, plan.qs
    got = solve_base(ctrl, [list(c) for c in cands[:n_plan]], [item], st)
    if got is not None:
        drive(ctrl, got[0].base, tr, then=None if grip is None else _higher(ctrl, got[0].qs[0], item, got[0].base), grip=grip, patient=False)
        return got[1], got[0].qs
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
    p = item_pose(ctrl, env, item, "pick")[0]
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


def tip_over_inside(ctrl, env, item, t, tr) -> bool:
    """Tip a standing cup onto its side with the closed fingers inside it, pushing its far
    wall just below the rim.

    Pushing the near wall from outside (tip_over) slides a mug along instead: that wall has to
    rise as the cup tips, and the fingers' friction holds it down. The far wall stands above the
    edge the cup turns about, so it moves sideways, not up.

    The cup is re-picked by its base along the way it fell. The stock arms reach along the
    counter, so it falls to the left, away from a mug's handle. The pitch arms can only reach
    away from their shoulder, so there it falls towards the wall."""
    m, d = env.model, env.data
    tr.stage = "tip over"
    b = m.body(item).id
    rb, rt, h, w = ITEM_TYPES[t].dims
    p = item_pose(ctrl, env, item, "pick")[0]
    tip = 0.025  # fingertips past the TCP
    top = p + Z * (h - INSIDE_DEPTH + tip)
    c = h - INSIDE_DEPTH / 2  # height of the push above the edge the cup turns about
    a_end = np.radians(TIP_ANGLE)
    cands = []
    ways = (90, 110, 70, 130) if ctrl.pitch_arm else (180, 150, 120)
    for deg in ways:
        v = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])
        R = g.tcp_frame(-Z, v)
        arc = [top + (rt - w - 0.012) * v]
        for a in (np.radians(20), np.radians(40), a_end):
            arc.append(arc[0] + c * (np.sin(a) * v - (1 - np.cos(a)) * Z))
        # leave the way the opening faces: straight up, the fingers catch the wall that is now
        # above them and set the cup back on its base
        out = arc[-1] + 0.08 * (np.sin(a_end) * v + np.cos(a_end) * Z)
        cands.append([(x, R) for x in (top + 0.10 * Z, top, *arc, out, out + 0.10 * Z)])
    got = _reach_any(ctrl, env, cands, item, tr, "push from inside")
    if got is None:
        return False
    if EYES is not None:
        EYES.fell_toward = np.radians(ways[got[0]])
    qs = got[1]
    g.close_gripper(ctrl, SIDE, seconds=0.4)
    ctrl.move_joints(SIDE, qs[0], 2.0)
    ctrl.move_joints(SIDE, qs[1], 1.0)
    for q in qs[2:]:
        ctrl.move_joints(SIDE, q, 0.4)
    ctrl.run(1.5)
    axis = d.xmat[b].reshape(3, 3)[:, 2]
    if abs(axis[2]) > 0.3:
        tr.notes.append(f"didn't fall onto its side when pushed from inside (axis z {axis[2]:.2f})")
        return False
    return True


INSIDE_DEPTH = 0.03  # how far the fingertips reach below the rim
TIP_ANGLE = 60  # degrees the cup is turned before the hand lifts out; it falls the rest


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
FLOP_FROM_HERE = True  # False: always re-plan the base for the flip at the edge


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
    got = _reach_any(ctrl, env, cands, item, tr, f"upside-down bowl at the {what} edge", from_here=FLOP_FROM_HERE)
    if got is None:
        return False
    qs = got[1]
    tr.notes.append(f"flip candidate {got[0]} of {len(cands)}")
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
    res = result(env, it.name)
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
    res = result(env, it.name)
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
# Hand tilt for the push, from straight down, leaning over the bowl. Straight down reaches
# the far side of a bowl up to about 25 cm back from the counter's front edge; past 50 deg
# the fingers would foul the bowl's foot.
SLIDE_TILTS = np.radians([0, 30, 50])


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
        start = c - (rt + 0.02) * u
        start[2] = sz + 0.03
        n = int(np.ceil(need / SLIDE_STEP))
        cands = []
        for tilt in SLIDE_TILTS:
            # fingers closed, side by side across the push; straight down, or leaning over
            # the bowl from the near side when its far side is out of reach that way
            R = g.tcp_frame(-np.cos(tilt) * Z - np.sin(tilt) * u, np.cross(Z, u))
            cands.append([(start + 0.10 * Z, R), (start, R)] + [(start + need * (i + 1) / n * u, R) for i in range(n)])
        got = _reach_any(ctrl, env, cands, item, tr, f"far side of the bowl to slide it to the {name}")
        if got is None:
            return False
        if got[0] and k == 0:
            tr.notes.append(f"hand leans {np.degrees(SLIDE_TILTS[got[0]]):.0f} deg over the bowl to reach its far side")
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
    g.drive_base(ctrl, *plan2.base, clear_y=clear_y(), keep_out=chassis_blocked)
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
    res = result(env, it.name)
    tr.success = res.success
    tr.stage = "done"
    b = m.body(it.name).id
    tr.notes.append(f"in the rack: axis z {d.xmat[b][8]:.2f}")
    if not res.success:
        tr.notes.append(f"check failed: in_rack={res.correct_zone} settled={res.settled} oriented={res.oriented}")
    return tr


# ----------------------------------------------------------------- two hands on one bowl
# One hand under the rim and one on the foot hold an upside-down bowl rigidly, which a
# single rim pinch can't (the bowl swings in it). The two arms then have to move as one:
# each move below is a path of bowl poses, solved for both arms pose by pose from the last
# solution (chained IK) and played back together. Moving each arm on its own joint
# interpolation, as an earlier version did, twists the bowl out of the fingers.
TILT_CHECK = np.radians(30)  # the pick must leave both wrists able to tilt the bowl this far
PLACE_TILTS = np.radians([25, 20, 30])  # set-down tilt off upside down, front rim up
APPROACH_YAWS = (0.0, 0.35, -0.35)  # right hand's approach at the rack, off straight in
L_OPEN_YAWS = np.radians([20, -20, 35, -35, 0])  # left fingers' closing direction, off front-to-back
ROLL_MARGIN = 0.2  # rad of left wrist roll kept spare at the pick
PATH_TOL = 0.002  # m: the largest IK error allowed along a two-hand path
STEP_POS, STEP_ANG = 0.015, np.radians(2.5)  # spacing of the poses along a path
SETDOWN_CLEAR = 0.002  # lowest rim point above the rack floor at set-down
R_RELEASE_OPEN = 0.03  # right gripper opening (per finger) before it slides out. At 0.02
#                        the finger under the rim stayed in contact and dragged the bowl out.
L_RELEASE_OPEN = 0.06  # left gripper fully open: the bowl is 10.7 cm wide where it is held,
#                        so at 0.05 it stayed in the fingers and was lifted back out
BASE_RINGS = (0.30, 0.38, 0.46, 0.54, 0.62)
BASE_YAWS = (0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4)
X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])


def rack_floor_top() -> float:
    """Height of a rack's floor above the rack frame origin: wire tops or the solid plate."""
    return scene.rack_floor_top()


def rot_interp(R0, R1, s):
    """Rotation a fraction s of the way from R0 to R1."""
    dR = R0.T @ R1
    ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return R0.copy()
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(ang))
    return R0 @ g.rot_about(axis, s * ang)


def densify(poses):
    """Poses [(p, R), ...] with steps of at most STEP_POS and STEP_ANG filled in between."""
    out = [poses[0]]
    for (p0, R0), (p1, R1) in zip(poses[:-1], poses[1:]):
        dR = R0.T @ R1
        ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        n = int(max(np.ceil(np.linalg.norm(p1 - p0) / STEP_POS), np.ceil(ang / STEP_ANG), 1))
        out += [(p0 + k / n * (p1 - p0), rot_interp(R0, R1, k / n)) for k in range(1, n + 1)]
    return out


def tilt_pose(pose, pivot, axis, ang):
    """A pose turned by `ang` about `axis` through `pivot`."""
    Rt = g.rot_about(axis, ang)
    return pivot + Rt @ (pose[0] - pivot), Rt @ pose[1]


def ik_chain(c2, d2, side, poses, iters=60, stop=None):
    """Solve TCP poses one after another on scratch data, each from the last solution, so
    the arm stays on one continuous branch. Returns ([q, ...], worst error)."""
    qs, worst = [], 0.0
    for p, R in poses:
        q, err = c2._ik_once(side, p, False, iters, None, R)
        d2.qpos[c2.qadr[side]] = q
        qs.append(q)
        worst = max(worst, err)
        if stop is not None and err > stop:
            break
    return qs, worst


def item_chain(m, c2, d2, rel, wps, sides, ignore, touch_last=(), stop=None, collide_every=1):
    """The hands in `sides` (grasp transforms rel[side]) along item poses `wps`, by chained
    IK on scratch data. Returns ([{side: q}, ...], worst error, first clash or None); with
    `stop` set it gives up at the first error above it or the first clash."""
    qpath, worst, hit = [], 0.0, None
    for i, (p, R) in enumerate(wps):
        step = {}
        for s_ in sides:
            tp, tR = g.tcp_for_item(rel[s_], p, R)
            q, err = c2._ik_once(s_, tp, False, 60, None, tR)
            d2.qpos[c2.qadr[s_]] = q
            step[s_] = q
            worst = max(worst, err)
        qpath.append(step)
        if stop is not None and worst > stop:
            return qpath, worst, hit
        last = i == len(wps) - 1
        if hit is None and (last or i % collide_every == 0):
            mujoco.mj_forward(m, d2)
            hits = g.robot_collisions(m, d2, ignore, touch_ok=touch_last if last else (), self_collide=True)
            if hits:
                hit = (i, len(wps), hits[:3])
                if stop is not None:
                    return qpath, worst, hit
    return qpath, worst, hit


def follow(ctrl, qpath, seconds):
    """Play a joint path [{side: q}, ...] with a smooth start and stop, all arms together,
    as far as no arm comes too close to the rest of the robot.
    The path is in joint positions; the offset between each arm's commanded and actual
    position at the start (sag under load) is kept."""
    m, d = ctrl.m, ctrl.d
    sides = list(qpath[0])
    qpath = qpath[:min(g.own_way(m, d, s_, [q[s_] for q in qpath]) for s_ in sides)]
    if not qpath:
        return
    c0 = {s_: np.array([d.ctrl[a] for a in ctrl.aids[s_]]) for s_ in sides}
    off = {s_: c0[s_] - d.qpos[ctrl.qadr[s_]] for s_ in sides}
    pts = [{s_: d.qpos[ctrl.qadr[s_]].copy() for s_ in sides}] + list(qpath)
    n = max(1, int(seconds / m.opt.timestep))
    for i in range(n):
        f = (0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)) * (len(pts) - 1)
        k = min(int(f), len(pts) - 2)
        a = f - k
        for s_ in sides:
            for aid, v in zip(ctrl.aids[s_], (1 - a) * pts[k][s_] + a * pts[k + 1][s_] + off[s_]):
                d.ctrl[aid] = v
        ctrl.step()


def base_candidates(near):
    """Free base poses on rings around a point, facing it or turned a little away."""
    for r in BASE_RINGS:
        for k in range(24):
            a = 2 * np.pi * k / 24
            bx, by = near[:2] + r * np.array([np.cos(a), np.sin(a)])
            facing = np.arctan2(near[1] - by, near[0] - bx)
            for off in BASE_YAWS:
                if not chassis_blocked(bx, by, facing + off):
                    yield bx, by, facing + off


def _bump(stats, key):
    stats[key] = stats.get(key, 0) + 1


def _why(stats) -> str:
    """Planner rejection counts as text, most common first."""
    return ", ".join(f"{k} {v}" for k, v in sorted(stats.items(), key=lambda kv: -kv[1])) or "no free base pose"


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
        ctrl.step()


def bowl_two_hands(ctrl, env, it, tr) -> Trial:
    """With the bowl upside down and its rim overhanging the counter edge (flop_bowl_edge
    or slide_to_gap): the right hand takes it under the overhanging rim and the left hand
    clamps the foot from above, so it can't pivot in the rim pinch. Both carry it to the
    rack and set it down tilted, front rim up; the right hand lets go and slides out under
    the raised rim, then the left lowers the bowl flat, lets go and backs away."""
    rel = two_hand_pick(ctrl, env, it, tr)
    if rel is None:
        return tr
    return two_hand_place(ctrl, env, it, tr, rel)


def _plan_two_hand_pick(m, d, name, c, r_grasp, l_grasp, stats):
    """Base pose and joint targets {side: [pre, grasp]} for both hands on the bowl."""
    d2 = mujoco.MjData(m)
    c2 = Controller(m, d2)
    touch = g.FINGERS["r"] + g.FINGERS["l"]
    lo, hi = m.jnt_range[c2.jids["l"], 0], m.jnt_range[c2.jids["l"], 1]
    r_tilt = tilt_pose(r_grasp, c, X, -TILT_CHECK)
    l_tilt = tilt_pose(l_grasp, c, X, -TILT_CHECK)
    for bx, by, yaw in base_candidates(c):
        d2.qpos[:] = d.qpos
        g._set_base(m, d2, bx, by, yaw)
        d2.qpos[c2.qadr["r"][0]] = d2.qpos[c2.qadr["l"][0]] = 1.0
        mujoco.mj_forward(m, d2)
        if g.robot_collisions(m, d2, [name]):
            _bump(stats, "base collides")
            continue
        # right hand: reach the rim, and be able to pitch down with the bowl later
        q_r, err = c2.ik_pose("r", *r_grasp, iters=150)
        if err > PATH_TOL:
            _bump(stats, "right can't reach the rim")
            continue
        d2.qpos[c2.qadr["r"]] = q_r
        _, worst = ik_chain(c2, d2, "r", densify([r_grasp, r_tilt])[1:], stop=PATH_TOL)
        if worst > PATH_TOL:
            _bump(stats, "right can't tilt")
            continue
        d2.qpos[c2.qadr["r"]] = q_r
        q_r_pre, err = c2._ik_once("r", r_grasp[0] - 0.10 * r_grasp[1][:, 2], False, 100, None, r_grasp[1])
        if err > PATH_TOL:
            _bump(stats, "right can't reach its approach")
            continue
        # Left hand: pointing straight down at the foot is the wrist's pitch limit, and
        # from there it can only tilt one way. Which way depends on which of its two wrist
        # solutions it is in (yaw and roll each half a turn apart). So solve the pose for
        # the tilted bowl first and come back to level from there: the hand then holds the
        # level bowl in the solution that can tilt its front rim up at the rack.
        q_lt, err = c2.ik_pose("l", *l_tilt, iters=200)
        if err > PATH_TOL:
            _bump(stats, "left can't reach the tilted foot")
            continue
        d2.qpos[c2.qadr["l"]] = q_lt
        qs, worst = ik_chain(c2, d2, "l", densify([l_tilt, l_grasp])[1:], stop=PATH_TOL)
        if worst > PATH_TOL:
            _bump(stats, "left can't come level")
            continue
        q_l = qs[-1]
        if min(q_l[5] - lo[5], hi[5] - q_l[5], q_lt[5] - lo[5], hi[5] - q_lt[5]) < ROLL_MARGIN:
            _bump(stats, "left wrist roll at its limit")
            continue
        q_l_pre = q_l.copy()
        q_l_pre[0] += 0.12
        if q_l_pre[0] > hi[0]:
            _bump(stats, "left lift out of range")
            continue
        ok = True
        for i, (qr, ql) in enumerate(((q_r_pre, q_l_pre), (q_r, q_l))):
            d2.qpos[c2.qadr["r"]] = qr
            d2.qpos[c2.qadr["l"]] = ql
            mujoco.mj_forward(m, d2)
            if g.robot_collisions(m, d2, [name], touch_ok=touch if i == 1 else (), self_collide=True):
                ok = False
                _bump(stats, "arms collide")
                break
        if ok:
            return (bx, by, yaw), {"r": [q_r_pre, q_r], "l": [q_l_pre, q_l]}
    return None


def two_hand_pick(ctrl, env, it, tr):
    """Pick an upside-down bowl whose rim overhangs the counter's front edge with both
    hands (see bowl_two_hands). Returns {side: grasp transform} or None."""
    m, d = env.model, env.data
    b = m.body(it.name).id
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    c = d.xpos[b].copy()  # foot centre, on top
    rim_front_y = c[1] - rt
    # right hand: level, from the robot's side, the lower finger under the overhanging rim
    r_pos = np.array([c[0], min(rim_front_y + UNDER_RIM_DEPTH, -0.012), scene.COUNTER_Z + 0.02])
    r_grasp = (r_pos, g.tcp_frame(Y, Z))
    # Left fingers close (nearly) front to back: the bowl would swing about the rim pinch,
    # which moves the foot front to back, so the fingers block that directly rather than
    # by friction. (Closing side to side, the foot slipped out during the drive.) A few
    # degrees off keeps the wrist roll away from its limit.
    l_pos = c - FOOT_GRIP_DEPTH * Z
    tr.stage = "plan two-hand pick"
    plan, why = None, []
    for phi in L_OPEN_YAWS:
        stats = {}
        l_grasp = (l_pos, g.tcp_frame(-Z, g.rot_about(Z, phi) @ Y))
        plan = _plan_two_hand_pick(m, d, it.name, c, r_grasp, l_grasp, stats)
        if plan is not None:
            tr.notes.append(f"left fingers close {np.degrees(phi):.0f} deg off front-to-back")
            break
        why.append(_why(stats))
    if plan is None:
        tr.notes.append(f"no base pose lets both hands reach the bowl at the counter edge ({why[0]})")
        return None
    base, qs = plan
    g.drive_base(ctrl, *base, clear_y=clear_y(), keep_out=chassis_blocked)
    tr.stage = "two-hand pick"
    g.set_gripper(ctrl, "l", L_RELEASE_OPEN)
    g.set_gripper(ctrl, "r", 0.025)
    move_both(ctrl, {"r": qs["r"][0], "l": qs["l"][0]}, 2.0)
    move_both(ctrl, {"r": qs["r"][1], "l": qs["l"][1]}, 1.2)
    g.close_gripper(ctrl, "r")
    g.close_gripper(ctrl, "l")
    # straight up on the two lift joints together
    up = {}
    for s_ in "rl":
        up[s_] = np.array([d.ctrl[a] for a in ctrl.aids[s_]])
        up[s_][0] += 0.12
    move_both(ctrl, up, 1.5)
    ctrl.run(0.5)
    hold = {s_: g.holding(m, d, s_, it.name) for s_ in "rl"}
    if not (hold["r"] and hold["l"]) or d.xpos[b][2] < scene.COUNTER_Z + 0.10:
        tr.notes.append(f"lost the bowl lifting it with both hands (holding {hold})")
        return None
    tr.grasped = True
    tr.notes.append(f"lifted with both hands; bowl axis z {d.xmat[b][8]:.2f}")
    return {s_: g.grasp_transform(m, d, s_, it.name) for s_ in "rl"}


def _carried_pose(m, d2, rel):
    """Bowl pose implied by the right hand, and the right hand's approach direction."""
    tp, tR = g.tcp_pose(m, d2, "r")
    rp, rR = rel["r"]
    return tp + tR @ rp, tR @ rR, tR[:, 2]


def _rack_bowl_poses(env, it, slot_x, approach_yaw, tilt, p0, R0, a_now):
    """Bowl poses for setting it down in the rack: above, pre, final (tilted, front rim
    up) and flat. The bowl is turned so the right hand's approach points into the rack."""
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    tgt = env.layout.rack_targets[it.name]
    o, Rr = env.frame_pose("upper_rack")
    a_dir = Rr @ g.rot_about(Z, approach_yaw) @ Y
    psi = np.arctan2(a_dir[1], a_dir[0]) - np.arctan2(a_now[1], a_now[0])
    R_yawed = g.rot_about(Z, psi) @ R0
    # The bowl creeps in the fingers during the carry and ends up front rim up by some
    # 10 deg already: measure that, and aim for `tilt` in all rather than on top of it.
    n = np.cross(a_dir, Z)
    zb = R_yawed[:, 2]
    sag = np.arctan2(-(zb @ a_dir), -(zb @ Z))
    R_level = g.rot_about(n, sag) @ R_yawed
    R_tilt = g.rot_about(n, -tilt) @ R_level
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)]
    rim_c = o + Rr @ np.array([slot_x, tgt.pos[1], 0.0])

    def origin(R, clear):  # rim centre over the slot, lowest rim point `clear` above the floor
        p = rim_c - R @ np.array([0, 0, h])
        p[2] = o[2] + rack_floor_top() + clear - (rim @ R.T)[:, 2].min()
        return p

    p_final = origin(R_tilt, SETDOWN_CLEAR)
    p_pre = p_final + pre_height() * Z
    p_above = np.array([p_pre[0], p_pre[1], max(p0[2], p_pre[2])])
    return dict(above=(p_above, R_tilt), pre=(p_pre, R_tilt), final=(p_final, R_tilt),
                flat=(origin(R_level, 0.004), R_level))


def _plan_two_hand_place(env, it, rel, stats):
    """Rack slot, approach, tilt and base pose with a clash-free two-hand path to set-down."""
    m, d = env.model, env.data
    d2 = mujoco.MjData(m)
    c2 = Controller(m, d2)
    touch = g.FINGERS["r"] + g.FINGERS["l"]
    tgt = env.layout.rack_targets[it.name]
    o, Rr = env.frame_pose("upper_rack")
    slots = [float(tgt.pos[0])] + [x for x in (0.0, 0.18, -0.18) if abs(x - tgt.pos[0]) > 1e-6]
    for slot_x in slots:
        near = o + Rr @ np.array([slot_x, tgt.pos[1], 0.0])
        for ayaw in APPROACH_YAWS:
            for tilt in PLACE_TILTS:
                for base in base_candidates(near):
                    d2.qpos[:] = d.qpos
                    g._set_base(m, d2, *base)
                    mujoco.mj_forward(m, d2)
                    if g.robot_collisions(m, d2, [it.name]):
                        _bump(stats, "base collides")
                        continue
                    p0, R0, a_now = _carried_pose(m, d2, rel)
                    T = _rack_bowl_poses(env, it, slot_x, ayaw, tilt, p0, R0, a_now)
                    wps = densify([(p0, R0), T["above"], T["pre"], T["final"]])
                    qpath, worst, hit = item_chain(m, c2, d2, rel, wps, "rl", [it.name], touch,
                                                   stop=PATH_TOL, collide_every=3)
                    if worst > PATH_TOL:
                        _bump(stats, "an arm can't follow the path")
                        continue
                    if hit is not None:
                        _bump(stats, "arms collide on the path")
                        continue
                    return dict(base=base, slot_x=slot_x, ayaw=ayaw, tilt=tilt)
    return None


def two_hand_place(ctrl, env, it, tr, rel) -> Trial:
    """Carry a bowl held by both hands (two_hand_pick) to the rack and set it down tilted,
    front rim up, both hands following one path of bowl poses. Then the right hand opens
    and slides out under the raised rim, the left lowers the bowl flat as far as its wrist
    allows, opens fully and backs away. Passes only if the bowl ends upside down in the
    rack, resting on it, with no finger touching it."""
    m, d = env.model, env.data
    b = m.body(it.name).id
    touch = g.FINGERS["r"] + g.FINGERS["l"]
    tr.stage = "plan two-hand place"
    stats = {}
    pl = _plan_two_hand_place(env, it, rel, stats)
    if pl is None:
        tr.notes.append(f"no base pose lets both hands put the bowl in the rack ({_why(stats)})")
        return tr
    tr.stage = "two-hand carry"
    g.drive_base(ctrl, *pl["base"], clear_y=clear_y(), keep_out=chassis_blocked, accel=TWO_HAND_ACCEL, yaw_accel=0.6)
    hold = {s_: g.holding(m, d, s_, it.name) for s_ in "rl"}
    tr.notes.append(f"after the drive: bowl axis z {d.xmat[b][8]:.2f}; holding {hold}")
    if getattr(ctrl, "path_blocked", False):
        tr.notes.append("no collision-free drive path to the rack base pose")
    # the bowl creeps in the fingers during the drive: measure how it is held now
    rel = {s_: g.grasp_transform(m, d, s_, it.name) for s_ in "rl"}
    tr.stage = "two-hand place"
    d2 = mujoco.MjData(m)
    c2 = Controller(m, d2)
    d2.qpos[:] = d.qpos
    mujoco.mj_forward(m, d2)
    p0, R0, a_now = _carried_pose(m, d2, rel)
    T = _rack_bowl_poses(env, it, pl["slot_x"], pl["ayaw"], pl["tilt"], p0, R0, a_now)
    wps = densify([(p0, R0), T["above"], T["pre"], T["final"]])
    qpath, worst, hit = item_chain(m, c2, d2, rel, wps, "rl", [it.name], touch)
    tr.notes.append(f"two-hand path to the rack: {len(wps)} steps, worst IK error {worst * 1000:.1f} mm, "
                    f"tilt {np.degrees(pl['tilt']):.0f} deg" + (f", clash {hit}" if hit else ""))
    follow(ctrl, qpath[1:], 6.0)
    ctrl.run(0.3)
    hold = {s_: g.holding(m, d, s_, it.name) for s_ in "rl"}
    tr.notes.append(f"set down {np.linalg.norm(d.xpos[b] - T['final'][0]) * 1000:.0f} mm from plan; holding {hold}")

    # right hand: open a little and slide straight back out under the raised rim
    g.set_gripper(ctrl, "r", R_RELEASE_OPEN, seconds=0.6)
    d2.qpos[:] = d.qpos
    p, R = g.tcp_pose(m, d, "r")
    back = densify([(p, R), (p - 0.10 * R[:, 2], R), (p - 0.10 * R[:, 2] + 0.10 * Z, R)])
    qs, worst = ik_chain(c2, d2, "r", back[1:])
    follow(ctrl, [{"r": q} for q in qs], 2.0)
    tr.notes.append(f"right hand out; bowl axis z {d.xmat[b][8]:.2f}; left holding {g.holding(m, d, 'l', it.name)}")
    # left hand: lower the front rim until the bowl lies flat, as far as the wrist can
    # follow (the bowl has sagged in the fingers, so flat can be past the wrist's pitch
    # limit; the bowl drops the last few degrees when let go)
    rel_l = {"l": g.grasp_transform(m, d, "l", it.name)}
    d2.qpos[:] = d.qpos
    wps = densify([(d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()), T["flat"]])
    qpath, worst, hit = item_chain(m, c2, d2, rel_l, wps, "l", [it.name], touch, stop=PATH_TOL)
    done = len(qpath) - 1 if worst > PATH_TOL else len(qpath)
    if done > 1:
        follow(ctrl, qpath[1:done], 1.5)
    ctrl.run(0.3)
    # left hand: open fully and back away along its own axis
    g.set_gripper(ctrl, "l", L_RELEASE_OPEN, seconds=0.8)
    d2.qpos[:] = d.qpos
    p, R = g.tcp_pose(m, d, "l")
    qs, worst = ik_chain(c2, d2, "l", densify([(p, R), (p - 0.10 * R[:, 2], R)])[1:])
    follow(ctrl, [{"l": q} for q in qs], 1.2)
    ctrl.run(1.5)

    res = result(env, it.name)
    touching = any(any(g.finger_contacts(m, d, s_, it.name)) for s_ in "rl")
    rack = g.subtree(m, "upper_rack")
    on_rack = any((m.geom_bodyid[c.geom1] == b and m.geom_bodyid[c.geom2] in rack)
                  or (m.geom_bodyid[c.geom2] == b and m.geom_bodyid[c.geom1] in rack) for c in d.contact[: d.ncon])
    tr.success = bool(res.success and not touching and on_rack)
    tr.stage = "done"
    o, Rr = env.frame_pose("upper_rack")
    tr.notes.append(f"in the rack: axis z {d.xmat[b][8]:.2f}, rack-frame pos {np.round(Rr.T @ (d.xpos[b] - o), 3)}, "
                    f"a hand still touching: {touching}, resting on the rack: {on_rack}")
    if not res.success:
        tr.notes.append(f"check failed: in_rack={res.correct_zone} settled={res.settled} oriented={res.oriented}")
    return tr


FLIP_TURNS = np.radians([180, 165, 150])  # how far the bowl is turned over at the edge
# where along the counter edge: "bowl" = where it was picked (STAGE if that is in front of
# the sink), anything else = always STAGE
HELD_FLIP_X = "bowl"
# How far the right hand drops before backing away. The bowl settles flat once it is let
# go, so the inside fingertip has to end well below the counter top to pass under the rim.
HELD_FLIP_DROP = 0.10
HELD_FLIP_CLAMP = True  # False: the same flip without the left hand (to see what it adds)
HELD_FLIP_LAY_FLAT = True  # False: let go of the bowl as it hangs (to see what laying flat adds)
# How far down the foot the left hand holds during the turn-over. It only has to keep the
# bowl down while the right hand's fingers leave, and it must be able to let go again:
# FOOT_GRIP_DEPTH (3 cm, used for carrying) puts the fingertips 4.5 cm down, where a bowl
# lying flat is 12.5 cm wide, so the fully open 12 cm hand sits wedged on the cone and
# takes the bowl along when it lifts. At 1.8 cm the open fingers clear it by 4 mm a side.
HELD_FLIP_GRIP_DEPTH = 0.018
LAY_FLAT_ENOUGH = 10.0  # degrees off level at which the bowl counts as lying flat
LAY_FLAT_OK = 15.0  # degrees: flatter than this, the bowl is slid to its place while still held
FINGERTIP_PAST_TCP = 0.015  # m the fingertips reach beyond the TCP


def _flip_candidates(rel, R_now, x, edge_y, top_z, overhang):
    """Set-down poses for turning a rim-pinched bowl over at an edge: (bowl position, bowl
    rotation, right-hand TCP poses [above and behind, just above, down])."""
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rim = np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)]
    up_R = g.rot_about(np.cross(R_now[:, 2], Z), np.arccos(np.clip(R_now[2, 2], -1, 1))) @ R_now  # level
    out = []
    for th in FLIP_TURNS:
        for k in ([0, 1.0, 0], [0, -1.0, 0]):  # about y: the robot-side pinch stays on the robot side
            Rn = g.rot_about(k, th) @ up_R
            low = (rim @ Rn.T)[:, 2].min()
            tp0, tR = g.tcp_for_item(rel, np.zeros(3), Rn)
            pos = np.array([x, edge_y - overhang - tp0[1], top_z + 0.006 - low])
            if pos[1] < edge_y + 0.01:  # the pinch must be on the robot's side of the bowl
                continue
            tp, tR = g.tcp_for_item(rel, pos, Rn)
            out.append((pos, Rn, [(tp + 0.10 * Z - 0.06 * Y, tR), (tp + 0.03 * Z, tR), (tp, tR)]))
    return out


def _foot_clamp(pos, phi, depth=None):
    """Left-hand poses (above, on) for clamping the foot of a bowl lying opening-down with
    its foot centre at `pos`: straight down, fingers closing front to back (turned phi
    about the vertical), `depth` down the foot. The bowl may be up to 30 degrees
    short of fully turned over: it is turned about the front-to-back axis, which leaves
    the foot's front and back faces where the fingers expect them. (Lining the hand up
    with a tilted bowl's own axis is outside the left wrist's range.)"""
    R = g.tcp_frame(-Z, g.rot_about(Z, phi) @ Y)
    on = pos - (HELD_FLIP_GRIP_DEPTH if depth is None else depth) * Z
    return (on + 0.10 * Z, R), (on, R)


def _plan_flip_held(m, d, name, cands, stats):
    """Base pose and joint targets for turning the bowl over at the edge with the right
    hand while the left can reach its foot: (candidate index, base, right [3], left [2])."""
    d2 = mujoco.MjData(m)
    c2 = Controller(m, d2)
    touch = g.FINGERS["r"] + g.FINGERS["l"]
    for i, (pos, Rn, r_poses) in enumerate(cands):
        for bx, by, yaw in base_candidates(pos):
            d2.qpos[:] = d.qpos
            g._set_base(m, d2, bx, by, yaw)
            mujoco.mj_forward(m, d2)
            if g.robot_collisions(m, d2, [name]):
                _bump(stats, "base collides")
                continue
            q0, err = c2.ik_pose("r", *r_poses[0], iters=150)
            if err > PATH_TOL:
                _bump(stats, "right can't reach above the edge")
                continue
            d2.qpos[c2.qadr["r"]] = q0
            qs_r, worst = ik_chain(c2, d2, "r", r_poses[1:], iters=100, stop=PATH_TOL)
            if worst > PATH_TOL:
                _bump(stats, "right can't reach the set-down")
                continue
            qs_r = [q0] + qs_r
            clash = False
            for q in qs_r:
                d2.qpos[c2.qadr["r"]] = q
                mujoco.mj_forward(m, d2)
                if g.robot_collisions(m, d2, [name], touch_ok=touch, self_collide=True):
                    clash = True
                    break
            if clash:
                _bump(stats, "right arm collides with itself or the counter")
                continue
            ok = False
            for phi in L_OPEN_YAWS:
                l_pre, l_on = _foot_clamp(pos, phi)
                d2.qpos[c2.qadr["l"]] = d.qpos[c2.qadr["l"]]
                q_l, err = c2.ik_pose("l", *l_on, iters=200)
                if err > PATH_TOL:
                    _bump(stats, "left can't reach the foot")
                    continue
                d2.qpos[c2.qadr["l"]] = q_l
                q_lp, err = c2._ik_once("l", *l_pre[:1], False, 100, None, l_pre[1])
                if err > PATH_TOL:
                    _bump(stats, "left can't reach above the foot")
                    continue
                clash = False
                for q in (q_lp, q_l):
                    d2.qpos[c2.qadr["l"]] = q
                    mujoco.mj_forward(m, d2)
                    if g.robot_collisions(m, d2, [name], touch_ok=touch, self_collide=True):
                        clash = True
                        break
                if clash:
                    _bump(stats, "arms collide")
                    continue
                ok = True
                break
            if ok:
                return i, (bx, by, yaw), qs_r, [q_lp, q_l], phi
    return None


def _lay_flat(ctrl, env, b, top_z) -> tuple:
    """Lay a bowl flat that hangs tilted in the right hand's rim pinch with its lowest rim
    point just above the counter. The hand keeps its orientation and moves along the arc
    about that lowest point, so the bowl turns in the pinch without being pressed into the
    counter or slid along it. Measured and repeated up to 3 times, since the bowl doesn't
    follow the arc exactly. Returns the tilt in degrees (before, after) and a note.

    Why: set down tilted, the pinched side of the rim stays up to 5 cm above the counter.
    When the hand then opens and drops, the bowl falls after it, the inside fingertip
    doesn't clear the rim, and backing away drags the bowl off the edge even with the left
    hand on its foot (1 of 32 varied starts; the bowl had hung 40 degrees)."""
    m, d = env.model, env.data
    rb, rt, h, w = ITEM_TYPES["bowl"].dims

    def tilt_now():
        return float(np.arccos(np.clip(-d.xmat[b][8], -1, 1)))

    t0 = tilt_now()
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    passes, why = 0, ""
    while tilt_now() > np.radians(LAY_FLAT_ENOUGH) and passes < 3:
        passes += 1
        t = tilt_now()
        Rb = d.xmat[b].reshape(3, 3).copy()
        k = np.cross(Rb[:, 2], -Z)  # turning about k by the tilt brings the bowl's opening straight down
        k /= np.linalg.norm(k)
        rim = d.xpos[b] + np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)] @ Rb.T
        pivot = rim[rim[:, 2].argmin()].copy()
        rest = np.array([pivot[0], pivot[1], top_z + 0.002])
        tp, tR = g.tcp_pose(m, d, SIDE)
        v = tp - pivot
        for s_ in np.linspace(0, 1, max(2, int(np.ceil(np.degrees(t) / 10))) + 1)[1:]:
            q, err = ctrl.ik_pose(SIDE, rest + g.rot_about(k, s_ * t) @ v, tR)
            if err >= 0.005:
                why = f"; out of reach {s_:.0%} of the way through pass {passes} ({err * 1000:.0f} mm)"
                break
            ctrl.move_joints(SIDE, q, 0.5)
        ctrl.run(0.3)
        if why:
            break
    return np.degrees(t0), np.degrees(tilt_now()), f"{passes} pass{'es' if passes != 1 else ''}{why}"


def flop_bowl_edge_held(ctrl, env, item, rel, tr, overhang=OVERHANG, edge_y=0.0, top_z=None) -> bool:
    """Turn a rim-pinched bowl upside down at the counter's front edge, like flop_bowl_edge,
    but with the left hand clamping the bowl's foot before the right hand lets go. On its
    own, the right hand's inside finger drags the bowl off the counter as it leaves
    whenever the set-down is a little off (13 of 16 varied starts). The base pose is
    chosen so that both hands reach.

    Steps: turn the hand over above the edge; measure how the bowl now hangs in the pinch
    (15 to 45 degrees off) and bring its lowest rim point down to the counter; lay it flat
    (_lay_flat) and slide it to its place; left hand onto the foot; right hand opens, drops
    and backs away; left hand opens, nudges the bowl in if needed, and lifts away."""
    m, d = env.model, env.data
    tr.stage = "flop at counter edge, left hand holding"
    b = m.body(item).id
    top_z = scene.COUNTER_Z if top_z is None else top_z
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    x = float(d.xpos[b][0])
    if HELD_FLIP_X != "bowl" or (SINK and scene.SINK_X[0] - rt < x < scene.SINK_X[1] + rt):
        x = STAGE[0]  # in front of the sink the counter is only a 10 cm strip
    cands = _flip_candidates(rel, d.xmat[b].reshape(3, 3).copy(), x, edge_y, top_z, overhang)
    stats: dict = {}
    plan = _plan_flip_held(m, d, item, cands[:4], stats) if cands else None
    if plan is None:
        tr.notes.append(f"no base pose lets the right hand turn the bowl over at the edge with the left on its foot ({_why(stats)})")
        return False
    i, base, qs_r, qs_l, phi = plan
    tr.notes.append(f"flip candidate {i} of {len(cands)} ({np.degrees(FLIP_TURNS[i // 2]):.0f} deg)")
    g.drive_base(ctrl, *base, clear_y=clear_y(), keep_out=chassis_blocked)
    ctrl.move_joints(SIDE, qs_r[0], 2.0)
    ctrl.run(0.4)
    # The bowl turns in the rim pinch while the hand turns over (15 to 45 degrees in
    # tests), so it now hangs lower and further out than the plan assumed, and the planned
    # set-down would press it into the counter and push the arm off its path. Finish from
    # where the bowl actually is: keep the hand's orientation, bring the bowl's centre to
    # its place behind the edge and its lowest rim point to just above the counter.
    Rb = d.xmat[b].reshape(3, 3)
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    low = float((d.xpos[b] + np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)] @ Rb.T)[:, 2].min())
    tilt = float(np.degrees(np.arccos(np.clip(-Rb[2, 2], -1, 1))))
    shift = np.array([0.0, edge_y + rt - SLIDE_OVERHANG - d.xpos[b][1], top_z + 0.006 - low])
    tp, tR = g.tcp_pose(m, d, SIDE)
    done = False
    q1, e1 = ctrl.ik_pose(SIDE, tp + shift + 0.03 * Z, tR)
    if e1 < 0.005:
        ctrl.move_joints(SIDE, q1, 1.0)
        q2, e2 = ctrl.ik_pose(SIDE, tp + shift, tR)
        if e2 < 0.005:
            ctrl.move_joints(SIDE, q2, 1.0)
            done = True
    if not done:  # out of reach from here: fall back on the planned set-down
        ctrl.move_joints(SIDE, qs_r[1], 1.0)
        ctrl.move_joints(SIDE, qs_r[2], 1.0)
    ctrl.run(0.3)
    tr.notes.append(f"bowl hung {tilt:.0f} deg off upside down above the edge; set-down "
                    f"{'corrected by ' + str(np.round(shift * 100, 1)) + ' cm' if done else 'as planned (correction out of reach)'}")
    if HELD_FLIP_LAY_FLAT:
        was, now, how = _lay_flat(ctrl, env, b, top_z)
        # Laying it flat moves the bowl's centre (it turns about its lowest rim point), so
        # put it in its place now, while the right hand still has it: slide it along the
        # counter until the rim is SLIDE_OVERHANG past the edge.
        dy = edge_y + rt - SLIDE_OVERHANG - float(d.xpos[b][1])
        slid = 0.0
        if abs(dy) > 0.004 and now < LAY_FLAT_OK:
            tp, tR = g.tcp_pose(m, d, SIDE)
            q, err = ctrl.ik_pose(SIDE, tp + dy * Y, tR)
            if err < 0.005:
                y0 = float(d.xpos[b][1])
                ctrl.move_joints(SIDE, q, 0.8)
                ctrl.run(0.2)
                slid = float(d.xpos[b][1]) - y0
        tr.notes.append(f"laid flat with the right hand still holding: {was:.0f} deg off before, {now:.0f} after ({how}); "
                        f"then slid {slid * 100:.1f} cm of the {dy * 100:.1f} cm to its place")
    off = d.xpos[b] - np.array([cands[i][0][0], edge_y + rt - SLIDE_OVERHANG, top_z + h])
    held = None
    if HELD_FLIP_CLAMP:
        # Left hand onto the foot, where the foot actually is.
        g.set_gripper(ctrl, "l", L_RELEASE_OPEN)
        ctrl.move_joints("l", qs_l[0], 2.0)
        l_pre, l_on = _foot_clamp(d.xpos[b].copy(), phi)
        q_on, err = ctrl.ik_pose("l", *l_on)
        if err >= 0.005:
            tr.notes.append(f"left hand can't reach the foot where it is ({err * 1000:.0f} mm off): using the planned spot")
        ctrl.move_joints("l", q_on if err < 0.005 else qs_l[1], 1.2)
        g.close_gripper(ctrl, "l")
        held = g.finger_contacts(m, d, "l", item)
    # Right hand lets go and leaves downward, past the counter's edge, then back. The
    # left hand's squeeze on the cone-shaped bowl presses it onto the counter meanwhile.
    g.set_gripper(ctrl, SIDE, 0.035, seconds=0.5)
    back = g.tcp_pose(m, d, SIDE)
    p1 = back[0] - HELD_FLIP_DROP * Z
    g.move_tcp_pose(ctrl, SIDE, p1, back[1], seconds=1.0)
    g.move_tcp_pose(ctrl, SIDE, p1 - 0.08 * Y, back[1], seconds=1.0)
    ctrl.run(0.3)
    y_left = float(d.xpos[b][1])
    y_slid = y_left
    if HELD_FLIP_CLAMP:
        # Now move the bowl to where the two-hand pick wants it: rim SLIDE_OVERHANG past
        # the edge, centre well on the counter. Squeezed, the bowl is pressed down too hard
        # to slide, so open the hand first: its fingers stay either side of the foot, which
        # keeps the bowl from tipping off the edge, and the finger on the robot's side
        # pushes it in.
        g.set_gripper(ctrl, "l", L_RELEASE_OPEN)
        dy = edge_y + rt - SLIDE_OVERHANG - float(d.xpos[b][1])
        if dy > 0.004:
            tp, tR = g.tcp_pose(m, d, "l")
            width = 2 * (rb + (rt - rb) * (HELD_FLIP_GRIP_DEPTH + FINGERTIP_PAST_TCP) / h)  # the bowl at the fingertips
            play = max(0.0, L_RELEASE_OPEN - width / 2)
            g.move_tcp_pose(ctrl, "l", tp + (dy + play) * Y, tR, seconds=1.0)
            ctrl.run(0.2)
        y_slid = float(d.xpos[b][1])
        tp, tR = g.tcp_pose(m, d, "l")
        g.move_tcp_pose(ctrl, "l", tp + 0.10 * Z, tR, seconds=1.2)
    ctrl.run(1.0)
    axis_z = d.xmat[b][8]
    tr.notes.append(f"set-down ended {np.round(off * 100, 1)} cm from its target; left fingers on the foot (front, back): {held}; "
                    f"centre y {y_left:.3f} after the right hand left, {y_slid:.3f} after the left pushed it in; "
                    f"after the flip: axis z {axis_z:.2f}, centre y {d.xpos[b][1]:.3f}")
    return axis_z < -0.8 and d.xpos[b][1] > edge_y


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


# ------------------------------------------- one hand that opens wider than the bowl
ROLL_AT_Y = 0.04  # bowl centre this far in from the counter edge for the pick
BOWL_AT_Y = 0.03  # the same for a bowl found by camera. From 0.04 on, the hand often met the counter on its way in and missed the
# bowl, when the robot had the counter 5 mm too low
DRAG_LAG = {"cup": 0.008, "bowl": 0.0}  # m: pulled along by its rim a cup tips, and its foot trails this far behind. Bowls
# trailed by 6 to 22 mm with an earlier grip; with the wide flat pads, pulls end -1 to +4 mm from where the robot has them without any
PAD = (0.030, 0.020, 0.015)  # m the finger pads reach behind and past the TCP, and to each side
ROLL_BACK = 0.012  # m the TCP stays short of the bowl's centre: the palm is only 5.5 cm behind it
_PROFILES: dict = {}


def bowl_width(depth):
    """Outside width of the current bowl at `depth` from the foot towards the rim (m)."""
    rb, rt, h, w = ITEM_TYPES["bowl"].dims
    mesh = items.MESHES.get("bowl")
    if mesh is None:
        return 2 * (rb + (rt - rb) * np.clip(np.asarray(depth) / h, 0, 1))
    if mesh["name"] not in _PROFILES:
        p = scanned.surface_points("bowl", 60000)
        r, z = np.hypot(p[:, 0], p[:, 1]), np.arange(0.001, h, 0.001)
        _PROFILES[mesh["name"]] = z, np.array([np.percentile(r[abs(p[:, 2] - a) < 0.0008], 98) for a in z])
    z, r = _PROFILES[mesh["name"]]
    return 2 * np.interp(depth, z, np.maximum.accumulate(r))


def hand_open(m) -> float:
    """How far each finger opens: 6 cm on the stock hand, 9 cm with "wide_flat_pads"."""
    return float(m.actuator("r_gripper").ctrlrange[1])


def finger_reach(m) -> float:
    """How far the fingertips are past the TCP."""
    return g.tip_past(m, SIDE)


def lower_onto_rim(ctrl, grasp, inward, tr) -> bool:
    """Lower the open fingers over a rim to the pose `grasp`. If the hand stops high, a finger
    came down on the rim, because the item isn't quite where it was seen: try a little
    further out, then further in (`inward`: unit vector from the rim to the item's middle).
    False, with the hand back above it, if none of that helped: pinching there would knock it over."""
    for off in (0.0, -0.014, 0.014):
        p, R = grasp[0] + off * inward, grasp[1]
        if off:
            straight(ctrl, (p + 0.05 * Z, R), 0.8)
        straight(ctrl, (p, R), 1.2)
        high = g.tcp_pose(ctrl.m, ctrl.d, SIDE)[0][2] - p[2]
        if high < 0.008:
            return True
        tr.notes.append(f"a finger stopped {1000 * high:.0f} mm high, on the rim")
    straight(ctrl, (grasp[0] + 0.12 * Z, grasp[1]), 1.0)
    if EYES is not None:
        EYES.fresh = None  # it isn't where it was seen
    return False


def pull_to_edge(ctrl, env, item, t, tr, to_y=ROLL_AT_Y) -> bool:
    """Pinch an upright bowl's or cup's near rim from above and slide it to the counter's front edge."""
    m, d = env.model, env.data
    tr.stage = "pull to the edge"
    b = m.body(item).id
    aim = to_y
    if EYES is not None and EYES.pos is None:
        item_pose(ctrl, env, item, "pick")
    for k in range(5):
        c = EYES.pos.copy() if EYES is not None else d.xpos[b].copy()
        if abs(c[1] - to_y) < ((0.006 if EYES is None else 0.010) if t == "bowl" else 0.015):  # nudging a cup further only tips it
            break
        if k:  # it stops a centimetre or so short: aim past by that much
            aim -= np.clip(c[1] - to_y, -0.02, 0.02)
        # A shallow pinch: any deeper, a finger lands on a bowl's curved bottom. In a cup the
        # inner finger has to fit between the walls.
        rb, rt, h, w = ITEM_TYPES[t].dims
        R = g.tcp_frame(-Z, Y)
        grasp = (c + np.array([0, -rt + 0.006, h - 0.015]), R)
        pre, opening = (grasp[0] + 0.10 * Z, R), 0.03 if t == "bowl" else 0.018
        end = (grasp[0] + (aim - c[1]) * Y, grasp[1])
        got = _reach_any(ctrl, env, [[pre, grasp, end]], item, tr, "near rim, here and at the edge", from_here=False, grip=opening)
        if got is None:
            return False
        qs = got[1]
        ctrl.move_joints(SIDE, qs[0], 1.0)
        if not lower_onto_rim(ctrl, grasp, Y, tr):
            return False
        g.close_gripper(ctrl, SIDE)
        p, R = g.tcp_pose(m, d, SIDE)
        if EYES is not None:
            EYES.pinched(p, Y, t)
        lag = 0.0 if EYES is None or abs(aim - c[1]) < 0.02 else DRAG_LAG["bowl" if t == "bowl" else "cup"]
        straight(ctrl, (p + (aim - lag - float(d.xpos[b][1] if EYES is None else EYES.pos[1])) * Y, R), 2.5)
        if EYES is not None:
            EYES.pinched(g.tcp_pose(m, d, SIDE)[0], Y, t)
            EYES.pos = EYES.pos + lag * Y
        g.set_gripper(ctrl, SIDE, opening)
        p, R = g.tcp_pose(m, d, SIDE)
        straight(ctrl, (p + 0.14 * Z, R), 1.2)
    y = float(d.xpos[b][1] if EYES is None else EYES.pos[1])
    tr.notes.append(f"pulled to y {y:.3f}")
    return abs(y - to_y) < (0.016 if t == "bowl" else 0.02) and d.xmat[b][8] > 0.95


PATIENT = False  # search longer for a way into the rack (the second try at a dish)
ROOM_TO_LET_GO = 0.03  # m each finger must be able to open where a plate is let go
MISSED = 0.04  # m from its place at which a cup or bowl is not let go
MISSED_PLATE = 0.03
PRESS = 12.0  # N the closed fingertips press on a plate to slide it


def slide_plate_out(ctrl, env, item, t, tr) -> bool:
    """Press the closed fingertips on a plate and slide it towards the robot until it sticks out
    PLATE_OVERHANG over the counter's edge, where its rim can be pinched. Only the top plate of a
    pile comes along: the rubber fingers hold better than plates hold each other."""
    m, d = env.model, env.data
    tr.stage = "slide the plate out"
    r, th = ITEM_TYPES[t].dims
    # far enough for the usual depth of grip with the fingertips clear of the edge, middle still behind it
    to_y = max(r - (PLATE_OVERHANG - 0.015 + 0.004 + finger_reach(m)), 0.02 if EYES is None else 0.03)
    lift = ctrl.aids[SIDE][0]
    reach = finger_reach(m)
    c = item_pose(ctrl, env, item, "pick")[0].copy()
    slips = False  # the fingertips slid over the plate
    for k in range(4):
        go = to_y - c[1]
        if go > (-0.012 if EYES is None else -0.018):
            break
        if slips and _pull_by_far_edge(ctrl, env, item, c, r, th, go, tr):
            c = item_pose(ctrl, env, item, "pick")[0].copy()
            continue
        # press a little behind the middle, so that the plate can't tip over the edge
        at = c + np.array([0.0, 0.02, th / 2 + reach + (0.004 if EYES is None else 0.012)])
        cands = [[(at + 0.10 * Z, R), (at, R), (at + go * Y, R)]
                 for R in (g.tcp_frame(-Z, g.rot_about(Z, a) @ X) for a in np.radians([0, 90, 45, -45]))]
        got = _reach_any(ctrl, env, cands, item, tr, "plate's top, here and at the edge", from_here=k > 0)
        if got is None:
            return False
        i, qs = got
        R = cands[i][0][1]
        g.set_gripper(ctrl, SIDE, 0.0)
        ctrl.move_joints(SIDE, _higher(ctrl, qs[0], item), 1.5)
        ctrl.move_joints(SIDE, qs[0], 1.0)
        straight(ctrl, (at, R), 1.0)
        ctrl.run(0.2)
        dof = m.joint(f"joint_{SIDE}1").dofadr[0]

        def carried():
            """What the lift's motor holds up, without what it takes to move the lift."""
            v = d.qvel[dof]
            return float(d.actuator_force[lift] - m.dof_damping[dof] * v - m.dof_frictionloss[dof] * np.tanh(v / 1e-3))

        idle = carried()

        def pressing(path, seconds):
            """Follow joint positions with the lift giving way or pushing so that the press stays the same."""
            path = np.array([d.qpos[ctrl.qadr[SIDE]], *path])
            off = d.ctrl[ctrl.aids[SIDE]] - path[0]
            n, give = int(seconds / m.opt.timestep), 0.0
            for i in range(n):
                f = (i + 1) / n * (len(path) - 1)
                j = min(int(f), len(path) - 2)
                over = idle - carried() - PRESS
                give += np.clip(2.5e-6 * over, -4e-5, 4e-5)  # at most 2 cm/s
                d.ctrl[ctrl.aids[SIDE]] = path[j] + (f - j) * (path[j + 1] - path[j]) + off
                d.ctrl[lift] += give
                ctrl.run(m.opt.timestep)

        for _ in range(12):  # down until it presses: how high the plate lies is only roughly known
            pressing([d.qpos[ctrl.qadr[SIDE]].copy()], 0.4)
            if idle - carried() > 0.8 * PRESS:
                break
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        mujoco.mj_forward(m, d2)
        if EYES is not None:
            c = EYES.touched(item, float(g.tcp_pose(m, d, SIDE)[0][2]) - reach, th)
            go = min(to_y - c[1], 0.0)
        p, now = g.tcp_pose(m, d2, SIDE)  # as the hand is, a little bent by the pressing
        start = float(p[1])
        pressing(ik_chain(Controller(m, d2), d2, SIDE, densify([(p, now), (p + go * Y, now)])[1:])[0], 3.0)
        p = g.tcp_pose(m, d, SIDE)[0]
        straight(ctrl, (p + 0.10 * Z, R), 1.0)
        felt = c[1] + (p[1] - start)  # if it came along without slipping
        if EYES is not None:  # look for it there, not where the plate below it is
            EYES.fresh = None
            EYES.expected[item] = np.array([c[0], felt, c[2]])
        was = c
        c = item_pose(ctrl, env, item, "pick")[0].copy()
        slips = EYES is None and c[1] - was[1] > 0.6 * go  # with the camera, a slip can't yet be told from a wrong look
        if EYES is not None:
            # The camera is about a centimetre off to and fro. When it's further off than that it has
            # taken the plate below for this one: plates pressed like this don't slip in the hand.
            c[1] = EYES.pos[1] = (c[1] + felt) / 2 if abs(c[1] - felt) < 0.02 else felt
    tr.notes.append(f"slid out to {100 * (r - c[1]):.1f} cm over the edge in {k} goes")
    return abs(c[1] - to_y) < 0.02


def _pull_by_far_edge(ctrl, env, item, c, r, th, go, tr) -> bool:
    """Slide a plate towards the robot with the closed fingertips behind its far edge. That takes no friction, only what the plate
    itself has on what it lies on (about 2 N), so it also works with wet fingers. The tips go down past half of this plate's edge,
    not to the one below. False if the hand can't get there; then nothing has moved."""
    R0 = g.tcp_frame(-Z, X)
    go = go + 0.007  # where a plate ends up that came along under the fingertips, which the next steps are tuned to
    tip = 0.016  # m from the TCP's line to the front of the closed fingers
    at = c + np.array([0.0, r + tip + 0.012, finger_reach(ctrl.m)])  # tips level with the plate's middle
    cands = [[(at + 0.08 * Z, R), (at, R), (at + (go - 0.012) * Y, R)] for R in (R0, g.tcp_frame(-Z, Y))]
    got = _reach_any(ctrl, env, cands, item, tr, "behind the plate's far edge", from_here=False)
    if got is None:
        return False
    i, qs = got
    R = cands[i][0][1]
    g.set_gripper(ctrl, SIDE, 0.0)
    ctrl.move_joints(SIDE, _higher(ctrl, qs[0], item), 1.5)
    ctrl.move_joints(SIDE, qs[0], 1.0)
    straight(ctrl, (at, R), 1.0)
    if g.tcp_pose(ctrl.m, ctrl.d, SIDE)[0][2] - at[2] > 0.006:  # it came down on the plate
        straight(ctrl, (at + 0.08 * Z, R), 1.0)
        straight(ctrl, (at + 0.08 * Z + 0.012 * Y, R), 0.5)
        straight(ctrl, (at + 0.012 * Y, R), 1.0)
    for _ in range(2):  # until the plate is there, not the hand: how far off the plate's edge it came down isn't known
        y = item_pose(ctrl, env, item, "pick")[0][1] if EYES is None else c[1]
        p = g.tcp_pose(ctrl.m, ctrl.d, SIDE)[0]
        left = c[1] + go - y
        if left > -0.006:
            break
        straight(ctrl, (p + (left - (p[1] - tip - y - r if y == c[1] else 0.0)) * Y, R), 3.0)
    straight(ctrl, (g.tcp_pose(ctrl.m, ctrl.d, SIDE)[0] + 0.10 * Z, R), 1.0)
    tr.notes.append("pulled by its far edge")
    return True


def straight(ctrl, pose, seconds):
    """Move the right hand to a TCP pose in a straight line."""
    d2 = mujoco.MjData(ctrl.m)
    d2.qpos[:] = ctrl.d.qpos
    mujoco.mj_forward(ctrl.m, d2)
    qs, _ = ik_chain(Controller(ctrl.m, d2), d2, SIDE, densify([g.tcp_pose(ctrl.m, d2, SIDE), pose])[1:])
    follow(ctrl, [{SIDE: q} for q in qs], seconds)


def _item_fits(m, d, item, pos, R, up, side=0.004, dishes_only=False, way=Z) -> bool:
    """Can the item go straight down (against `way`) to (pos, R) from `up` above without touching anything but
    the robot? Also checked `side` to each side, for the error it is carried with.
    dishes_only: touching the rack is fine, as for a plate between its tines."""
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    b = m.body(item).id
    adr = m.jnt_qposadr[m.body_jntadr[b]]
    root = m.body_rootid[m.body("base_link").id]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(R, float).ravel())
    d2.qpos[adr + 3:adr + 7] = quat
    for z in np.arange(0.0, up + 0.01, 0.015):
        for dx, dy in ((0, 0), (side, 0), (-side, 0), (0, side), (0, -side)):
            d2.qpos[adr:adr + 3] = pos + np.array([dx, dy, 0]) + z * way
            mujoco.mj_kinematics(m, d2)
            mujoco.mj_comPos(m, d2)
            mujoco.mj_collision(m, d2)
            pair = m.geom_bodyid[d2.contact.geom]
            pair = pair[(pair == b).any(1) & (d2.contact.dist < 0)]
            for other in pair.sum(1) - b:
                if m.body_rootid[other] != root and (
                        not dishes_only or m.body_jntnum[other] and m.jnt_type[m.body_jntadr[other]] == mujoco.mjtJoint.mjJNT_FREE):
                    return False
    return True


def keep_awake(m, d, names, on=True) -> None:
    """With `sleep`, MuJoCo stops simulating whatever has hardly moved for 10 steps, also a glass that
    stands tilted and is only just starting to fall: it then hangs there. A force too small to matter
    keeps an object awake."""
    for n in names:
        d.xfrc_applied[m.body(n).id, 2] = 1e-9 if on else 0.0


def restless(env, item, seconds=1.0) -> set:
    """Other dishes that move in a copy of the simulation with the item out of the way. A robot that finds its own
    way (belief.py) may have a dish up to some cm from where it stands, stuck in a wire of the rack: there it jumps."""
    m, d = env.model, env.data
    others = [m.body(n).id for n in env._item_names if n != item]
    adr = m.jnt_qposadr[m.body_jntadr[m.body(item).id]]
    d2 = mujoco.MjData(m)
    mujoco.mj_copyData(d2, m, d)
    d2.qpos[adr:adr + 3] = 9.0, -9.0, 0.3
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d2)
    return {o for o in others if d2.xmat[o][8] - d.xmat[o][8] > 0.05 or np.linalg.norm(d2.xpos[o] - d.xpos[o]) > 0.015}


def stands(env, item, pos, R, ignore=()) -> bool:
    """Would the item stay upside down if it's let go at (pos, R), and leave the others as they are?
    ignore: bodies that don't count if they move."""
    return stands_there(**_to_stand(env, item, pos, R, ignore))


def _to_stand(env, item, pos, R, ignore) -> dict:
    m = env.model
    return dict(m=m, d=env.data, item=item, others=[m.body(n).id for n in env._item_names if n != item and m.body(n).id not in ignore], pos=pos, R=R)


@job()
def stands_there(m, d, item, others, pos, R, seconds=1.0) -> bool:
    """Tried in a copy of the simulation, also 7 mm off to and fro, since it won't be let go exactly there."""
    b = m.body(item).id
    adr, dof = m.jnt_qposadr[m.body_jntadr[b]], m.jnt_dofadr[m.body_jntadr[b]]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(R, float).ravel())
    d2 = mujoco.MjData(m)
    for dy in (0.0, 0.007, -0.007):
        mujoco.mj_copyData(d2, m, d)
        d2.qpos[adr:adr + 7] = np.r_[pos + dy * Y, quat]
        d2.qvel[dof:dof + 6] = 0
        keep_awake(m, d2, [item])
        for _ in range(int(seconds / m.opt.timestep)):
            mujoco.mj_step(m, d2)
        if d2.xmat[b][8] > -0.9 or np.linalg.norm(d2.xpos[b] - pos) > 0.05:
            return False
        if any(d2.xmat[o][8] - d.xmat[o][8] > 0.1 or np.linalg.norm(d2.xpos[o] - d.xpos[o]) > 0.03 for o in others):
            return False
    return True


@job(back=("tried", "stats"), hurry=10.0)
def place_there(m, d, how, stand, rel, handle, tried, stats):
    """solve_base(**how), but only for a way to set the item down in which it stays standing once it's let go (`stand`: what
    stands_there needs). That takes long to try, so only the first way and the one solve_base likes best are tried, and the others if one of them falls.
    tried: what has been found out before. stats: the same dict as in `how`."""
    def ok(c):
        p, R = c[1]
        pos, Ri = p + R @ rel[0], R @ rel[1]
        key = tuple(np.round(np.r_[pos, Ri[:, 2], Ri[:, 0] if handle else 0], 3).tolist())  # a glass looks the same all round
        if key not in tried:
            tried[key] = stands_there.direct(**stand | dict(m=m, d=d, pos=pos, R=Ri))
        return tried[key]

    how = how | dict(m=m, d=d)
    ways = how["options"]
    if stand is not None and not ok(ways[0]):  # then the others probably fall too
        ways = [c for c in ways if ok(c)]
    got = g.solve_base.direct(**how | dict(options=ways)) if ways else None
    if got and stand is not None and not ok(ways[got[1]]):
        ways = [c for c in ways if ok(c)]
        got = g.solve_base.direct(**how | dict(options=ways)) if ways else None
    return got and (got[0], next(k for k, c in enumerate(how["options"]) if c is ways[got[1]]))


def _rack_span(m, rack):
    """The rack's outline in its own frame: smallest and largest (x, y) of its wires' middles."""
    ids = [i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body(rack).id and m.geom_contype[i]]
    p = m.geom_pos[ids][:, :2]
    return p.min(0), p.max(0)


def fingers_clear(env, item, p, R, opening, spare=0.004) -> bool:
    """Whether the fingers, open this far with the hand at (p, R), stay clear of the other cups and bowls."""
    m, d = env.model, env.data
    pads = np.array([[x, s * y, z] for x in np.linspace(-PAD[2], PAD[2], 3) for s in (-1, 1)
                     for y in (opening, opening + 0.004) for z in np.linspace(-PAD[0], PAD[1], 6)])
    at = p + pads @ R.T
    for n in env._item_names:
        t = env._item_type[n]
        if n == item or ITEM_TYPES[t].kind != "hollow":
            continue
        rb, rt, h, _ = ITEM_TYPES[t].dims
        b = m.body(n).id
        q = (at - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
        r = np.interp(q[:, 2], [0, h], [rb, rt])
        if np.any((q[:, 2] > -spare) & (q[:, 2] < h + spare) & (np.hypot(q[:, 0], q[:, 1]) < r + spare)):
            return False
    return True


def roll_over(ctrl, env, it, t, tr) -> Trial:
    """Upright bowl or cup into the rack with one hand that opens wider than it: pull it to
    the counter edge, take it across its width with the hand coming in from below the edge,
    roll the wrist half a turn, and lower it into the rack with the hand now coming in from
    above. The fingers hold it on both sides, so it can't swing, and it's never let go
    of in between."""
    m, d = env.model, env.data
    rb, rt, h, w = ITEM_TYPES[t].dims
    if 2 * hand_open(m) < (bowl_width(1.0) if t == "bowl" else 2 * rt) + 0.006:
        tr.notes.append(f"the {t} is wider than this hand opens")
        return tr
    if ITEM_TYPES[t].handle and not turn_handle_away(ctrl, env, it.name, t, tr):
        return tr
    if not pull_to_edge(ctrl, env, it.name, t, tr, BOWL_AT_Y if EYES is not None and t == "bowl" else ROLL_AT_Y):
        return tr
    if EYES is not None and t == "bowl":
        feel_rim(ctrl, env, it.name, t, tr, (-Y,))  # it tips while it's pulled, and lands a bit further back
        feel_rim(ctrl, env, it.name, t, tr, (X, -X))
    tr.stage = "side pick"
    b = m.body(it.name).id
    # from the camera: across the counter as seen at the start, to and fro as felt at the rim
    c, R0 = (EYES.pos, EYES.R) if EYES is not None else (d.xpos[b].copy(), d.xmat[b].reshape(3, 3))
    opening = min(hand_open(m), rt + 0.02)
    handle = R0[:, 0] if ITEM_TYPES[t].handle else None
    # A wrist that can't turn a full half turn starts a few degrees the other way
    lo, hi = m.jnt_range[ctrl.jids[SIDE][5]]
    short = max(0.0, np.pi - (hi - lo) / 2)
    ways = [(20, 0), (16, 0), (24, 0), (20, 20), (20, -20)]
    if handle is not None:  # come in from the side away from the handle, with the pads clear of it
        ways = [(e, y) for y in ((-45, -38, -55, -65, 0, 38, 45, 55) if ctrl.pitch_arm else
                                  (45, -45, 38, -38, 55, -55, 65, -65, 0)) for e in (20, 14)
                if g.rot_about(Z, np.radians(y))[:, 1] @ handle > np.sin(np.radians(34))]
    # corners of the open pads, in the hand's frame
    pads = np.array([[x, y, z] for x in (-PAD[2], PAD[2]) for y in (-opening - 0.004, -opening, opening, opening + 0.004)
                     for z in np.linspace(-PAD[0], PAD[1], 6)])
    cands = []
    # Lean the hand by all the wrist is short of if the item is tall enough, else by less
    # (a bowl isn't) and leave the rest to the tilt it is put down with.
    for k, (e, yaw), sign in itertools.product((1.0, 0.6, 0.3, 0.15) if short else (0.0,), np.radians(ways),
                                               (1, -1) if short else (1,)):
        a = g.rot_about(Z, yaw) @ np.array([0, np.cos(e), np.sin(e)])
        R = g.tcp_frame(a, g.rot_about(a, sign * k * short) @ g.rot_about(Z, yaw) @ X)
        at = c - ROLL_BACK * (g.rot_about(Z, yaw) @ Y)
        q = at + pads @ R.T
        # Over the counter now, and over the rack floor once upside down: share the room. The
        # hand comes in rising, so each corner is lowest where it crosses the counter's edge.
        # A robot that goes by its camera has the counter's height some mm wrong: stay further off it.
        low = max((c[2] - q[:, 2] + q[:, 1].clip(0) * a[2] / a[1])[q[:, 1] > -0.005], default=0.0) + (0.007 if EYES is not None and t == "bowl" else 0.003)
        high = c[2] + h - q[:, 2].max() - 0.003
        if high < low:
            continue
        # Behind a high rack wall, hold it as near its base as is safe: the hand is then higher once it's flipped
        pos = at + (min((low + high) / 2, low + 0.004) if scene.RACK_WALL > 0.1 else (low + high) / 2) * Z
        cands.append([(pos - 0.13 * a, R), (pos, R), (pos + 0.10 * Z, R)])
    got = st = None
    # a coarse search over all of them first, then a full one for the best few
    tries = [(p, COARSE) for p in cands] + [(p, {}) for p in cands[:6]]

    def can_turn(plan):
        if plan is None:
            return False
        q6 = float(plan.qs[1][5])
        tr.notes.append(f"side pick with the wrist at {np.degrees(q6):.0f} deg")
        # after half a turn, less what the wrist is short of (at most 20 degrees), still in range?
        return min(q6 + np.pi - hi, lo - (q6 - np.pi)) <= np.radians(22)

    way = first(((g.plan_base, dict(m=m, d=d, side=SIDE, tcp_poses=poses, near=poses[1][0], ignore=[it.name], keep_out=chassis_blocked,
                                    self_collide=True, stats=(st := {}), first_ignore=(), **how)) for poses, how in tries), can_turn)
    if way is not None:
        got = way[1], tries[way[0]][0]
    if got is None:
        tr.notes.append(f"no base pose reaches the {t}'s sides ({st})")
        return tr
    plan, poses = got
    drive(ctrl, plan.base, tr, then=plan.qs[0], grip=0.0)  # an open hand this wide clips the bowl as it swings past
    g.set_gripper(ctrl, SIDE, opening)
    ctrl.run(0.3)
    straight(ctrl, poses[1], 2.0)  # the fingers pass within a centimetre of the bowl
    if EYES is not None:
        EYES.closing(m, d, SIDE, poses[1])
    g.close_gripper(ctrl, SIDE)
    straight(ctrl, (poses[1][0] + 0.15 * Z, poses[1][1]), 1.5)
    ctrl.run(0.3)
    tr.grasped = g.holding(m, d, SIDE, it.name) and d.xpos[b][2] > scene.COUNTER_Z + 0.08
    tr.notes.append(f"held across: {tr.grasped}, axis z {d.xmat[b][8]:.2f}, wrist roll {np.degrees(plan.qs[1][5]):.0f} deg")
    if not tr.grasped:
        return tr
    rel = held_pose(m, d, it.name)
    tr.picked = [(poses[1][0] + 0.10 * Z, poses[1][1]), poses[1]]
    # rack poses: upside down, any heading, and off level about the hand's axis if the wrist needs it
    tgt = env.layout.rack_targets[it.name]
    o, Rr = env.frame_pose("lower_rack" if tgt.where == "dishwasher_lower" else "upper_rack")
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = np.c_[rt * np.cos(ang), rt * np.sin(ang), np.full_like(ang, h)]
    q6 = float(plan.qs[1][5])
    # turn whichever way has more room, and leave the bowl off level by what the wrist lacks
    # (the grip may have tilted it already; joint 6 may count either way about the approach)
    R_hand = g.tcp_pose(m, d, SIDE)[1]
    a, axis = R_hand[:, 2], (R_hand @ rel[1])[:, 2]
    side_z, up_z = np.cross(a, Z), Z - (Z @ a) * a
    sgn = np.sign(a @ d.xaxis[ctrl.jids[SIDE][5]]) or 1.0
    tilted = sgn * np.arctan2(axis @ side_z / np.linalg.norm(side_z), axis @ up_z / np.linalg.norm(up_z))
    fwd, back = q6 + np.pi - tilted - hi, lo - (q6 - np.pi - tilted)
    lack = max(0.0, min(fwd, back) + np.radians(1)) * (-sgn if fwd < back else sgn)
    tr.notes.append(f"tilted {np.degrees(tilted):.0f} deg in the grip, wrist short by {np.degrees(abs(lack)):.0f} deg")
    # a cup may also go in up to 12 degrees further off level, if that is what the arm can reach
    more = np.copysign(np.radians(12), lack)
    # Behind high rack walls it goes in leaning, near edge up, so that the hand comes in more
    # steeply and the arm stays above the wall. It settles flat once let go.
    high_wall = scene.RACK_WALL > 0.1
    # A cup needn't stand exactly at its place: up to 2 cm to either side will do. Not to and
    # fro: 2 cm nearer the front, a glass's rim is over a gap between the wires and it falls over.
    near = ((0.0, 0.0), (0.02, 0.0), (-0.02, 0.0)) if high_wall and t != "bowl" else ((0.0, 0.0),)
    # Among other dishes: if its place is too tight, further along the row
    further = [(dx * s, 0.0) for dx in (0.04, 0.06, 0.08, 0.10) for s in (1, -1)] if FREE_SPOTS and t != "bowl" else []

    def fitting(shifts, any_tilt=True, leans=LEANS):
        """Ways to hold it over its place, moved by each of `shifts`, that fit between what's there."""
        places = []
        for lean, spin, tilt in itertools.product(np.radians(leans) if high_wall else (0.0,),
                                                  np.linspace(0, 2 * np.pi, 12, endpoint=False),
                                                  (lack,) if t == "bowl" or not any_tilt else (lack, lack + more)):
            R1 = g.rot_about(Z, spin) @ g.rot_about(Y, np.pi)
            _, tR = g.tcp_for_item(rel, np.zeros(3), R1)
            opens = np.cross(tR[:, 2], Z)
            Ri = g.rot_about(opens / np.linalg.norm(opens), -lean) @ g.rot_about(tR[:, 2], tilt) @ R1
            for dx, dy in shifts:
                pos = o + Rr @ np.array([tgt.pos[0] + dx, tgt.pos[1] + dy, 0.0])
                pos -= Ri @ np.array([0, 0, h]) * [1, 1, 0]  # rim centre over the slot
                pos[2] = o[2] + rack_floor_top() + 0.004 - (rim @ Ri.T)[:, 2].min()
                if high_wall and not _item_fits(m, d, it.name, pos, Ri, pre_height()):
                    continue  # such as a mug's handle over the rack's wall
                tp, tR = g.tcp_for_item(rel, pos, Ri)
                places.append(((tp + pre_height() * Z, tR), (tp, tR), tilt != lack, lean))
        return places

    for shifts in [near] + [(f,) for f in further]:
        if shifts is not near:
            tr.notes.append(f"trying {100 * shifts[0][0]:.0f} cm along the row")
        places = fitting(shifts)
        if places:
            break
    # Sideways into the rack first; straight in, the wrist would sit in the rack's front wall
    places.sort(key=lambda pp: 3.0 * pp[2] + abs(pp[1][1][1, 2]) + (1.0 if pp[1][1][1, 2] > 0.3 else 0.0))
    Controller.EXACT_ROLL = True
    try:
        # cups tip over from about 20 degrees off level, so the flatter ways go first
        order = [(False, lean) for lean in LEANS] if t == "bowl" else sorted(
            itertools.product((False, True), LEANS), key=lambda w: (w[1] ** 2 + 144 * w[0] > 200, w[0], LEANS.index(w[1])))
        groups = [[p[:2] for p in places if p[2] == off and p[3] == np.radians(lean)]
                  for off, lean in order] if high_wall else []
        groups = [q for q in groups if q]
        if high_wall and not groups:
            tr.stage = "plan place"
            tr.notes.append(f"the {t} doesn't fit at its place in the rack")
        else:
            place_held(ctrl, env, it, t, tr, rel, True, release=opening, cands=[p[:2] for p in places], groups=groups,
                       passes=(400,) if FREE_SPOTS and not PATIENT else (400, 1500))
        if FREE_SPOTS and high_wall and tr.stage == "plan place":
            # The arm can't get in there past the other dishes: anywhere else in the rack where it
            # would stand, nearest first
            (x0, y0), (x1, y1) = _rack_span(m, "upper_rack")
            grid = [(x - tgt.pos[0], y - tgt.pos[1]) for x in np.arange(x0 + rt, x1 - rt + 0.001, 0.03)
                    for y in np.arange(y0 + rt, y1 - rt + 0.001, 0.03)]
            # places the dishes still to come were meant to have, last
            to_come = [(v.pos[:2], ITEM_TYPES[v.type].dims[1]) for n, v in env.layout.rack_targets.items()
                       if n != it.name and v.where == tgt.where and abs(Rr.T @ (d.xpos[m.body(n).id] - o)).max() > 0.4]
            taken = lambda q: any(np.linalg.norm(tgt.pos[:2] + q - c) < rt + r for c, r in to_come)  # noqa: E731
            grid.sort(key=lambda q: (taken(q), np.hypot(*q)))
            there = [Rr.T @ (d.xpos[m.body(n).id] - o) for n in env._item_names if n != it.name]
            there = np.array([p[:2] for p in there if abs(p).max() < 0.4] or [[9.0, 9.0]])
            grid = [q for q in grid if np.linalg.norm(there - tgt.pos[:2] - q, axis=1).min() > 1.5 * rt]  # not on top of another
            groups = [[p[:2] for p in fitting((q,), False, LEANS[:1])] for q in grid]
            groups = [q for q in groups if q]
            tr.notes.append(f"looking further away in the rack: it fits at {len(groups)} other places")
            if groups:  # half a dozen places at a time
                groups = [sum(groups[k:k + 6], []) for k in range(0, len(groups), 6)]
                place_held(ctrl, env, it, t, tr, rel, True, release=opening, cands=groups[0], groups=groups, passes=(800,))
        return tr
    finally:
        Controller.EXACT_ROLL = False


def regrasp_lying(ctrl, env, item, t, tr) -> bool:
    """Pick a cup lying on its side by the base end, approaching along its axis, so that
    tipping the approach down afterwards leaves the cup hanging opening-down."""
    m, d = env.model, env.data
    tr.stage = "regrasp"
    b = m.body(item).id
    p, Ri = item_pose(ctrl, env, item, "tipped")
    u = Ri[:, 2].copy()  # base -> opening
    u[2] = 0
    u /= np.linalg.norm(u)
    pos = p + REGRASP_DEPTH[t] * u + REGRASP_HIGHER * Z
    cands = []
    # hand level; the pitch arm's thicker wrist may need to be a little higher than the fingers
    for tilt in (0.0, 0.2, 0.35) if ctrl.pitch_arm else (0.0,):
        app = np.cos(tilt) * u - np.sin(tilt) * Z
        R = g.tcp_frame(app, np.cross(u, Z))
        pre = pos - 0.12 * app
        cands.append([(pre + 0.12 * Z, R), (pre, R), (pos, R)])
    got = _reach_any(ctrl, env, cands, item, tr, "lying cup")
    if got is None:
        return False
    qs = got[1]
    R = cands[got[0]][-1][1]
    ctrl.move_joints(SIDE, qs[0], 2.0)
    g.set_gripper(ctrl, SIDE, 0.055)
    ctrl.move_joints(SIDE, qs[1], 1.0)
    ctrl.move_joints(SIDE, qs[2], 1.2)
    if EYES is not None:
        EYES.closing(m, d, SIDE, (pos, R))
    g.close_gripper(ctrl, SIDE)
    g.move_tcp_pose(ctrl, SIDE, pos + 0.15 * Z, R, seconds=1.2)
    ctrl.run(0.3)
    if not (g.holding(m, d, SIDE, item) and d.xpos[b][2] > scene.COUNTER_Z + 0.08):
        tr.notes.append("lost or never held the cup when re-picking it")
        return False
    return True


# how far past the cup's base the TCP pinches; the taller glass crept out of the fingers at 0.04
REGRASP_DEPTH = {"mug": 0.04, "glass": 0.07}
# aimed this far above the lying cup's axis: 1.5 mm below it dropped 6 of 6 glasses on the tall
# robot, up to 6 mm above it none
REGRASP_HIGHER = 0.005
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
