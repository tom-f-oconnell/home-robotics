"""The candidate robots by name, for every simulation task.

    name                what
    stock               AhaRobot as published
    tall                HYPOTHETICAL: lifts and column 35 cm taller, wide fingers with flat pads (about $1.1k)
    tall_stock_gripper  HYPOTHETICAL: the same taller lifts, stock gripper
    tall_riser          HYPOTHETICAL: "tall_stock_gripper" with each arm on a 30 cm post on its lift carriage,
                        so it works 30 cm higher (and stops 30 cm higher at the bottom) without a taller column
    tall_onepost        HYPOTHETICAL: "tall_stock_gripper" with only the left arm on a post, 45 cm: it does the
                        high shelves, and the right arm still gets down to the dishwasher
    pitch               HYPOTHETICAL: stock base and lifts, new arms that swing up and down (about $2.0k to $2.5k)
    pitch_riser         HYPOTHETICAL: "pitch" on the same 30 cm posts, with the stock lifts
    pitch_onepost       HYPOTHETICAL: "pitch" with only the left arm on a 45 cm post
    (cover=True or $HOMEBOT_COVER=1 adds skirts and a steep roof over the base to any of them: sim/safety)
    pitch_noyaw         HYPOTHETICAL: "pitch" without the two shoulder yaw motors
    tall_onepost_tray   HYPOTHETICAL: the same robots with a tray over the base, behind the column and forward
    pitch_onepost_tray  along its left side (sim/carrying_tray)

    own                 our own robot, drawn without AhaRobot's files (robot/own): one mast for both lifts, one arm on a post.
                        $HOMEBOT_OWN=1 builds it wherever "tall_onepost" is asked for, tray and cover included

Joint, actuator, site and camera names are the same on all of them, so scripts take any.

    import variants
    spec = variants.attach(scene_xml, "tall")      # MjSpec of the scene with the robot in it
    m = spec.compile(); d = mujoco.MjData(m)
    variants.set_home(m, d, "tall", base=(-0.6, -1.0, 1.57))

    python robot/aharobot/variants.py              # list them, with sizes
"""

from __future__ import annotations

import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "own"))
OWN = os.environ.get("HOMEBOT_OWN", "0") == "1"  # our own robot in place of tall_onepost
GRIPPERS = ("stock", "flat_pads", "grooved_pads", "wide_flat_pads", "wide_250", "wide_low", "far_tips", "clothes_jaws", "belt_hand")
OWN_HAND = OWN or os.environ.get("HOMEBOT_HAND") == "belt_hand"
TIP = 0.015  # m the fingertips reach beyond the TCP, on every hand
FINGER_X, FINGER_HALF = (0.0005, 0.0155) if OWN_HAND else (-0.006, 0.010)  # m, along the TCP's x: middle of the fingers' width, and half of it
WIDE = ("wide_flat_pads", "wide_250", "wide_low", "far_tips")  # those that go round a bowl
GRIP_MU = float(os.environ.get("HOMEBOT_GRIP_MU", 0)) or None  # friction of all fingers and pads on everything, e.g. 0.5 for wet ones
# A small lip on one finger of the right hand, to reach under the rim of an upside-down bowl and tip it up
# (sim/bowl_placement): "side" on the finger's narrow side facing away from the palm, "back" on its outside. None: no lip.
HOOK = None
HOOK_SIZE = (0.014, 0.012, 0.003)  # m: how far it sticks out, width, thickness
LIFT = 1.2  # m, travel of the stock lifts
COLUMN_CUT = 1.0  # m: the taller column is the stock one with everything above this moved up
# head, then wrists, then the assumed one for driving (build_model.py)
# How far the head camera sees up and down, degrees. "wide": the assumed pair. "oakd": the colour camera of a Luxonis OAK-D
# (55 by its data sheet; robot/vision/camera.py has the rest). $HOMEBOT_HEAD chooses.
HEAD_FOVY = {"wide": 70.0, "oakd": 55.0}
NEAR = 0.0005  # of the scene's size: 7 mm in a room of 14 m (draw_near)


def head_camera() -> str:
    k = os.environ.get("HOMEBOT_HEAD", "wide")
    if k not in HEAD_FOVY:
        raise ValueError(f"HOMEBOT_HEAD is one of {sorted(HEAD_FOVY)}, not {k!r}")
    return k


CAMERAS = ("head_cam", "r_wrist_cam", "l_wrist_cam", "base_cam")


@dataclass(frozen=True)
class Robot:
    xml: str
    arms: str = "scara"  # or "pitch"
    lift_extra: float = 0.0
    gripper: str = "stock"
    riser: float = 0.0  # m, post between lift carriage and arm
    riser_arms: str = "rl"  # which arms have one
    tray: bool = False  # behind the column and along its left side
    own: bool = False  # robot/own/model.py, which has its lifts, post and touch sensors built in


ROBOTS = {
    "stock": Robot("aharobot.xml"),
    "tall": Robot("aharobot.xml", lift_extra=0.35, gripper="wide_flat_pads"),
    "tall_stock_gripper": Robot("aharobot.xml", lift_extra=0.35),
    "tall_riser": Robot("aharobot.xml", lift_extra=0.35, riser=0.30),
    "tall_onepost": Robot("aharobot.xml", lift_extra=0.35, riser=0.45, riser_arms="l"),
    "pitch": Robot("aharobot_pitch.xml", arms="pitch"),
    "pitch_riser": Robot("aharobot_pitch.xml", arms="pitch", riser=0.30),
    "pitch_onepost": Robot("aharobot_pitch.xml", arms="pitch", riser=0.45, riser_arms="l"),
    "tall_onepost_tray": Robot("aharobot.xml", lift_extra=0.35, riser=0.45, riser_arms="l", tray=True),
    "pitch_onepost_tray": Robot("aharobot_pitch.xml", arms="pitch", riser=0.45, riser_arms="l", tray=True),
    "pitch_noyaw": Robot("aharobot_pitch_noyaw.xml", arms="pitch"),
    "own": Robot("", own=True, riser=0.45, riser_arms="l"),
    "own_tray": Robot("", own=True, riser=0.45, riser_arms="l", tray=True),
}
if OWN:
    ROBOTS |= {"tall_onepost": ROBOTS["own"], "tall_onepost_tray": ROBOTS["own_tray"]}

# Ready poses (lift is given separately): scara = grippers level, pointing forward;
# pitch = arms folded up.
HOME = {
    "scara": dict(r2=0.236, r3=0.863, r4=1.099, l2=-0.236, l3=-0.864, l4=2.041),
    "pitch": dict(r3=-1.3, r4=2.5, r5=0.4, l3=-1.3, l4=2.5, l5=0.4),
}


def home(robot: str, lift: float = 1.0, opening: float = 0.03) -> dict[str, float]:
    """{joint name: value} of the ready pose. `opening` is per finger, m."""
    q = {f"joint_{k}": v for k, v in HOME[ROBOTS[robot].arms].items()}
    for s in "rl":
        q |= {f"joint_{s}1": lift, f"joint_{s}7r": opening, f"joint_{s}7l": -opening}
    return q


def make_spec(robot: str = "stock", lift_extra: float | None = None, gripper: str | None = None,
              wrist_limit: float | None = None, riser: float | None = None,
              riser_arms: str | None = None, tray: bool | None = None, cover: bool | None = None,
              arm_sensors: bool | None = None, hand_tags: bool | None = None) -> mujoco.MjSpec:
    """The robot on its own. `lift_extra`, `gripper`, `riser`, `riser_arms` and `tray` override the named robot's.
    cover: skirts round the base and a steep roof over the back of it, to keep a cat out (default: $HOMEBOT_COVER,
        "1" for the one that goes with the stock casters, "axle" for the longer one over the pivoting rear axle; only its shape, not the axle).
    arm_sensors: load cells between each lift carriage and its arm (robot/cad/arm_sensor.py), which put a bare arm 20 mm further outwards and
        one on a post 15 mm (default since 2027-01-01: on for tall_onepost and its versions, off for the others; $HOMEBOT_ARM_SENSORS=0 or 1 decides
        for all). Only the place, size and weight; nothing is measured.
    hand_tags: the printed holders for the calibration markers on both hands (robot/cad/handheld/hand_tags.py), without the markers. On for
        tall_onepost and its versions, off for the others; $HOMEBOT_HAND_TAGS=0 or 1 decides for all.

    riser (m) puts the arms in riser_arms ("r", "l" or "rl") that far above their lift
    carriages, on posts.
    lift_extra (m) lengthens both lifts and the column, and raises the head.
    gripper: "flat_pads" puts a flat rubber pad (3 x 5 cm, 2 mm) on the inside of each
    finger; "wide_flat_pads" also lets the fingers open to 180 mm instead of 120 mm.
    "grooved_pads" are flat_pads with a groove across for a dishwasher's round handle (robot/cad/handheld/pads.py).
    "wide_250" is the same with the 25 cm rails that this takes, which make the hand 5 cm wider.
    "wide_low" has that hand on the right (low) arm only, and the stock one on the left.
    "far_tips" keeps the stock 20 cm rails: the fingers' front 8 cm stand 3 cm further out, so they open from 6 to 18 cm and can't pinch.
    "clothes_jaws" (HYPOTHETICAL) puts a 12 cm wide, 2.5 cm deep, 8 mm thick bar on each finger of the
    right hand, to hold a folded garment along its edge; the left hand stays stock.
    "belt_hand" is our own design (robot/cad/belt_hand), with none of the stock hand in it: opens to 126 mm, the same pads and force.
    $HOMEBOT_HAND chooses the hand where neither the script nor the robot's name asks for another than the stock one, so it also reaches the homebot chores.
    wrist_limit (rad) widens the last joint of the stock arms from the URDF's 90 degrees.
    """
    if robot not in ROBOTS:
        raise ValueError(f"robot must be one of {tuple(ROBOTS)}, not {robot!r}")
    r = ROBOTS[robot]
    lift_extra = r.lift_extra if lift_extra is None else lift_extra
    if gripper is None:
        gripper = r.gripper if r.gripper != "stock" else os.environ.get("HOMEBOT_HAND") or "stock"
    riser = r.riser if riser is None else riser
    if gripper not in GRIPPERS:
        raise ValueError(f"gripper must be one of {GRIPPERS}")
    if r.own:
        if (lift_extra, riser, riser_arms or "l") != (0.0, r.riser, "l"):
            raise ValueError("the own robot's lifts and post are in robot/own/sizes.toml")
        riser = 0.0  # its model has it already
        import model as own_model  # robot/own
        if gripper in WIDE:
            raise ValueError("the own robot's hands open to 126 mm; there is no wider one yet")
        spec, arm_sensors, hand_tags = own_model.spec(), False, False
        gripper = "stock" if gripper in ("belt_hand", "flat_pads") else gripper  # its own hands, which have such pads
    else:
        spec = mujoco.MjSpec.from_file(str(HERE / r.xml))
    if lift_extra:
        _taller(spec, lift_extra)
    if riser:
        _riser(spec, riser, r.riser_arms if riser_arms is None else riser_arms)
    if arm_sensors is None:
        arm_sensors = os.environ.get("HOMEBOT_ARM_SENSORS", str(int(robot.startswith("tall_onepost")))) == "1"
    if arm_sensors:
        _arm_sensors(spec, riser, r.riser_arms if riser_arms is None else riser_arms)
    if hand_tags is None:
        hand_tags = os.environ.get("HOMEBOT_HAND_TAGS", str(int(robot.startswith("tall_onepost")))) == "1"
    if hand_tags and gripper != "belt_hand":  # that one carries the markers on its own body
        _tag_holders(spec)
    with_tray = r.tray if tray is None else tray
    if with_tray:
        _tray(spec)
    covered = cover_outline() if cover is None else COVER_OUTLINE if cover is True else cover_outline(cover)
    if covered:
        _cover(spec, covered, roof=not with_tray)
    if gripper == "clothes_jaws":
        _pads(spec, "r", size=(0.0125, 0.06, 0.004), tip=0.015, mass=0.02)
    elif gripper == "far_tips":
        _far_tips(spec)
    elif gripper == "belt_hand":
        _belt_hand(spec)
    elif gripper != "stock":
        _pads(spec, "r" if gripper == "wide_low" else "rl")
    if gripper == "grooved_pads":
        _groove(spec)
    if gripper in ("wide_250", "wide_low"):
        _long_rails(spec, "r" if gripper == "wide_low" else "rl")
    if gripper in ("wide_flat_pads", "wide_250", "wide_low"):
        for s in "r" if gripper == "wide_low" else "rl":
            spec.joint(f"joint_{s}7r").range = [0, 0.09]
            spec.joint(f"joint_{s}7l").range = [-0.09, 0]
            spec.actuator(f"{s}_gripper").ctrlrange = [0, 0.09]
    if HOOK:
        _hook(spec, HOOK, tip=0.020 if gripper in WIDE else 0.015)
    if wrist_limit and r.arms == "scara":  # the pitch arm's roll already turns 157 degrees
        for s in "rl":
            spec.joint(f"joint_{s}6").range = [-wrist_limit, wrist_limit]
            spec.actuator(f"{s}6").ctrlrange = [-wrist_limit, wrist_limit]
    if GRIP_MU:
        for b in (spec.body(f"link_{s}7{f}") for s in "rl" for f in "rl"):
            for q in b.geoms:
                if q.contype or q.conaffinity or q.classname.name == "finger":
                    q.friction, q.condim, q.priority = [GRIP_MU, GRIP_MU / 75, GRIP_MU / 1500], 4, 1
    spec.camera("head_cam").fovy = HEAD_FOVY[head_camera()]
    if head_camera() == "oakd":  # it takes the place of the holder of AhaRobot's own head cameras, which would otherwise stand before its right eye. Not drawn, but there
        for b in ("link_head_tilt", "link_head_pan"):
            for g in spec.body(b).geoms:
                g.material, g.rgba = "", [0, 0, 0, 0]
    if os.environ.get("HOMEBOT_REAR_CAM") == "1":  # HYPOTHETICAL: a second base camera, at the back, for reversing with a cat about
        high = covered and not with_tray  # on the cover it sits 40 cm up, and looks down steeply to see the floor from 15 cm behind itself
        down = 0.61 if high else 0.17
        spec.body("base_link").add_camera(name="rear_cam", pos=[covered[-1][0] - 0.005 if covered else -0.60, 0, 0.40 if high else 0.17],
                                          xyaxes=[0, 1, 0, -np.sin(down), 0, np.cos(down)], fovy=60)
    return spec


def attach(scene_xml: str, robot: str = "stock", **options) -> mujoco.MjSpec:
    """The scene (an MJCF string) with the robot at the world origin, not compiled yet.
    Place it with its base_x, base_y and base_yaw joints. Options as for make_spec.

    The scene needs <option integrator="implicitfast"/>: MuJoCo keeps the scene's own options
    when it attaches a robot, and with the default one the base drifts away."""
    parent = mujoco.MjSpec.from_string(scene_xml)
    parent.worldbody.add_frame().attach_body(make_spec(robot, **options).body("base_link"), "", "")
    draw_near(parent)
    return parent


def draw_near(spec):
    """Every picture shows what is more than about 1 cm from the lens: the robot's own arms and fingers, above all. MuJoCo leaves out whatever is nearer than
    `znear` times the size of the scene, 14 cm in a room of 14 m, and cuts open what is partly nearer. Its depth stays good to 0.1 mm."""
    spec.visual.map.znear = min(spec.visual.map.znear, NEAR)


def set_home(m, d, robot: str = "stock", base=(0.0, 0.0, 0.0), lift: float = 1.0):
    """Put the robot in its ready pose at `base` (x, y, yaw), and hold it there."""
    q = home(robot, lift) | dict(zip(("base_x", "base_y", "base_yaw"), base))
    for j, v in q.items():
        d.qpos[m.joint(j).qposadr[0]] = v
        d.qvel[m.joint(j).dofadr[0]] = 0
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            jn = m.joint(m.actuator_trnid[a, 0]).name
            if not jn.startswith("base"):
                d.ctrl[a] = d.qpos[m.joint(jn).qposadr[0]]
    mujoco.mj_forward(m, d)


def _taller(spec, extra: float):
    for s in "rl":
        spec.joint(f"joint_{s}1").range = [0, LIFT + extra]
        spec.actuator(f"{s}1").ctrlrange = [0, LIFT + extra]
    col = spec.geom("base_column")
    col.size[2] += extra / 2
    col.pos[2] += extra / 2
    spec.geom("base_head_mount").pos[2] += extra
    spec.body("link_head_pan").pos[2] += extra
    # the look: the same mesh with its upper part moved up, which stretches the columns
    v, f = _read_stl(HERE / "meshes" / "visual" / "base_link.stl")
    v = v.copy()
    v[v[:, 2] > COLUMN_CUT, 2] += extra
    mesh = spec.mesh("base_link_vis")
    mesh.file = ""
    mesh.uservert = v.ravel().tolist()
    mesh.userface = f.ravel().tolist()


def _riser(spec, h: float, arms: str):
    for s in arms:
        b = spec.body(f"link_{s}1")
        b.pos[2] += h
        b.pos[1] += -0.03 if s == "r" else 0.03  # outwards, so the shoulder clears the head's mount
        g = b.add_geom()  # a 40 x 40 mm post beside the column, down to where the arm used to be
        g.name = f"{s}_riser"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.02, 0.02, h / 2]
        g.pos = [0.015, 0, -h / 2]
        g.rgba = [0.5, 0.5, 0.55, 1]
        b.mass += 2.0 * h  # est.: 40 mm aluminium profile and its brackets; the post itself has no
        # mass of its own, because the arm's inertia is given explicitly


# The touch sensors' mount (m), from robot/cad/arm_sensor.py: how far it puts the arm's face from the carriage's, the post's two
# square tubes (side, and distance of each from the middle, front to back), half the mount's width and height, and its weight (est.)
SENSOR_OUT, SENSOR_TUBE, SENSOR_TUBE_AT, SENSOR_HALF, SENSOR_KG = 0.0199, 0.0254, 0.030, (0.053, 0.086), 0.3
CARRIAGE_FACE = 0.0191  # x of the carriage's outer face, and so of the arm's, in link_r1 and link_l1


def _arm_sensors(spec, riser: float, riser_arms: str):
    for s in "rl":
        b, out = spec.body(f"link_{s}1"), -1 if s == "r" else 1
        face = CARRIAGE_FACE
        if riser and s in riser_arms:
            b.pos[1] += out * (SENSOR_OUT + SENSOR_TUBE - 0.03)  # _riser moved it 3 cm already
            old = spec.geom(f"{s}_riser")
            old.size, old.pos = [SENSOR_TUBE / 2, SENSOR_TUBE / 2, (riser + 0.16) / 2], [face - SENSOR_TUBE / 2, SENSOR_TUBE_AT, -(riser + 0.01) / 2]
            g = b.add_geom()
            g.name, g.type, g.size, g.rgba = f"{s}_riser_2", mujoco.mjtGeom.mjGEOM_BOX, list(old.size), list(old.rgba)
            g.pos = [old.pos[0], -SENSOR_TUBE_AT, old.pos[2]]
            b.mass += 0.9 - 2.0 * riser if riser > 0.4 else 0.0  # two tubes, 24 in, instead of _riser's guess
            face, z = face - SENSOR_TUBE, -riser
        else:
            b.pos[1] += out * SENSOR_OUT
            z = 0.0
        g = b.add_geom()
        g.name, g.type, g.rgba = f"{s}_sensor_mount", mujoco.mjtGeom.mjGEOM_BOX, [0.93, 0.55, 0.2, 1]
        g.size, g.pos = [SENSOR_OUT / 2, *SENSOR_HALF], [face - SENSOR_OUT / 2, 0, z]
        b.mass += SENSOR_KG


# The marker holders beside each gripper's body, as convex shapes: mm, in the axes of robot/cad/handheld/hand_tags.py, outline in (x, y) and z from, to.
# Mirrored in x for the other one. The faces with markers lie 0.5 mm further in, so that the markers show. tests/test_arm_calibration.py compares them.
TAG_HOLDER = {"box": (((18.2, 1.7), (59.5, 1.7), (59.5, 31.6), (51.1, 39.0), (18.2, 39.0)), (18.5, 49.5)),
              "leg": (((18.2, -1.2), (21.2, -1.2), (21.2, 58.0), (18.2, 58.0)), (2.0, 19.5)),
              "lug": (((13.0, 48.0), (19.2, 48.0), (19.2, 58.0), (13.0, 58.0)), (10.1, 19.0))}
TAG_HOLDER_KG = 0.019  # solid PETG


def _tag_holders(spec):
    for s in "rl":
        b = spec.body(f"link_{s}6")
        for name, (line, zs) in TAG_HOLDER.items():
            for k, way in (("a", 1), ("b", -1)):
                mesh, g = spec.add_mesh(), b.add_geom()
                mesh.name = f"{s}_tags_{k}_{name}"
                mesh.uservert = [c / 1000 for x, y in line for z in zs for c in (60.0 - y, way * x, z + 28.0)]  # to link_r6's axes
                g.name, g.type, g.meshname, g.rgba = mesh.name, mujoco.mjtGeom.mjGEOM_MESH, mesh.name, [0.93, 0.55, 0.2, 1]
        b.mass += 2 * TAG_HOLDER_KG


# The cover (m, base frame). The skirts stand about 2 cm outside everything that moves inside them, so that they can give 15 mm, and end
# COVER_GAP above the floor. They are wider at the back, where a caster turned sideways sweeps out to y = 0.31. The roof is a gable over
# everything behind the lifts: the brace and the electronics box fit under it, and a cat can't settle on its sides (45 to 49 degrees).
# In front of it, under the lifts, the base stays as low as it was. Outline: left half, front to back.
COVER_OUTLINE = ((0.091, 0.298), (-0.30, 0.298), (-0.40, 0.334), (-0.545, 0.334), (-0.605, 0.25))
COVER_OUTLINE_AXLE = ((0.091, 0.298), (-0.63, 0.298), (-0.688, 0.21))  # with the pivoting axle of robot/cad/rear_axle, whose casters are further in
COVER_GAP, ROOF_FRONT, ROOF_EAVES, ROOF_RIDGE = 0.025, -0.115, 0.20, 0.535
COVER_KG = 4.0  # est., see docs/safety.md
COVER_FRICTION = 0.3


CHASSIS = ((-0.583, 0.069), (-0.276, 0.276))  # the bare base: x from, to; y from, to (aharobot.xml base_chassis)
CONTACTS = ((0.0, 0.237), (0.0, -0.237), (-0.51, 0.19), (-0.51, -0.19))  # (x, y) where its wheels stand, driven ones first, casters trailing a little
SHOULDER = (-0.04, -0.133)  # (x, y) of the right arm's first axis, without the touch sensors' mount
if OWN:  # with the casters trailing, and the cover of robot/cad/mast, which is the same with and without the whole safety plan
    import model as _own

    CHASSIS, CONTACTS, SHOULDER = _own.extent(), _own.CONTACTS, _own.SHOULDER
    COVER_OUTLINE = COVER_OUTLINE_AXLE = _own.COVER
    ROOF_FRONT, ROOF_EAVES, ROOF_RIDGE = _own.ROOF


def cover_outline(which: str | bool | None = None):
    """The outline of the cover in use (default: $HOMEBOT_COVER), or None without one."""
    if which is None:  # the whole safety plan (plan.py) comes with the cover for the rear axle
        which = os.environ.get("HOMEBOT_COVER") or ("axle" if os.environ.get("HOMEBOT_PLAN", "0") not in ("", "0") else "")
    return {"1": COVER_OUTLINE, "axle": COVER_OUTLINE_AXLE}.get(which or "")


def base_extent():
    """((x0, x1), (y0, y1)) of the base with the cover in use: what scripts that plan where it stands have to keep clear."""
    line = cover_outline()
    if line is None:
        return CHASSIS
    y = max(q[1] for q in line)
    return (line[-1][0], line[0][0]), (-y, y)


def base_points():
    """(x, y) of points on the base as it is now, close enough together that nothing it stands on is missed."""
    import numpy as np

    line = cover_outline()
    if line is None:
        return tuple(q.ravel() for q in np.meshgrid(np.linspace(*CHASSIS[0], 6), np.linspace(*CHASSIS[1], 5), indexing="ij"))
    half = np.array([*line, (line[-1][0], 0.0)])
    half = np.concatenate([np.linspace(a, b, 8) for a, b in zip(half[:-1], half[1:])] + [np.linspace((line[0][0], 0.0), half[0], 4)])
    return np.r_[half[:, 0], half[:, 0]], np.r_[half[:, 1], -half[:, 1]]


def _cover(spec, outline, roof: bool = True):
    """Skirts all round and, unless there is a tray, the roof. Solid inside: behind thin panels the stand-in cat's head got stuck in the slot."""
    base = spec.body("base_link")
    line = list(outline)
    back = [(ROOF_FRONT, line[0][1])] + [p for p in line if p[0] < ROOF_FRONT]
    both = lambda pts, z: [(x, s * y, z) for x, y in pts for s in (-1, 1)]  # noqa: E731
    solids = {"cover_skirt": both(line, COVER_GAP) + both(line, ROOF_EAVES)}
    if roof:
        solids["cover_roof"] = both(back, ROOF_EAVES - 0.02) + both(back, ROOF_EAVES) + both([(ROOF_FRONT, 0.005), (line[-1][0], 0.005)], ROOF_RIDGE)
    for name, pts in solids.items():
        mesh = spec.add_mesh()
        mesh.name, mesh.uservert = name, [c for p in pts for c in p]
        g = base.add_geom()
        g.name, g.type, g.meshname = name, mujoco.mjtGeom.mjGEOM_MESH, name
        g.rgba, g.friction = [0.25, 0.45, 0.6, 1], [COVER_FRICTION, 0.005, 0.0001]
    spec.camera("base_cam").pos = [line[0][0] + 0.003, 0, 0.17]  # looks through the front skirt
    base.mass += COVER_KG  # the base's inertia is given explicitly, so the parts add none


# The tray (m, base frame: x forward, y left, from the point between the driven wheels). Its top is 3 cm above
# the box at the back of the frame. Nothing sticks out past the wheels and frame, so the robot can stand wherever it
# could without it. The wing beside the left lift passes the lift's carriage with about 1.5 cm to spare. It is open in
# front and at the side: a jug slides on from the front, and may hang over the side by 5.5 cm.
TRAY_Z = 0.33
TRAY_BACK, TRAY_FRONT, TRAY_COLUMN = -0.583, 0.069, -0.11  # the deck goes across the robot behind TRAY_COLUMN
TRAY_SIDE, TRAY_IN, TRAY_STOP = 0.276, 0.145, -0.215  # the wing: from y = TRAY_IN outwards, and forward of TRAY_STOP
TRAY_RIM = 0.04  # height of the edge
TRAY_FRICTION = 0.25  # est.: a plastic jug on smooth laminate
TRAY_KG = 3.0  # est., see robot/cad/tray.py


def _tray(spec):
    """A U-shaped deck over the base: behind the column with an edge round it, and a wing forward on each side of the lift.
    The right wing (for cups) has an edge too; the left one is smooth and open outwards, so that a jug can be put on it."""
    base = spec.body("base_link")
    t, e, side = 0.009, 0.006, TRAY_SIDE
    z, up = (TRAY_Z - t, TRAY_Z), (TRAY_Z, TRAY_Z + TRAY_RIM)
    boxes = [("deck", (TRAY_BACK, TRAY_COLUMN), (-side, side), z),
             ("wing", (TRAY_COLUMN, TRAY_FRONT - 0.008), (TRAY_IN, side), z),
             ("rim_back", (TRAY_BACK, TRAY_BACK + e), (-side, side), up),
             ("wing_r", (TRAY_COLUMN, TRAY_FRONT), (-side, -TRAY_IN), z),
             ("rim_r", (TRAY_BACK, TRAY_FRONT), (-side, -side + e), up),
             ("rim_r_in", (TRAY_COLUMN, TRAY_FRONT), (-TRAY_IN - e, -TRAY_IN), up),
             ("rim_r_front", (TRAY_FRONT - e, TRAY_FRONT), (-side, -TRAY_IN), up),
             ("rim_l", (TRAY_BACK, TRAY_STOP), (side - e, side), up),
             ("rim_column", (TRAY_COLUMN - e, TRAY_COLUMN), (-TRAY_IN, TRAY_IN), up),
             ("guide", (TRAY_STOP, TRAY_FRONT), (TRAY_IN, TRAY_IN + e), up),
             ("stop", (TRAY_STOP, TRAY_STOP + e), (TRAY_IN, side), up)]
    for name, *spans in boxes:
        a, b = np.array(spans).T
        g = base.add_geom()
        g.name = f"tray_{name}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = (b - a) / 2
        g.pos = (a + b) / 2
        g.rgba = [0.85, 0.55, 0.2, 1]
        g.friction = [TRAY_FRICTION, 0.005, 0.0001]
    nose = base.add_geom()  # the wing's rounded front edge
    nose.name = "tray_nose"
    nose.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    nose.size = [0.008, (side - TRAY_IN) / 2 - 0.008, 0]
    nose.pos = [TRAY_FRONT - 0.008, (side + TRAY_IN) / 2, TRAY_Z - 0.008]
    nose.quat = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    nose.rgba = [0.85, 0.55, 0.2, 1]
    nose.friction = [TRAY_FRICTION, 0.005, 0.0001]
    for x, y in ((-0.51, 0.235), (-0.51, -0.235), (0.02, -0.235), (0.02, 0.235)):  # legs on the frame, only drawn
        g = base.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.015, 0.015, (TRAY_Z - t - 0.177) / 2]
        g.pos = [x, y, (TRAY_Z - t + 0.177) / 2]
        g.contype = g.conaffinity = 0
        g.group = 2
        g.rgba = [0.6, 0.6, 0.63, 1]
    base.mass += TRAY_KG  # the base's inertia is given explicitly, so the boxes add none


def _pads(spec, hands="rl", size=(0.025, 0.015, 0.002), tip=0.015, mass=0.005):
    # Finger body axes, in the TCP frame: x -> TCP z, y -> TCP x, z -> TCP y (opening).
    # The pad's inner face sits on the TCP's y = 0 plane when closed, spanning TCP x
    # +-15 mm and z -30..+20 mm (the pinch zone).
    for s in hands:
        for f, sgn in (("r", 1), ("l", -1)):
            g = spec.body(f"link_{s}7{f}").add_geom()
            g.name = f"{s}_pad_{f}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = list(size)
            g.pos = [tip - size[0], 0.006, sgn * size[2]]
            g.friction = [1.5, 0.02, 0.001]
            g.condim = 4
            g.priority = 1
            g.solref = [0.004, 1]
            g.solimp = [0.95, 0.99, 0.001, 0.5, 2]
            g.rgba = [0.1, 0.1, 0.1, 1]
            g.mass = mass


def _belt_hand(spec):
    """Our own hand in place of the stock one: robot/cad/belt_hand/sim.py. Its working point, and so every chore's reach, is where the stock one's is."""
    import importlib.util

    at = importlib.util.spec_from_file_location("belt_hand_sim", HERE.parent / "cad" / "belt_hand" / "sim.py")
    sim = importlib.util.module_from_spec(at)
    at.loader.exec_module(sim)
    travel = sim.data()["travel"]
    for s in "rl":
        sim.put_on(spec, s, f"link_{s}6", (f"link_{s}7r", f"link_{s}7l"), frame=(np.diag([-1.0, -1.0, 1.0]), [sim.data()["roll_axis_x"], 0, 0]))
        spec.joint(f"joint_{s}7r").range = [0, travel]
        spec.joint(f"joint_{s}7l").range = [-travel, 0]
        spec.actuator(f"{s}_gripper").ctrlrange = [0, travel]


def _groove(spec, middle=-0.0225, half=0.0055, deep=0.003):
    """A groove with 45 degree sides across flat_pads, `middle` along the TCP's z: the pad in two strips, the sides, and a box for the finger behind."""
    r = 2 ** 0.5
    for s in "rl":
        for f, sgn in (("r", 1), ("l", -1)):
            b, pad = spec.body(f"link_{s}7{f}"), spec.geom(f"{s}_pad_{f}")
            behind = spec.geom(f"link_{s}7{f}_6")
            behind.contype = behind.conaffinity = 0

            def box(name, x, y, z, turn=0.0, rubber=True):  # middle and half sizes: along TCP z, sideways, out from the pad's face
                q = b.add_geom()
                q.name, q.type, q.size = f"{s}_pad_{f}_{name}", mujoco.mjtGeom.mjGEOM_BOX, [x[1], y[1], z[1]]
                q.pos, q.quat = [x[0] - 0.005, y[0], sgn * z[0]], [np.cos(turn / 2), 0, np.sin(turn / 2), 0]
                q.friction, q.condim, q.priority, q.mass = pad.friction if rubber else [0.4, 0.005, 0.0001], 4, 1, 0.001
                q.solref, q.solimp, q.rgba = pad.solref, pad.solimp, pad.rgba

            lo, hi = middle - half, middle + half
            box("in", ((lo - 0.030) / 2, (lo + 0.030) / 2), (0.006, 0.015), (0.002, 0.002))
            for name, x, way in (("side_in", lo, 1), ("side_out", hi, -1)):
                out = np.array([x + way * deep / 2, deep / 2]) + 0.001 / r * np.array([-way, 1])
                box(name, (out[0], deep / r), (0.006, 0.015), (out[1], 0.001), -way * sgn * np.pi / 4)
            box("bottom", (middle, half), (0.006, 0.015), (deep + 0.001, 0.001), rubber=False)
            box("finger", (-0.018, 0.0135), (0.006, 0.010), (0.0125, 0.0075), rubber=False)
            pad.size[0] = (0.020 - hi) / 2
            pad.pos[0] = (0.020 + hi) / 2 - 0.005


def _long_rails(spec, hands="rl"):
    """25 cm rails instead of 20: a plate across the hand, where the stock hand's rails are (TCP frame: 7.5 to 15.5 cm behind it)."""
    for s in hands:
        q = spec.body(f"link_{s}6").add_geom()
        q.name, q.type = f"{s}_rails", mujoco.mjtGeom.mjGEOM_BOX
        q.size, q.pos, q.mass, q.rgba = [0.007, 0.125, 0.04], [0.067, 0, 0.075], 0.03, [0.3, 0.3, 0.35, 1]


def _far_tips(spec, out=0.03, back=0.064):
    """Cranked fingers on the stock rails. The joints count from where the pads would meet, so they go from `out` to 9 cm: the front of each
    finger stays in its place, and what is further than `back` behind the TCP stands `out` closer to the middle."""
    for s in "rl":
        for f, sgn in (("r", 1), ("l", -1)):
            b = spec.body(f"link_{s}7{f}")
            for q in list(b.geoms):
                if q.name and int(q.name[-1]) >= 4:
                    spec.delete(q)
                else:
                    q.pos = q.pos - np.array([0, 0, sgn * out])
            q = b.add_geom()  # finger axes as in _pads
            q.name, q.type = f"{s}_crank_{f}", mujoco.mjtGeom.mjGEOM_BOX
            q.size, q.pos = [0.006, 0.010, (out + 0.012) / 2], [-back - 0.006, 0.006, sgn * (0.012 - out) / 2]
            t = b.add_geom()
            t.name, t.type = f"{s}_tip_{f}", mujoco.mjtGeom.mjGEOM_BOX
            t.size, t.pos = [(back + 0.015) / 2, 0.010, 0.004], [(0.015 - back) / 2, 0.006, sgn * 0.008]
            for q in (q, t):
                q.friction, q.mass, q.rgba = [1.5, 0.02, 0.001], 0.01, [0.3, 0.3, 0.35, 1]
            spec.joint(f"joint_{s}7{f}").range = [out, 0.09] if f == "r" else [-0.09, -out]
        spec.actuator(f"{s}_gripper").ctrlrange = [out, 0.09]
    _pads(spec)


def _hook(spec, kind: str, tip: float, s="r"):
    out, w, t = HOOK_SIZE
    lo, hi = {"side": ((-0.016 - out, 0.002, tip - t), (-0.016, 0.002 + w, tip)),
              "back": ((-0.012, 0.018, tip - t), (-0.012 + w, 0.018 + out, tip))}[kind]  # TCP frame, hand closed
    c, half = (np.array(lo) + hi) / 2, (np.array(hi) - lo) / 2
    g = spec.body(f"link_{s}7r").add_geom()
    g.name = f"{s}_hook"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = half[[2, 0, 1]]  # axes as in _pads
    g.pos = [c[2] - 0.005, c[0] + 0.006, c[1]]
    g.friction = [1.0, 0.01, 0.001]
    g.rgba = [0.9, 0.5, 0.1, 1]
    g.mass = 0.002


@lru_cache
def _read_stl(path: Path):
    raw = path.read_bytes()
    rec = np.frombuffer(raw, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], offset=84)
    v, f = np.unique(rec["v"].reshape(-1, 3), axis=0, return_inverse=True)
    return v.astype(float), f.reshape(-1, 3)


# ---------------------------------------------------------------------------------------
# Files, for tools that load a path (the laundry scripts, Newton, Isaac Lab, the viewer)
# ---------------------------------------------------------------------------------------
EMPTY_FLOOR = """<mujoco model="robot on an empty floor">
  <include file="robot.xml"/>
  <statistic center="0 0 0.8" extent="1.6"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="150" elevation="-20" offwidth="1280" offheight="960"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
  <keyframe>
    <key name="home" qpos="{qpos}" ctrl="{ctrl}"/>
  </keyframe>
</mujoco>
"""


def write_scene(robot: str, folder: Path | None = None, gripper: str | None = None) -> Path:
    """An MJCF file of the robot on an empty floor with a "home" key, as scene.xml is for
    the stock robot. Written to `folder` (default: a new temporary one); it refers to this
    folder's meshes by absolute path."""
    folder = Path(folder or tempfile.mkdtemp(prefix=f"aharobot_{robot}_"))
    folder.mkdir(parents=True, exist_ok=True)
    spec = make_spec(robot, gripper=gripper)
    spec.meshdir = str(HERE / "meshes")
    m = spec.compile()
    d = mujoco.MjData(m)
    set_home(m, d, robot, lift=0.5)
    (folder / "robot.xml").write_text(spec.to_xml())
    out = folder / "scene.xml"
    line = lambda a: " ".join(f"{v:.6g}" for v in a)  # noqa: E731
    out.write_text(EMPTY_FLOOR.format(qpos=line(d.qpos), ctrl=line(d.ctrl)))
    return out


def write_urdf(robot: str, folder: Path | None = None, spec: mujoco.MjSpec | None = None) -> Path:
    """A fixed-base URDF of the robot, for Newton and Isaac Lab. For the stock robot that is
    the repository's aharobot.urdf. Capsules become cylinders, which URDF has instead."""
    if robot == "stock" and folder is None:
        return HERE / "aharobot.urdf"
    folder = Path(folder or tempfile.mkdtemp(prefix=f"aharobot_{robot}_"))
    (folder / "meshes").mkdir(parents=True, exist_ok=True)
    m = (spec or make_spec(robot)).compile()
    root = ET.Element("robot", name=f"aharobot_{robot}")

    def fmt(v):
        return " ".join(f"{float(x):.7g}" for x in v)

    def origin(el, pos, quat):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)
        pitch = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
        if np.cos(pitch) > 1e-6:
            rpy = (np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0]))
        else:
            rpy = (np.arctan2(-R[1, 2], R[1, 1]), pitch, 0.0)
        ET.SubElement(el, "origin", xyz=fmt(pos), rpy=fmt(rpy))

    def shape(el, g):
        kind, size = m.geom_type[g], m.geom_size[g]
        geo = ET.SubElement(el, "geometry")
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            f = folder / "meshes" / f"{m.mesh(i).name}.stl"
            if not f.exists():
                _write_stl(f, m.mesh_vert[m.mesh_vertadr[i]:][: m.mesh_vertnum[i]],
                           m.mesh_face[m.mesh_faceadr[i]:][: m.mesh_facenum[i]])
            ET.SubElement(geo, "mesh", filename=f"meshes/{f.name}")
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            ET.SubElement(geo, "box", size=fmt(2 * size))
        else:  # cylinder, or capsule with its end caps
            cap = size[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
            ET.SubElement(geo, "cylinder", radius=f"{size[0]:.7g}", length=f"{2 * (size[1] + cap):.7g}")

    for b in range(1, m.nbody):
        link = ET.SubElement(root, "link", name=m.body(b).name)
        inert = ET.SubElement(link, "inertial")
        origin(inert, m.body_ipos[b], m.body_iquat[b])
        ET.SubElement(inert, "mass", value=f"{m.body_mass[b]:.7g}")
        ix, iy, iz = m.body_inertia[b]
        ET.SubElement(inert, "inertia", ixx=f"{ix:.7g}", iyy=f"{iy:.7g}", izz=f"{iz:.7g}", ixy="0", ixz="0", iyz="0")
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            for tag, wanted in (("visual", m.geom_group[g] < 3), ("collision", m.geom_contype[g] > 0)):
                if wanted:
                    el = ET.SubElement(link, tag)
                    origin(el, m.geom_pos[g], m.geom_quat[g])
                    shape(el, g)
    for b in range(2, m.nbody):
        j = m.body_jntadr[b]
        if j < 0:  # part of its parent
            el = ET.SubElement(root, "joint", name=f"fixed_{m.body(b).name}", type="fixed")
            origin(el, m.body_pos[b], m.body_quat[b])
            ET.SubElement(el, "parent", link=m.body(m.body_parentid[b]).name)
            ET.SubElement(el, "child", link=m.body(b).name)
            continue
        slide = m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
        name = m.joint(j).name
        el = ET.SubElement(root, "joint", name=name, type="prismatic" if slide else "revolute")
        origin(el, m.body_pos[b], m.body_quat[b])
        ET.SubElement(el, "parent", link=m.body(m.body_parentid[b]).name)
        ET.SubElement(el, "child", link=m.body(b).name)
        ET.SubElement(el, "axis", xyz=fmt(m.jnt_axis[j]))
        lo, hi = m.jnt_range[j]
        ET.SubElement(el, "limit", lower=f"{lo:.7g}", upper=f"{hi:.7g}",
                      effort=f"{m.jnt_actfrcrange[j][1]:.7g}", velocity="4" if not slide else "0.5")
        if name.endswith("7l"):
            ET.SubElement(el, "mimic", joint=name[:-1] + "r", multiplier="-1", offset="0")
    ET.indent(root)
    out = folder / "aharobot.urdf"
    ET.ElementTree(root).write(out, xml_declaration=True, encoding="utf-8")
    return out


def _write_stl(path, v, f):
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = v[f]
    path.write_bytes(b"aharobot".ljust(80) + np.uint32(len(f)).tobytes() + rec.tobytes())


def footprint(m, d) -> dict[str, float]:
    """Floor space of the base (m): length, width, and the circle it sweeps turning on the
    spot about the midpoint between its driven front wheels."""
    v = _base_points(m, d)
    low = v[v[:, 2] < 0.35]  # frame, wheels and the box on the rear deck
    lo, hi = low.min(0), low.max(0)
    return dict(length=hi[0] - lo[0], width=hi[1] - lo[1],
                turning_circle=2 * np.hypot(low[:, 0], low[:, 1]).max(), height=v[:, 2].max())


def _corners(m, g):
    """Points round one shape (m), in its body's frame."""
    R, s = np.zeros(9), m.geom_size[g]
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:][: m.mesh_vertnum[i]]
    elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        v = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * s
    else:
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        v = np.concatenate([np.c_[s[0] * np.cos(t), s[0] * np.sin(t), np.full(24, z)] for z in (-s[1], s[1])])
    return v @ R.reshape(3, 3).T + m.geom_pos[g]


def _base_points(m, d=None):
    """Vertices of the drawn base (m): in the world, or in the base's own frame without d."""
    base = m.body("base_link").id
    drawn = [g for g in range(m.ngeom) if m.geom_bodyid[g] == base and m.geom_group[g] == 2]
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "base_link_vis") < 0:
        v = np.concatenate([_corners(m, g) for g in drawn])
        return v if d is None else v @ d.xmat[base].reshape(3, 3).T + d.xpos[base]
    gid = drawn[0]
    i = m.geom_dataid[gid]
    v = m.mesh_vert[m.mesh_vertadr[i]:][: m.mesh_vertnum[i]]
    if d is not None:
        return v @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[gid])
    return v @ R.reshape(3, 3).T + m.geom_pos[gid]


if __name__ == "__main__":
    for name in ROBOTS:
        m = make_spec(name).compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        f = footprint(m, d)
        print(f"{name:20} {f['length'] * 1000:.0f} x {f['width'] * 1000:.0f} mm, turns in {f['turning_circle'] * 1000:.0f} mm, "
              f"column {f['height'] * 1000:.0f} mm, lift {m.joint('joint_r1').range[1]:.2f} m")
