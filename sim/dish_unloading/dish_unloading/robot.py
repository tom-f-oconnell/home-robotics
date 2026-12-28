"""Put the shared AhaRobot model (robot/aharobot/) into the unloading scene."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
AHAROBOT_DIR = REPO / "robot" / "aharobot"
AHAROBOT_XML = AHAROBOT_DIR / "aharobot.xml"
# HYPOTHETICAL variant with pitch-shoulder arms (robot/aharobot/build_pitch_arm.py)
VARIANT_XML = {"stock": AHAROBOT_XML, "pitch": AHAROBOT_DIR / "aharobot_pitch.xml",
               "pitch_noyaw": AHAROBOT_DIR / "aharobot_pitch_noyaw.xml"}

# Base origin to front of chassis, from aharobot.xml (base_chassis box)
CHASSIS_FRONT = -0.257 + 0.326
CHASSIS_HALF_WIDTH = 0.276


def aharobot_controller():
    """Import robot/aharobot/aharobot_utils.Controller."""
    if str(AHAROBOT_DIR) not in sys.path:
        sys.path.insert(0, str(AHAROBOT_DIR))
    import aharobot_utils

    return aharobot_utils


GRIPPERS = ("stock", "flat_pads", "wide_flat_pads")


def scene_with_aharobot(scene_xml: str, lift_extra: float = 0.0, gripper: str = "stock",
                        variant: str = "stock") -> mujoco.MjModel:
    """Compile the kitchen scene with AhaRobot attached at the world origin.

    Place the robot with its base_x / base_y / base_yaw joints (yaw = pi/2 faces the
    counter).

    `lift_extra` (m) is a HYPOTHETICAL design change, not the AhaRobot as published:
    it lengthens both lifts' travel and the column, and raises the head, by that
    much. Use it only to ask "how much taller would the lift need to be?".

    `gripper` other than "stock" is also a HYPOTHETICAL change:
      * "flat_pads": a flat rubber pad, 3 cm wide x 5 cm long x 2 mm, on the inside
        of each finger over the pinch zone, so a flat part is held over an area
        instead of along the curved finger's line of contact.
      * "wide_flat_pads": the same pads, and fingers that open to 180 mm instead
        of 120 mm (each finger travels 90 mm instead of 60 mm).

    `variant` "pitch" swaps in the HYPOTHETICAL pitch-shoulder arms built by
    robot/aharobot/build_pitch_arm.py (same joint and actuator names).
    """
    if gripper not in GRIPPERS:
        raise ValueError(f"gripper must be one of {GRIPPERS}")
    parent = mujoco.MjSpec.from_string(scene_xml)
    child = mujoco.MjSpec.from_file(str(VARIANT_XML[variant]))
    if lift_extra:
        top = 1.2 + lift_extra
        for side in "rl":
            child.joint(f"joint_{side}1").range = [0, top]
            child.actuator(f"{side}1").ctrlrange = [0, top]
        col = child.geom("base_column")
        col.size[2] += lift_extra / 2
        col.pos[2] += lift_extra / 2
        child.geom("base_head_mount").pos[2] += lift_extra
        child.body("link_head_pan").pos[2] += lift_extra
    if gripper != "stock":
        # Finger body axes, in the TCP frame: x -> TCP z, y -> TCP x, z -> TCP y
        # (opening). The pad's inner face sits on the TCP's y = 0 plane when closed,
        # spanning TCP x +-15 mm and z -30..+20 mm (the pinch zone).
        for side in "rl":
            for f, sgn in (("r", 1), ("l", -1)):
                g = child.body(f"link_{side}7{f}").add_geom()
                g.name = f"{side}_pad_{f}"
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.size = [0.025, 0.015, 0.002]
                g.pos = [-0.010, 0.006, sgn * 0.002]
                g.friction = [1.5, 0.02, 0.001]
                g.condim = 4
                g.priority = 1
                g.solref = [0.004, 1]
                g.solimp = [0.95, 0.99, 0.001, 0.5, 2]
                g.rgba = [0.1, 0.1, 0.1, 1]
                g.mass = 0.005
    if gripper == "wide_flat_pads":
        for side in "rl":
            child.joint(f"joint_{side}7r").range = [0, 0.09]
            child.joint(f"joint_{side}7l").range = [-0.09, 0]
            child.actuator(f"{side}_gripper").ctrlrange = [0, 0.09]
    frame = parent.worldbody.add_frame()
    frame.attach_body(child.body("base_link"), "", "")
    return parent.compile()
