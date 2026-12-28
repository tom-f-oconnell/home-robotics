"""Put the shared AhaRobot model (robot/aharobot/) into the unloading scene."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
AHAROBOT_DIR = REPO / "robot" / "aharobot"
AHAROBOT_XML = AHAROBOT_DIR / "aharobot.xml"

# Base origin to front of chassis, from aharobot.xml (base_chassis box)
CHASSIS_FRONT = -0.257 + 0.326
CHASSIS_HALF_WIDTH = 0.276


def aharobot_controller():
    """Import robot/aharobot/aharobot_utils.Controller."""
    if str(AHAROBOT_DIR) not in sys.path:
        sys.path.insert(0, str(AHAROBOT_DIR))
    import aharobot_utils

    return aharobot_utils


def scene_with_aharobot(scene_xml: str, lift_extra: float = 0.0) -> mujoco.MjModel:
    """Compile the kitchen scene with AhaRobot attached at the world origin.

    Place the robot with its base_x / base_y / base_yaw joints (yaw = pi/2 faces the
    counter).

    `lift_extra` (m) is a HYPOTHETICAL design change, not the AhaRobot as published:
    it lengthens both lifts' travel and the column, and raises the head, by that
    much. Use it only to ask "how much taller would the lift need to be?".
    """
    parent = mujoco.MjSpec.from_string(scene_xml)
    child = mujoco.MjSpec.from_file(str(AHAROBOT_XML))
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
    frame = parent.worldbody.add_frame()
    frame.attach_body(child.body("base_link"), "", "")
    return parent.compile()
