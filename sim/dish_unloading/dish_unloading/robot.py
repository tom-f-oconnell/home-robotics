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


def scene_with_aharobot(scene_xml: str) -> mujoco.MjModel:
    """Compile the kitchen scene with AhaRobot attached at the world origin.

    Place the robot with its base_x / base_y / base_yaw joints (yaw = pi/2 faces the
    counter). The floating gripper stays in the scene but does not collide.
    """
    parent = mujoco.MjSpec.from_string(scene_xml)
    child = mujoco.MjSpec.from_file(str(AHAROBOT_XML))
    frame = parent.worldbody.add_frame()
    frame.attach_body(child.body("base_link"), "", "")
    return parent.compile()
