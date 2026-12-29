"""Put the shared AhaRobot model (robot/aharobot/) into the unloading scene."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco

REPO = Path(__file__).resolve().parents[3]
AHAROBOT_DIR = REPO / "robot" / "aharobot"
# Base origin to front of chassis, from aharobot.xml (base_chassis box)
CHASSIS_FRONT = -0.257 + 0.326
CHASSIS_HALF_WIDTH = 0.276


def aharobot_controller():
    """Import robot/aharobot/aharobot_utils.Controller."""
    if str(AHAROBOT_DIR) not in sys.path:
        sys.path.insert(0, str(AHAROBOT_DIR))
    import aharobot_utils

    return aharobot_utils


def robot_variants():
    """Import robot/aharobot/variants, the list of candidate robots."""
    aharobot_controller()
    import variants

    return variants


def scene_with_aharobot(scene_xml: str, lift_extra: float | None = None, gripper: str | None = None,
                        variant: str = "stock") -> mujoco.MjModel:
    """Compile the kitchen scene with a robot attached at the world origin.

    Place the robot with its base_x / base_y / base_yaw joints (yaw = pi/2 faces the
    counter). `variant` is a name from robot/aharobot/variants.py ("stock", "tall",
    "pitch", ...); all but "stock" are HYPOTHETICAL. `lift_extra` (m) and `gripper`
    override that robot's own; see variants.make_spec.
    """
    return robot_variants().attach(scene_xml, variant, lift_extra=lift_extra, gripper=gripper).compile()
