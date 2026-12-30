"""The mopping scene (scene.py) with the chair on the room side of the dining table free to be
moved, for the task mop_room_chairs. The other chair stands between the table and the wall,
where the robot cannot get to, and moving it would add no floor that the mop can reach."""

import numpy as np

from homebot.core import Check
from sim.mopping import scene

CHAIR = "chair_1"


def setup(seed, run_dir):
    return scene.setup(seed, run_dir, movable=(CHAIR,))


def _chair_back(ctx):
    p, R = ctx.world.pose(CHAIR)
    g = ctx.tools.get(CHAIR)["spots"]["home"]
    off = float(np.hypot(*(p[:2] - np.array(g["pos"][:2]))))
    turn = abs(float((np.degrees(np.arctan2(R[1, 0], R[0, 0])) - g["yaw_deg"] + 180) % 360 - 180))
    return Check("chair_back_in_place", off < 0.05 and turn < 5 and R[2, 2] > 0.999, {"off_m": round(off, 3), "turned_deg": round(turn, 1), "upright": round(float(R[2, 2]), 4)},
                 "5 cm, 5 deg", "sim_state", real_robot="head camera")


CHECKS = {**scene.CHECKS, "chair_back_in_place": _chair_back}
PROXIES = scene.PROXIES + (
    "the chair is a plain wooden one of 4.5 kg on felt pads (friction 0.3), guesses",
    "the hall is wide open: the chair waits beside the doorway",
)
