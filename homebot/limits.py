"""How fast the base and the arms may go near a cat, worked out from how long the robot takes to notice and to stop.

    python -m homebot.limits                    # the delays, step by step, and the speeds that follow, for each choice of hardware
    from homebot.limits import limits
    L = limits()                                # for the hardware in use
    L.base, L.arm_down, L.far_enough(0.4)       # m/s, m/s, m

Two chains of steps end at the same motors:

touch   a switch behind the skirt or under an arm -> ESP32 -> motor board. It decides how fast the robot may be when it touches a cat.
look    a camera -> the computer -> the motor board. It decides how far away the cat has to be for full speed.

Every number below is an estimate until somebody has measured it: (usual, worst) in ms. The speeds use the worst. Put measured ones in
~/.config/homebot/delays.json, or a file named by $HOMEBOT_DELAYS, and the limits follow:

    {"touch_base": {"motor board acts on it": [1, 4]}, "look": {"pi": [0.9, 1.5, 2.4]}}
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE = Path.home() / ".config/homebot/delays.json"

# ms, usual and worst. None measured. Where they come from: docs/safety.md, "How long it takes to stop"
TOUCH = {
    "touch_base": {
        "switch settles": (2, 5),
        "ESP32 notices": (1, 2),
        "CAN message": (0.3, 2),
        "motor board acts on it": (1, 5),
        "motor current turns round": (2, 5),
    },
    "touch_arm": {  # the lift's own ESP32 makes the motor's pulses, so the switches go straight to it
        "switch settles": (2, 5),
        "ESP32 notices": (1, 2),
        "lift motor follows": (2, 5),
    },
}
# With force sensors where the arm is mounted on the lift ($HOMEBOT_ARM_FEEL=mount) instead of switch strips under it
TOUCH["touch_mount"] = {"load cells and amplifier": (30, 50), "ESP32 notices": (1, 2), "lift motor follows": (2, 5)}
# ms until a push shows, by the amplifier on those cells: $HOMEBOT_AMPLIFIER, or "amplifier": "ads1220" in delays.json. From the datasheets
AMPLIFIERS = {
    "hx711": (30, 50),  # comes with the cells, one each, 80 readings a second: 50 ms to settle
    "nau7802": (13, 19),  # one an arm, both cells wired to one input, 320 readings a second; the datasheet has no settling time: 4 to 6 readings assumed
    "ads1220": (4, 7),  # one an arm, reads the two cells in turn, 600 readings a second, each of them settled: two rounds at worst
}
MOUNT_TRIP = 6.0  # N away from what the arm and its load should weigh
MOUNT_SLOW, MOUNT_TRIP_SLOW = 0.05, 15.0  # m/s, N: that slowly it stops soon enough to let fingers press on a counter on purpose, and is still gentle
# What the same touch takes when the computer has to pass it on. Not good enough: here to show why the ESP32 does it
VIA_COMPUTER = {"switch settles": (2, 5), "ESP32 to computer over USB": (2, 20), "computer notices and decides": (10, 150), "CAN message": (0.3, 2),
                "motor board acts on it": (1, 5), "motor current turns round": (2, 5)}
# How old (s) the last sighting of the cat gets before the next one comes: usually, 1 time in 20, 1 in 1000. With 15% of the looks missing it
LOOK = {
    "pi": (0.98, 1.6, 2.6),  # Raspberry Pi 4 comparing pictures with the map
    "oakd": (0.24, 0.35, 0.56),  # the OAK-D's own detector, with either computer
    "": (0.46, 0.71, 1.1),  # a Jetson comparing pictures with the map
}
ACT = {"script's next step": (25, 50), "CAN message": (0.3, 2), "motor board acts on it": (1, 5), "motor current turns round": (2, 5)}

# The fastest that keeps a trapped cat under 20 N over 0.1 s and 40 N at any moment, by the time from the switch to the motor (sim/safety/delays.py)
LATE = (0.005, 0.010, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150, 0.200, 0.300)  # s
BASE_V = (0.20, 0.20, 0.18, 0.16, 0.14, 0.12, 0.10, 0.08, 0.06, 0.04)  # m/s, skirt with 15 mm of give, brakes at 2 m/s2 with 60 N at most
ARM_LATE = (0.005, 0.010, 0.020, 0.030, 0.050, 0.100, 0.200)
ARM_V = {10.0: (0.26, 0.24, 0.24, 0.22, 0.18, 0.10, 0.0), 5.0: (0.24, 0.22, 0.20, 0.18, 0.14, 0.10, 0.0)}  # by how hard the lift brakes, m/s2
MOUNT_LATE = (0.005, 0.010, 0.020, 0.030, 0.050, 0.060, 0.100)
MOUNT_V = (0.42, 0.38, 0.30, 0.24, 0.18, 0.16, 0.10)  # trips at 6 N, with 12 mm of plain foam under the arm, brakes at 10 m/s2 (sim/safety/lift_feel.py)
LIFT_BRAKE = 10.0  # m/s2: what the lift's firmware has to do on a touch. AhaRobot's 0.1 m/s2 is too slow at any speed

ARM_SIDE = 0.25  # m/s for a hand or forearm below LOW, whatever the delays: no switch there, and the arm is weak (sim/safety/swing.py)
START, START_M = 0.10, 0.30  # m/s, m: each time the base sets off
HAND_OUT = 0.05  # m/s of the base with a low hand out beyond the skirt, empty or carrying up to 1.5 kg (sim/safety/carry_push.py); 0.10 presses 22 to 36 N
HANDS_OUT = 0.03  # m/s if both hands hold what is low and out: each servo feels only half of a push. 15 to 19 N, if the servos show 1 N·m
LOW = 0.75  # m: what is higher can't meet a cat on the floor
WHEELS_N, LIFT_N = 175.0, 80.0  # the wheels need 175 N for a 1/2 in threshold at 0.18 m/s (sim/safety/side_cross.py); only a backup for dead switches
SERVO_FEEL, SERVO_LATE = 2.0, 0.05  # N·m more than expected on a shoulder or elbow while the base moves, and s between readings. Guesses
HOLD_N = 150.0  # the wheels while they stand still: about what the tyres grip with (estimated), and the motors can give 200 N
CAT, BODY = 3.0, 0.33  # m/s it may set off with; m from its middle to its nose, and some for the measurement
BASE_BRAKE, ARM_BRAKE = 1.5, 3.0  # m/s2, for stopping before contact


def _worst(steps):
    return sum(v[1] for v in steps.values()) / 1000


@dataclass(frozen=True)
class Limits:
    watch: str
    touch_base: float  # s, worst case
    touch_arm: float
    sight: float  # s, how old the last sighting gets, 1 time in 1000
    act: float
    base: float  # m/s with the cat near or not in view
    arm_down: float
    arm_side: float = ARM_SIDE
    start: float = START
    hand_out: float = HAND_OUT

    @property
    def react(self):
        """s from when a cat sets off until the robot begins to brake, at worst."""
        return self.sight + self.act

    def far_enough(self, v, brake=BASE_BRAKE):
        """How far (m) the cat has to be for something at v m/s to stand still before it can arrive."""
        return BODY + CAT * (self.react + v / brake)

    def speed_at(self, gap, brake=BASE_BRAKE):
        """The other way round: m/s allowed with the cat `gap` m away. Never below what a touch allows."""
        return max(0.0, brake * ((gap - BODY) / CAT - self.react))


def measured():
    path = Path(os.environ.get("HOMEBOT_DELAYS") or FILE)
    try:
        return json.loads(path.read_text())
    except OSError:
        return {}


def limits(watch: str | None = None, data: dict | None = None) -> Limits:
    """watch: which cat watch the robot has, as in $HOMEBOT_CAT_WATCH. data: measured delays, instead of the file's."""
    watch = os.environ.get("HOMEBOT_CAT_WATCH", "") if watch is None else watch
    data = measured() if data is None else data
    mount = os.environ.get("HOMEBOT_ARM_FEEL", "") == "mount"
    base, arm = ({**TOUCH[k], **data.get(k, {})} for k in ("touch_base", "touch_mount" if mount else "touch_arm"))
    if mount and "load cells and amplifier" not in data.get("touch_mount", {}):  # a measured delay counts more than the chip's name
        arm["load cells and amplifier"] = AMPLIFIERS[os.environ.get("HOMEBOT_AMPLIFIER") or data.get("amplifier", "hx711")]
    look = data.get("look", {}).get(watch, LOOK[watch])
    tb, ta = _worst(base), _worst(arm)
    brake = float(data.get("lift_brake", LIFT_BRAKE))
    row = np.zeros(len(ARM_LATE)) if brake < 5.0 else np.array(ARM_V[10.0 if brake >= 10.0 else 5.0])
    if mount:
        down = float(np.interp(ta, MOUNT_LATE, MOUNT_V)) if ta <= MOUNT_LATE[-1] and brake >= 10.0 else 0.0
    else:
        down = float(np.interp(ta, ARM_LATE, row)) if ta <= ARM_LATE[-1] else 0.0
    return Limits(watch, tb, ta, float(look[-1]), _worst({**ACT, **data.get("act", {})}),
                  base=round(min(float(np.interp(tb, LATE, BASE_V)), 0.2) if tb <= LATE[-1] else 0.0, 3), arm_down=round(down, 3))


def main():
    for name, steps in {**TOUCH, "touch, if the computer had to pass it on": VIA_COMPUTER, "act, after the computer has decided": ACT}.items():
        print(f"{name}: usually {sum(v[0] for v in steps.values()):.0f} ms, at worst {1000 * _worst(steps):.0f} ms")
        for k, (a, b) in steps.items():
            print(f"    {k:32} {a:g} to {b:g} ms")
    print("arm down with force sensors at the mount, by their amplifier:", ", ".join(
        f"{a} {np.interp((_worst(TOUCH['touch_mount']) - 0.05 + t[1] / 1000), MOUNT_LATE, MOUNT_V):.2f} m/s" for a, t in AMPLIFIERS.items()))
    for w in LOOK:
        L = limits(w)
        print(f"watch {w or 'default'!r}: base {L.base} m/s and arm down {L.arm_down} m/s with the cat near or not in view; sees and reacts within {L.react:.2f} s; "
              f"full speed (base 0.4 m/s) with the cat {L.far_enough(0.4):.1f} m away, hand at 0.5 m/s {L.far_enough(0.5, ARM_BRAKE):.1f} m")


if __name__ == "__main__":
    main()
