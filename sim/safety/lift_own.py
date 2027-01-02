"""What keeps our own base's loaded left arm from dropping when the power fails and a part has gone bad. Calculated, nothing measured.

    python sim/safety/lift_own.py      # 15 s: the ways compared, the right arm's margin, and the robot's own test at start-up

Uses lift_drop.py's model of a stepper with shorted windings. Weights are our own base's (robot/own/sizes.toml); each arm is being
lowered at 0.3 m/s when the power goes. Friction isn't known: 3 N is low for two rail blocks, a belt and two bearings, 10 N a guess for it.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lift_drop as d  # noqa: E402

LEFT, RIGHT, HAND = 4.55, 3.65, 1.5  # kg moving, and what the hand may hold
PLAIN = dict(nm=3.0, L=3.4e-3, R=0.88)  # 23HE45-4204S, both lifts at first
BRAKED = dict(nm=4.2, L=3.6e-3, R=0.90, brake=2.8)  # 23HS45-4204D-B280: 4.2 N m by its page, and a spring brake of 2.8 N m
WAYS = {
    "relay and 4.7 ohm only": {}, "10 ohm": dict(ohm=10.0), "2.2 ohm": dict(ohm=2.2), "pulley with 14 teeth": dict(teeth=14), "pulley with 12 teeth": dict(teeth=12),
    "post 0.4 kg lighter": dict(lighter=0.4), "counterweight, 2 kg": dict(weight=2.0), "spring, 26 N": dict(spring=25.9),
    "brake, 2 N m, on the same motor": dict(brake=2.0), "motor with a brake (chosen)": BRAKED, "the same, its brake worn out": {**BRAKED, "brake": 0.0},
}
FAULTS = {"all good": {}, "motor 15% weak": dict(weak=0.85), "motor 30% weak": dict(weak=0.7), "relay stuck": dict(stuck=True)}


def fall(a):
    """lift_drop.drop for one way with one fault."""
    kg, friction, v0, travel, o = a
    o = {**PLAIN, **o}
    d.KT, d.L, d.R = o["nm"] / np.sqrt(2) / 4.2 * o.get("weak", 1.0), o["L"], o["R"]
    d.RADIUS = o.get("teeth", 15) * 0.005 / 2 / np.pi
    lift = o.get("spring", 0.0) / d.G  # a spring carries weight but still leaves its mass to be stopped
    d.ROTOR = 8e-5 / d.RADIUS**2 + lift
    brake = (o["brake"] / d.RADIUS, 0.05) if o.get("brake") else None
    return d.drop(kg - o.get("lighter", 0.0) - lift, friction, short=None if o.get("stuck") else o.get("ohm", 4.7), brake=brake, v0=v0, travel=travel, balance=o.get("weight", 0.0))


def say(r):
    t, y, fast, end = r
    return f"stops in {100 * y:.0f} cm" if t is None else f"{'FALLS' if fast > 1 else 'sinks'}, {end:.2f} m/s"


def main():
    with ProcessPoolExecutor() as pool:
        for what, kg, ways in (("Left arm, 1.5 kg in the hand, 3 N of friction", LEFT + HAND, WAYS), ("Right arm, the same", RIGHT + HAND, dict(list(WAYS.items())[:1]))):
            got = list(pool.map(fall, [(kg, 3.0, 0.3, 1.49, {**w, **f}) for w in ways.values() for f in FAULTS.values()]))
            print(f"\n{what}\n| Way | " + " | ".join(FAULTS) + " |\n|" + " --- |" * (len(FAULTS) + 1))
            for i, w in enumerate(ways):
                print(f"| {w} | " + " | ".join(say(r) for r in got[i * len(FAULTS) : (i + 1) * len(FAULTS)]) + " |")
        print("\nTest at start-up: let go 3 cm above the home switch, hand empty, brake held open. Seconds until the switch, at 3 and 10 N of friction")
        for what, kg, way in (("right", RIGHT, {}), ("left", LEFT, {**BRAKED, "brake": 0.0})):
            for f, k in FAULTS.items():
                r = list(pool.map(fall, [(kg, fr, 0.0, 0.03, {**way, **k}) for fr in (3.0, 10.0)]))
                print(f"{what:6}{f:16}{r[0][0]:.2f} to {r[1][0]:.2f} s, arrives at {r[0][3]:.2f} m/s at most")


if __name__ == "__main__":
    main()
