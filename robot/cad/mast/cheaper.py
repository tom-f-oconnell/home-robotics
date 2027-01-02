"""Two ways to save, checked against the design as drawn: one lift for both arms, and a smaller battery. Nothing is measured.

    python -m robot.cad.mast.cheaper           # a few seconds
    python -m robot.cad.mast.cheaper --drop    # also how the shared lift falls when power goes, 1 min

README.md (Cheaper choices) has the prices and what follows from this.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ...own import sizes as own
from . import sizes as S
from . import tipping

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "sim" / d) for d in ("lift_drive", "safety")]
import compare  # noqa: E402

G, R = 9.81, 0.075 / 2 / np.pi  # 75 mm a turn
MOTOR = {**compare.STEPPER}  # 3 N m at 4.2 A, as chosen
SHARED_CARRIAGE = 1.3  # kg, one wide plate with four blocks or two; a guess, not drawn
WATTS = {"as estimated so far": 113, "with lift drivers that save current": 77}  # sim/power: 40 W of the 113 is the two lift motors at full current; sim/lift_drive: a few with the TMC5160
# name: (Wh, kg, A continuous)
BATTERIES = {"24 V 50 Ah (now)": (1280, 9.6, 50), "two 12 V 30 Ah": (768, 6.0, 30), "two 12 V 20 Ah": (512, 4.1, 20)}


def moving():
    """{name: kg} that one motor moves."""
    left, right = own.on_carriage("l"), own.on_carriage("r")
    return {"left arm alone, loaded": left + tipping.CARRIAGE_KG + 1.5, "both arms, empty": left + right + SHARED_CARRIAGE, "both arms, loaded": left + right + SHARED_CARRIAGE + 3.0}


def lift():
    for name, kg in moving().items():
        up = kg * G + compare.FRICTION * (2 if "both" in name else 1)
        peak = 3.0 / R  # its holding torque; it has less at speed
        stop = (peak + compare.FRICTION - kg * G) / kg
        print(f"{name:24} {kg:4.1f} kg: {kg * G * R:.2f} N m to hold, {up * R:.2f} to go up, of 3.0; fastest up {compare.top_speed(MOTOR, up):.2f} m/s; "
              f"at most {stop:.1f} m/s2 to stop on the way down; {0.5 * kg * 0.35**2:.2f} J and {kg * 0.35:.1f} kg m/s at 0.35 m/s")


def fall(a):
    import lift_drop as d
    kg, ohm, friction, weak = a
    d.KT *= weak
    *_, fast, _ = d.drop(kg, friction, short=ohm, v0=0.3)
    return f"{kg:.1f} kg, {ohm} ohm, friction {friction} N, motor {weak:.0%}: fastest {fast:.2f} m/s"


def battery():
    for name, (wh, kg, amps) in BATTERIES.items():
        hours = ", ".join(f"{0.8 * wh / w:.1f} h {k}" for k, w in WATTS.items())
        for plates in (S.PLATES, S.PLATES + 2, S.PLATES + 4):
            items = {k: list(v) for k, v in tipping.parts(plates).items()}
            items["battery"][0] = kg
            t = {}
            for n, d in list(tipping.WAYS.items())[:3]:
                all_ = [tuple(v) for v in items.values()] + [p for s in "lr" for p in tipping.arm_parts(s, d, 1.0, 1.5)]
                M, c = tipping.total(all_)
                t[n] = tipping.margins(c, d)[1]
            print(f"{name:18} {wh} Wh, {amps} A, {plates} plates, {M:.0f} kg: falls at " + ", ".join(f"{k} {v:.1f}" for k, v in t.items()))
        print(f"{'':18} {hours}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drop", action="store_true")
    a = ap.parse_args()
    lift()
    if a.drop:
        kg = moving()["both arms, loaded"]
        with ProcessPoolExecutor() as pool:
            print("\n".join(pool.map(fall, [(m, o, f, w) for m in (moving()["both arms, empty"], kg) for o in (2.2, 4.7) for f in (0, 10) for w in (1.0, 0.85)])))
    battery()


if __name__ == "__main__":
    main()
