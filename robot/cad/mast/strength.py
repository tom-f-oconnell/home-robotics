"""Whether the parts are strong enough: hand formulas, each with its load and its limit. Nothing is measured.

    python -m robot.cad.mast.strength

Loads (requirements.md): in use; a jolt, twice that; rolling over an edge, three times the robot's weight; and a crash, 200 N level
at the left hand with the lift at the top, where it has the longest lever.
"""

from __future__ import annotations

import math

from . import sizes as S
from . import tipping
from .beams import square_tube

G = 9.81
ALU, ALU_BAR, MILD = 240.0, 160.0, 250.0  # yield, MPa: 6061-T6, 6063 profile, steel bar
CRASH, JOLT = 200.0, 3.0


def rows():
    m, _ = tipping.robot(None)
    tube = square_tube(S.TUBE / 1000, S.WALL / 1000)
    W = tube.Iy / (S.TUBE / 2000) * 1e9  # mm3
    top = S.CARRIAGE_Z0 + S.TRAVEL + 450
    foot = 145.0
    out = []
    add = lambda what, load, v, lim, unit, why: out.append((what, load, v, lim, unit, why))  # noqa: E731
    add("Mast, bending where the struts meet it", "crash", CRASH * (top - S.STRUT_TOP[2]) / W, ALU, "MPa", "6061-T6")
    a, b = S.STRUT_TOP, S.STRUT_FOOT
    L = math.dist(a, b)
    push = CRASH * (top - foot) / (a[2] - foot) / 2 * L / abs(a[0] - b[0])
    add("Strut, pushed along its length", "crash, forwards", push, math.pi**2 * 69e3 * 7e3 / L**2, "N", "buckling of a 20 x 20 mm bar")
    add("Strut's rod ends, M6", "crash, forwards", push, 4000, "N", "a low figure for cheap ones; look yours up")
    M = CRASH * (top - foot)  # N mm, sideways, as if the struts didn't help
    add("Mast's foot bolts on the tube's wall", "crash, sideways", M / 120 / 2 / (2 * S.WALL * 8), 1.5 * ALU, "MPa", "two rows 120 mm apart; bearing")
    r = math.hypot(57, 15)
    add("Foot plate to front beam, per screw", "crash, sideways", M / 4 / r, 3000, "N", "an M8 T-nut's hold in a light profile: a guess, test it")
    add("Front beam, bending", "crash, sideways", M / S.CROSS_L * (S.CROSS_L / 2 - 57) / 6550, ALU_BAR, "MPa", "3060 on edge")
    pair = (S.BLOCK_L + S.BLOCK_GAP) / 1000
    rail = 80 / pair / 2
    add("Rail screws M5, pulled out of the tube's wall", "80 N m on a carriage", rail, 4500, "N", "two screws share it; thread in 3.2 mm of 6061")
    roll = 30 / 0.006 / 3
    add("Rail screws M5, arm pushed forwards", "30 N m, a crash", roll, 4500, "N", "three screws share it")
    add("Tube's wall under the rail", "30 N m, a crash", 6 * (30 / 0.15 / 2) / (S.WALL / 1000) ** 2 / 1e6, ALU, "MPa", "a strip 150 mm long, clamped at the corners")
    wheel = m * G * 0.67 / 2 * JOLT
    arm = S.WHEEL_Y - (S.RAIL_Y + 15 + S.T)
    bend = wheel * arm + 300 * S.WHEEL_R
    add("Wheel motor's axle, bending", f"{JOLT:.0f} times the weight and 300 N sideways", bend / (math.pi * S.AXLE_D**3 / 32 * 0.8), 350, "MPa", "a fifth taken off for its flat and hollow; its steel is a guess")
    add("Wheel plate's screws", "the same", (wheel * (S.WHEEL_Y - S.RAIL_Y) + 300 * S.WHEEL_R) / 30 / 2, 3000, "N", "M8, 30 mm apart up and down")
    add("Axle clamp, turning", "10 N m, the motor's peak", 10.0, 2 * 0.15 * 8000 * S.AXLE_D / 2000 * 1.0, "N m", "one M6 at 8 kN; the axle's flat against a set screw comes on top")
    w = 11.3 * G * JOLT / 2
    span = (S.CROSS_X[0] - 15) - (S.CROSS_X[1] + 15)
    add("Battery's hangers, bending", "3 times the weight", w * (span / 4 - S.BATTERY[0] / 8) / (S.HANGER_W * S.HANGER_T**2 / 6), MILD, "MPa", "1/8 x 1-1/2 in mild steel")
    add("Side rail 3030, bending", "3 times the weight", m * G * JOLT / 2 * 500 / 8 / 1830, ALU_BAR, "MPa", "as if all the weight were spread along it")
    belt = 4.7 * (G + 10) + 10
    add("Belt, HTD 5M, 10 mm", "stop on a touch, 10 m/s2", belt, 468, "N", "polyurethane with aramid cords; rubber ones hold less, so ask")
    radial = 2 * 130.0
    add("Motor's bearing, sideways", "belt at 130 N a side", radial * (52 - S.BELT_X) / 102, 75, "N", "the front bearing takes the rest")
    add("Front bearing KFL000", "the same", radial * (S.BELT_X + 50) / 102, 1960, "N", "its static rating")
    return out


def main():
    for what, load, v, lim, unit, why in rows():
        print(f"{what:48} {load:42} {v:6.0f} of {lim:5.0f} {unit:4} {lim / v:5.1f}x  ({why})")


if __name__ == "__main__":
    main()
