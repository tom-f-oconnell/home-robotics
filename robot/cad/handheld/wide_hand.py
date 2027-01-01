"""Racks and gear that let AhaRobot's gripper open to 18 cm on 250 mm rails, if the bowl test calls for it.

    python -m robot.cad.handheld.wide_hand                      # print files
    python -m robot.cad.handheld.wide_hand --hand Astra.STEP    # also the fit and mesh check, 2 min

20 teeth instead of 18, so that 9 cm of travel stays within one turn of the servo. Same module (1.5),
pressure angle (20 degrees), screw holes and servo horn as the stock parts. Frame as in build.py.
"""
import argparse
import math

from build123d import Compound, Pos, Rot, export_step, export_stl

from .build import HERE, OUT, box, rod
from .pads import parts, up

MODULE, TEETH, ANGLE = 1.5, 20, math.radians(20)
GEAR_Z = 47.0                   # the servo's axis
R = MODULE * TEETH / 2
TRAVEL = 90.0
SLACK = 0.12                    # taken off each tooth's width, for printing
PITCH = math.pi * MODULE
RACK_X = (-TRAVEL - 10.2, 24.0)
HORN = 7.0                      # the horn's four screws sit this far from its axis


def involute(r_base, r):
    t = math.sqrt(max(0.0, (r / r_base) ** 2 - 1))
    return t - math.atan(t)


def gear():
    """A tooth points straight down (-z) at its rest angle, in the racks' gap at x = 0."""
    rb, ra, rf = R * math.cos(ANGLE), R + MODULE, R - 1.25 * MODULE
    half = (PITCH / 2 - SLACK) / 2 / R + involute(rb, R)
    pts = []
    for k in range(TEETH):
        c = -math.pi / 2 + 2 * math.pi * k / TEETH
        rs = [max(rb, rf) + (ra - max(rb, rf)) * i / 7 for i in range(8)]
        side = [(half - involute(rb, r), r) for r in rs]
        side = [(side[0][0], rf)] + side
        pts += [(r * math.cos(c - a), r * math.sin(c - a)) for a, r in side]
        pts += [(r * math.cos(c + a), r * math.sin(c + a)) for a, r in reversed(side)]
    g = Pos(0, 0, GEAR_Z) * up(pts, (-7, -1)) + rod(18, "y", (0, -1.01, GEAR_Z), 1.81)
    g -= rod(6, "y", (0, -8, GEAR_Z), 10)
    for x, z in ((HORN, 0), (-HORN, 0), (0, HORN), (0, -HORN)):     # M3x8, heads sunk
        g -= rod(3.2, "y", (x, -8, GEAR_Z + z), 10) + rod(6, "y", (x, -8, GEAR_Z + z), 4.4)
    return g


def rack():
    """The left finger's, teeth up. The right one is the same part, turned half round the servo's axis."""
    line = GEAR_Z - R                       # pitch line
    top, root = line + MODULE, line - 1.25 * MODULE
    b = box(RACK_X, (-8, 0), (25, root))
    t = math.tan(ANGLE)
    k = math.ceil((RACK_X[0] + 1.3) / PITCH - 0.5)
    while (x := (k + 0.5) * PITCH) < 9:
        h = (PITCH / 2 - SLACK) / 2
        b += up([(x - h - 1.25 * MODULE * t, root - .01), (x + h + 1.25 * MODULE * t, root - .01),
                 (x + h - MODULE * t, top), (x - h + MODULE * t, top)], (-8, 0))
        k += 1
    for x in (13, 21):                      # M2 inserts from the finger's side, as in the stock rack
        b -= rod(3.2, "y", (x, -8.01, 28), 3) + rod(2.2, "y", (x, -8.01, 28), 9)
    return b


def half_turn(shape):
    return Pos(0, 0, GEAR_Z) * Rot(0, 180, 0) * Pos(0, 0, -GEAR_Z) * shape


def check(path):
    """Turns the gear through the whole travel: teeth may touch but not cut into each other."""
    from .check import load_hand, overlap
    hand, _ = load_hand(path)
    fixed = {n: s for n, s in hand.items() if n[0] == "6" and "Rail" not in n and "Gear" not in n}
    for z in (7, 80):
        fixed[f"250 mm rail at {z}"] = box((-125, 125), (-4.8, 0), (z, z + 7))
    g, left, made = gear(), rack(), parts()
    right = half_turn(left)
    bad = []

    def test(a, p, b, q, allowed=0.5):
        v = overlap(p, q)
        if v > allowed:
            bad.append((a, b, round(v, 1)))
    for n, s in fixed.items():
        test("gear", g, n, s)
    for d in (0, 0.25 * PITCH, 0.5 * PITCH, 30, 60, TRAVEL - 0.25 * PITCH, TRAVEL):
        # the lower rack moves to +x, so the gear's bottom does too
        turned = Pos(0, 0, GEAR_Z) * Rot(0, -math.degrees(d / R), 0) * Pos(0, 0, -GEAR_Z) * g
        a, b = Pos(d, 0, 0) * left, Pos(-d, 0, 0) * right
        test(f"gear at {d:.1f}", turned, "left rack", a)
        test(f"gear at {d:.1f}", turned, "right rack", b)
        nudge = PITCH / 4                   # out of step, they must clash, or the check proves nothing
        assert overlap(turned, Pos(d + nudge, 0, 0) * left) > 5, "the teeth don't reach each other"
        moving = [("left rack", a), ("right rack", b)]
        moving += [(f"{n} {s}", Pos(sgn * d, 0, 0) * made[f"{n}_{s}"]) for n in ("pad_base", "pad_tip_near") for s, sgn in (("l", 1), ("r", -1))]
        for n, s in moving:
            for m, q in fixed.items():
                test(f"{n} at {d:.1f}", s, m, q)
        for n, s in moving[:2]:
            for m, q in moving[2:]:
                test(f"{n} at {d:.1f}", s, m, q)
    print("overlaps:", bad or "none")
    ends = 28.3 + TRAVEL
    print(f"  carriages reach {ends:.0f} mm from the middle, the rail 125")
    print(f"  the gear turns {math.degrees(TRAVEL / R):.0f} degrees; the grip is {27 / (2 * R):.0%} of the stock gear's")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", help="AhaRobot's Astra.STEP (github.com/hilookas/astra_hardwares)")
    a = ap.parse_args()
    made = {"wide_gear": gear(), "wide_rack": rack()}
    for name, s in made.items():
        assert len(s.solids()) == 1 and s.is_valid, f"{name}: {len(s.solids())} solids"
        flat = Rot(90 if name == "wide_gear" else -90, 0, 0) * s    # the gear on its flat side, the rack on its back
        bb = flat.bounding_box()
        export_stl(Pos(-bb.center().X, -bb.center().Y, -bb.min.Z) * flat, str(OUT / f"{name}.stl"), 0.02, 0.2)
        print(f"{name:10s} {bb.size.X:4.0f} x {bb.size.Y:3.0f} x {bb.size.Z:3.0f} mm on the bed, {s.volume / 1000:4.1f} cm3")
    export_step(Compound(children=[Compound(s.wrapped, label=n) for n, s in made.items()]), str(HERE / "wide_hand.step"))
    if a.hand:
        check(a.hand)


if __name__ == "__main__":
    main()
