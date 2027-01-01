"""Handle and trigger for using AhaRobot's own gripper by hand.

Four printed parts: body (grip and trigger guard in one piece), trigger, cover
(carries the servo driver) and a box for AprilTags on a small plate.

    python -m robot.cad.handheld.build                      # print files, 20 s
    python -m robot.cad.handheld.build --hand Astra.STEP    # also checks the fit with AhaRobot's hand, 40 s
    python -m robot.cad.handheld.build --hand Astra.STEP --pictures

Millimetres, in the frame of AhaRobot's hand (Link6 in Astra.STEP): z points
along the fingers, y towards the wrist camera, and z = 0 is the face that
normally turns against the wrist bearing. The body bolts there, with the same
four holes as the wrist motor's horn.
"""
import argparse
import math
from pathlib import Path

from build123d import (Align, Axis, Box, BuildPart, Compound, Cone, Cylinder, GeomType, Location, Plane, Polygon,
                       Pos, RegularPolygon, Rot, chamfer, export_step, export_stl, extrude, fillet, import_step)

HERE = Path(__file__).parent
OUT = HERE / "print"

# --- AhaRobot's hand and the Feetech servo, measured in Astra.STEP -----------
FLANGE_Y = 60.0                 # centre of the wrist's four M3 screws
FLANGE_HOLE = 7 / math.sqrt(2)  # they sit at (+-4.95, +-4.95) round it
SERVO = (45.3, 24.8)            # length, width
SERVO_HORN_TO_FRONT = 10.1      # horn axis to the near end of the case
SERVO_SCREWS = (8.3, 29.0)      # from the horn axis, along the case
SERVO_SCREW_Y = 10.2            # either side of it
SERVO_FACE_TO_HORN = 3.2        # horn's top above the face that is screwed down

# --- choices -----------------------------------------------------------------
LEFT, RIGHT = -21.0, 18.0       # the body's width; it is printed lying on RIGHT
WALL = 4.0                      # plate the trigger servo is screwed to
PIVOT = (17.0, -29.0)           # trigger axis (y, z)
TOP, BOTTOM = 37.7, 0.3         # of the part that holds the servo
BACK = -90.5
TRIGGER_REST, TRIGGER_TRAVEL = 8.0, 29.0    # degrees
STOP_R = 17.0                   # the stop peg's distance from the axis
GRIP_LENGTH, GRIP_DEPTH, GRIP_RAKE = 95.0, 32.0, 12.0
BUTTON_HOLE = 12.3              # for a 12 mm push button; --button changes it
TAG = 60.0                      # printed tag with its white border
TAP3, TAP2 = 2.7, 1.7           # holes that an M3 / M2 screw cuts its own thread in
CLEAR3, CLEAR2 = 3.4, 2.4


def box(x, y, z):
    """Box from (min, max) pairs."""
    return Pos(*(sum(v) / 2 for v in (x, y, z))) * Box(*(abs(v[1] - v[0]) for v in (x, y, z)))


def rod(d, axis, at, length):
    """Cylinder of diameter d from the point `at`, `length` along +axis (or -)."""
    c = Cylinder(d / 2, abs(length), align=(Align.CENTER, Align.CENTER, Align.MIN))
    turn = {"x": Rot(0, 90, 0), "y": Rot(-90, 0, 0), "z": Rot(0, 0, 0)}[axis]
    if length < 0:
        at = tuple(v + (length if a == axis else 0) for v, a in zip(at, "xyz"))
    return Pos(*at) * turn * c


def side(points, x):
    """Outline of (y, z) points, extruded between two x."""
    return Pos(min(x), 0, 0) * extrude(Plane.YZ * Polygon(*points, align=None), abs(x[1] - x[0]), dir=(1, 0, 0))


def servo_face_x():
    return RIGHT - WALL


def grip():
    shift = GRIP_LENGTH * math.tan(math.radians(GRIP_RAKE))
    front, back = BACK + GRIP_DEPTH, BACK
    g = side([(BOTTOM + 6, front + 1.3), (-GRIP_LENGTH, front - shift), (-GRIP_LENGTH, back - shift),
              (BOTTOM + 6, back + 1.3)], (-16, RIGHT))
    long = g.edges().filter_by(lambda e: abs(e.tangent_at(0.5).Y) > 0.9)
    g = chamfer([e for e in long if e.center().X > 0], 7)       # the bed side: 45 degrees prints without support
    long = g.edges().filter_by(lambda e: abs(e.tangent_at(0.5).Y) > 0.9 and e.center().X < -15)
    g = fillet(long, 10)
    end = g.faces().sort_by(Axis.Y)[0]
    return chamfer(end.edges(), 2)


def body(button=BUTTON_HOLE):
    py, pz = PIVOT
    b = box((LEFT, RIGHT), (BOTTOM, TOP), (BACK, 0))
    b = chamfer(b.edges().filter_by(Axis.X).group_by(Axis.Z)[0], 3)
    flange = box((-18, RIGHT), (BOTTOM, 78), (-14, 0))
    flange = chamfer(flange.edges().filter_by(Axis.Z).group_by(Axis.Y)[-1], 7)
    b = b + flange + side([(TOP - 0.1, -22), (TOP - 0.1, -13.9), (TOP + 8, -13.9)], (-18, RIGHT))
    b += box((LEFT, RIGHT), (-49, BOTTOM + 1), (-7.5, -4))                                 # finger guard
    b += side([(-49, -7), (-49, -73), (-44, -72), (-44, -7)], (-12, RIGHT))
    b += grip()
    # trigger servo, slid in from the left
    fx = servo_face_x()
    b -= box((LEFT - 1, fx), (py - SERVO[1] / 2 - .25, py + SERVO[1] / 2 + .25), (BACK + 3.5, pz + SERVO_HORN_TO_FRONT + .3))
    b -= box((fx - 1, fx + 1.5), (py - 7.5, py + 7.5), (pz - 35.5, pz - 9))               # raised middle of its face
    b -= rod(22, "x", (fx - 1, py, pz), WALL + 2)
    for dz in SERVO_SCREWS:
        for dy in (-SERVO_SCREW_Y, SERVO_SCREW_Y):
            b -= rod(CLEAR2, "x", (fx - 1, py + dy, pz - dz), WALL + 2)
            b -= Pos(RIGHT - 0.6, py + dy, pz - dz) * Rot(0, 90, 0) * Cone(1.2, 2.2, 1.21)
    # blind slot for the trigger's stop peg
    for i in range(33):
        a = math.radians(-TRIGGER_TRAVEL * i / 32)
        b -= rod(6.6, "x", (RIGHT + 1, py + STOP_R * math.sin(a), pz + STOP_R * math.cos(a)), -5.3)
    # wrist pattern: recess for the hand's boss, M3x20 from the hand, nuts from behind
    b -= rod(19.6, "z", (0, FLANGE_Y, 1), -6.2)
    for x in (-FLANGE_HOLE, FLANGE_HOLE):
        for y in (-FLANGE_HOLE, FLANGE_HOLE):
            b -= rod(CLEAR3, "z", (x, FLANGE_Y + y, 1), -16)
            b -= Pos(x, FLANGE_Y + y, -15) * extrude(RegularPolygon(5.8 / math.sqrt(3), 6), 4.6)
    b -= rod(button, "z", (-2, py, BACK - 1), 6)
    b -= rod(TAP3, "x", (RIGHT + 1, TOP - 4.2, -74), -11)                                  # rubber band's post
    for y, z in COVER_SCREWS:
        b -= rod(TAP3, "x", (LEFT - 1, y, z), 11)
    for x, z in PLATE_SCREWS:
        b -= rod(TAP3, "y", (x, TOP + 1, z), -7.8)
    return b


COVER_SCREWS = [(TOP - 4.1, -8), (TOP - 4.1, -80), (7, -8)]
PLATE_SCREWS = [(x, z) for x in (-11.5, 8.5) for z in (-36, -68)]
BOARD = (19.0, -44.0)           # centre of the servo driver (y, z); 65 x 30 mm, holes 58 x 23


def trigger():
    """At rest. Turns about x through PIVOT; squeezing swings the pad back (-z)."""
    py, pz = PIVOT
    x0, x1 = RIGHT + 0.5, RIGHT + 5.0
    horn = servo_face_x() + SERVO_FACE_TO_HORN
    t = rod(25, "x", (x0, py, pz), x1 - x0) + rod(20, "x", (horn, py, pz), x1 - horn)
    a = math.radians(TRIGGER_REST)

    def at(down, fwd):          # point on the lever, along and across it
        return (py - down * math.cos(a) + fwd * math.sin(a), pz - down * math.sin(a) + fwd * math.cos(a))
    t += side([at(0, -12), at(0, 12), at(50, 5), at(50, -6)], (x0, x1))
    pad = side([at(26, 5), at(50, 5), at(50, -3), at(19, -3)], (-14, x1))
    pad = fillet(pad.edges().filter_by(Axis.X), 3)
    pad = fillet(pad.faces().sort_by(Axis.X)[0].edges(), 2)
    t += pad
    # stop peg in front of the axis, and the arm for the rubber band above it
    t += side([(py - 7, pz + 8), (py + 7, pz + 8), (py + 4.5, pz + STOP_R + 4.5), (py - 4.5, pz + STOP_R + 4.5)], (x0, x1))
    t += rod(6, "x", (x1, py, pz + STOP_R), -(x1 - RIGHT + 3.8))
    t += box((x0, x1), (py + 5, py + 16), (pz - 3, pz + 3)) + box((x0, x1), (py + 15.5, py + 19.5), (pz - 5.5, pz + 5.5))
    for dy, dz in ((7, 0), (-7, 0), (0, 7), (0, -7)):
        t -= rod(CLEAR3, "x", (horn - 1, py + dy, pz + dz), 12)
        t -= rod(6.2, "x", (horn + 4.4, py + dy, pz + dz), 12)
    t -= rod(7, "x", (horn - 1, py, pz), 12)            # the horn's own centre screw
    return t


def turned(shape, degrees):
    return Pos(0, *PIVOT) * Rot(degrees, 0, 0) * Pos(0, -PIVOT[0], -PIVOT[1]) * shape


def cover():
    c = box((LEFT - 3, LEFT), (BOTTOM, TOP), (BACK, -2))
    c = chamfer(c.edges().filter_by(Axis.X), 3)
    for dz in (-29, 29):
        for dy in (-11.5, 11.5):
            at = (LEFT - 2.9, BOARD[0] + dy, BOARD[1] + dz)
            c += rod(5.5, "x", at, -6.1)
            c -= rod(TAP2, "x", (at[0] - 7, *at[1:]), 8.5)
    for y, z in COVER_SCREWS:
        c -= rod(CLEAR3, "x", (LEFT - 4, y, z), 5)
    c -= box((LEFT - 4, LEFT + 1), (12, 26), (-77, -63))                    # cables
    for y in (11, 24):
        c -= box((LEFT - 4, LEFT + 1), (y, y + 4), (-83, -81))               # cable tie
    return c


TAG_AT = (-1.5, -54.0)          # centre of the tag box (x, z)
SKIRT = 12.0


def tag_plate():
    x, z = TAG_AT
    h = TAG / 2 - 2.5
    p = box((x - h, x + h), (TOP, TOP + 4), (z - h, z + h))
    for s in (-1, 1):
        p += box((x + s * h, x + s * (h - 7)), (TOP, TOP + 10), (z - h, z + h))
        for dz in (-16, 16):
            p -= rod(TAP3, "x", (x + s * (h + 1), TOP + 5.5, z + dz), -s * 9)
    for sx, sz in PLATE_SCREWS:
        p -= rod(CLEAR3, "y", (sx, TOP - 1, sz), 6)
    return p


def tag_box():
    x, z = TAG_AT
    h, t = TAG / 2, 2.2
    b = box((x - h, x + h), (TOP + .3, TOP + SKIRT + TAG), (z - h, z + h))
    b -= box((x - h + t, x + h - t), (TOP - 1, TOP + SKIRT + TAG - t), (z - h + t, z + h - t))
    for dz in (-16, 16):
        b -= rod(CLEAR3, "x", (x - h - 1, TOP + 5.5, z + dz), TAG + 2)
    return b


PARTS = {   # build function, how it lies on the bed
    "body": (body, Rot(0, 90, 0)),
    "trigger": (trigger, Rot(0, 90, 0)),
    "cover": (cover, Rot(0, 90, 0)),
    "tag_plate": (tag_plate, Rot(90, 0, 0)),
    "tag_box": (tag_box, Rot(-90, 0, 0)),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", help="AhaRobot's Astra.STEP (github.com/hilookas/astra_hardwares)")
    ap.add_argument("--button", type=float, default=BUTTON_HOLE, help="hole for the push button, mm")
    ap.add_argument("--pictures", action="store_true", help="with --hand: draw docs/img/handheld_*.png instead of checking")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    made = {}
    for name, (make, lie) in PARTS.items():
        s = make(a.button) if name == "body" else make()
        assert len(s.solids()) == 1 and s.is_valid, f"{name}: {len(s.solids())} solids"
        made[name] = s
        flat = lie * s
        bb = flat.bounding_box()
        flat = Pos(-bb.center().X, -bb.center().Y, -bb.min.Z) * flat
        export_stl(flat, str(OUT / f"{name}.stl"), 0.05, 0.3)
        print(f"{name:10s} {bb.size.X:5.0f} x {bb.size.Y:3.0f} x {bb.size.Z:3.0f} mm on the bed, {s.volume / 1000:5.1f} cm3")
    export_step(Compound(children=[Compound(s.wrapped, label=n) for n, s in made.items()]), str(HERE / "handheld.step"))
    if a.hand:
        from . import check
        (check.pictures if a.pictures else check.main)(made, a.hand)


if __name__ == "__main__":
    main()
