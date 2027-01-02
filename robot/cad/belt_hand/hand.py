"""Our own robot hand: two fingers on opposite runs of a toothed belt.

    python -m robot.cad.belt_hand.hand               # checks, print files, STEP, weights; about 2 min
    python -m robot.cad.belt_hand.hand --pictures    # also docs/img/belt_hand*.png

Drawn from requirements.md and makers' data sheets only. See README.md for where the design comes from.

Millimetres. Origin where the wrist's axes meet, in the middle of the hand: z out through the fingers, y the way they open,
x towards the wrist's roll axis, which is ROLL_X away. The fingertips' working point is at z = TCP_Z. Half a turn about z puts
one finger on the other: they are the same part.

How it works: the servo turns a toothed pulley at one end of the body. The belt runs round it and an idler at the other end. One finger
is clamped to the run on the +x side, the other to the run on the -x side, so they move the same distance in opposite directions.
Each finger rides on two carriages, 64 mm apart, on a rail of its own. The rails lie back to back on a flat spine.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

from build123d import Compound, Cone, Pos, Rot, chamfer, export_step
from cad_build import checks
from cad_build.geom import box, cyl_x, cyl_y, cyl_z, prism_xy, prism_xz, prism_yz

HERE = Path(__file__).resolve().parent
OUT = HERE / "print"
IMG = HERE.parents[2] / "docs" / "img"

# --- where things have to be (requirements.md) ----------------------------------------------------
TCP_Z, ROLL_X = 195.0, 72.0
TIP_Z = TCP_Z + 15.0                                # the chores count on fingertips 15 mm beyond the point they aim
OPEN = 126.0                                        # between the pads, fully open
WRIST_Z, NECK = 30.0, 14.0                           # the wrist horn's outer face, which the arm has to bring here, and the room above it

# --- bought parts, from their makers' drawings ------------------------------------------------------
RAIL_L, RAIL_W, RAIL_H, RAIL_PITCH = 150.0, 7.0, 4.8, 15.0          # MGN7
CAR_W, CAR_L, CAR_H, CAR_GAP, CAR_B, CAR_C = 17.0, 22.5, 8.0, 1.5, 12.0, 8.0     # MGN7C: holes B across, C along, M2 x 2.5 deep
SERVO_L, SERVO_W, SERVO_H, SERVO_AXIS = 45.22, 24.72, 32.0, 10.11   # STS3215: case between its faces; axis from the case's end
SERVO_BOSS = 1.5                                    # low bosses on both faces, so 35 mm in all
SERVO_BOTTOM = (8.3, 32.75, 10.25)                  # M2 holes in the bottom: two distances from the axis, and half their spacing across
HORN_FACE, HORN_D, HORN_T, HORN_PCD = 18.625, 19.95, 4.5, 14.0      # the horn's outer face from the case's middle; four M3
PITCH, BELT_W, BELT_BODY, TOOTH_H, PLD = 3.0, 9.0, 1.2, 1.2, 0.381  # HTD 3M belt, 9 mm
TAG_CARD, TAG_T = 30.0, 0.4

# --- choices ----------------------------------------------------------------------------------------
TEETH, BELT_TEETH = 25, 108
R_PITCH = TEETH * PITCH / 2 / math.pi
R_LAND = R_PITCH - PLD                              # the pulley's outside, and the belt's inside between its teeth
AXIS_Y = (BELT_TEETH * PITCH / 2 - math.pi * R_PITCH) / 2            # both pulleys' distance from the middle
FLANGE_R = 13.2
SEAT, SPINE = 3.0, 3.5                              # half the spine's thickness under the rails, and elsewhere
FACE = SEAT + CAR_H                                 # the carriages' mounting faces
PLATE = 5.0                                         # the finger's plate on them
OUTER = FACE + PLATE
BASE = 32.0                                         # between a finger's two carriages... half of it
CAR_MID = -31.5                                     # their middle from the pad's face
RAIL_Z = 112.0
BELT_Z = 90.5
SERVO_Z = BELT_Z - 5.875 - HORN_FACE                # the case's middle; the horn's face carries the pulley
END, WALL = 76.0, 2.6                               # the body's inside end, and the end walls
SHELL = 15.6                                        # the shells' outside
Z0, Z1 = 47.0, 83.6                                 # the box below the belt
PALM = 123.0
PAD_T, PAD_W, PAD_L = 3.2, 30.0, 50.0
BLADE = ((124.0, 9.3), (150.0, 8.6), (TIP_Z, 3.2))  # the finger's thickness along its length
BLADE_X0 = -15.0
SIDE_A = (-67.5, -37.5, -7.5, 22.5, 52.5)           # rail screws; the other rail's are mirrored, so no two meet inside the spine
BOLTS = ((-21.0, 53.0), (-21.0, 77.0), (25.0, 53.0), (25.0, 77.0))   # M3 right through: wrist arm, both shells and the spine
BOLTS_END = ((66.0, 53.0), (66.0, 68.0))            # M3 through the shells and the spine only
TAG_Y, TAG_Z = 44.6, 65.3
TENSION_Z = 78.5
CAMERA = (37.5, 116.0, 30.0, 20.0)                  # lens x and z, its lean towards the tips (degrees), and the lens in front of its board
CAMERA_HOLES, CAMERA_SCREW = (28.0, 34.0), (38.0, 56.0)
COVER_Y, COVER_Z = (-69.5, 71.5), 77.5
RISER = (48.0, 60.5, 64.0)                          # the step in the wrist arm: x from, to, and its top
M2, M3 = 2.4, 3.4                                   # clearance holes
M2_INSERT, M3_INSERT = 3.2, 4.0                     # holes for heat-set inserts, 3 and 4 mm long


def cone_x(r0, r1, x0, x1, y, z):
    """Countersink along x."""
    return Pos((x0 + x1) / 2, y, z) * Rot(0, 90, 0) * Cone(r0, r1, x1 - x0)


def turned(shape):
    """Half a turn about z: what belongs to the other finger."""
    return Rot(0, 0, 180) * shape


def opened(shape, opening):
    return Pos(0, opening / 2, 0) * shape


def pulley_groove(angle, r=R_LAND, z0=0.0, z1=100.0):
    """One HTD 3M groove (1.9 wide, 1.28 deep, round bottom), widened by 0.1 for printing."""
    g = cyl_z(0.96, z0, z1, r - 0.34) + box(r - 0.34, r + 0.5, -0.96, 0.96, z0, z1)
    return Rot(0, 0, math.degrees(angle)) * g


def toothed(z0, z1):
    b = cyl_z(R_LAND, z0, z1)
    cut = [pulley_groove(2 * math.pi * k / TEETH, z0=z0 - 1, z1=z1 + 1) for k in range(TEETH)]
    return b - cut


# --- printed parts ------------------------------------------------------------------------------------
def spine():
    """Flat plate that everything hangs on. Printed lying down; the rails sit in shallow grooves on both faces."""
    s = box(-SPINE, SPINE, -END, END, Z0 + 3.2, PALM - 2.0)
    for side in (-1, 1):
        s -= box(min(side * SEAT, side * 9), max(side * SEAT, side * 9), -RAIL_L / 2 - 0.2, RAIL_L / 2 + 0.2, RAIL_Z - RAIL_W / 2 - 0.05, RAIL_Z + RAIL_W / 2 + 0.05)
        for y in SIDE_A:                            # M2 inserts, 3 mm long, from this side only
            s -= cyl_x(M2_INSERT / 2, *sorted((side * SEAT, 0)), side * y, RAIL_Z)
            s -= cyl_x(1.1, *sorted((side * 0.1, -side * 2.2)), side * y, RAIL_Z)
    y = -AXIS_Y - SERVO_AXIS
    s -= box(-9, 9, -END - 1, y + SERVO_L + 0.25, Z0, SERVO_Z + SERVO_H / 2 + SERVO_BOSS + 0.3)
    s -= box(-9, 9, -END - 1, -AXIS_Y + FLANGE_R + 1.0, SERVO_Z + SERVO_H / 2 - 1, BELT_Z + 11.5)
    s -= box(-9, 9, 44.5, END + 1, 73.5, BELT_Z + 11.5)                     # the idler's slide
    s -= box(-9, 9, -15, 19, 54.5, 79.5) + box(-9, 9, 31, 60, Z0, 65.5)      # only weight: the shells carry here
    for y in (-32.0, 2.0):
        s -= prism_yz([(y - 9, 86), (y + 9, 86), (y + 9, 92), (y + 3, 98), (y - 3, 98), (y - 9, 92)], -9, 9)
    for y, z in BOLTS + BOLTS_END:
        s -= cyl_x(M3 / 2, -9, 9, y, z)
    for y in (-45.0, 45.0):                         # the palm strip's screws
        s -= cyl_z(M2_INSERT / 2, PALM - 5.2, PALM, 0, y)
    for e in (-1, 1):                               # the end walls' screws
        s -= cyl_y(M3_INSERT / 2, *sorted((e * (END - 5), e * (END + 1))), 0, 105.2)
    return s


def shell(side):
    """Half of the box round the servo, with half of both end walls. side -1 is the plain one, +1 carries the wrist arm."""
    x = lambda a, b: sorted((side * a, side * b))  # noqa: E731
    e = END + WALL
    s = box(*x(SPINE, SHELL), -e, e, Z0, Z1)
    s -= box(*x(SPINE - 1, SHELL - 1.8), -END, END, Z0 + 1.8, Z1 + 1)       # open towards the spine and the belt
    for f in (-1, 1):                               # half of each end wall, up past the carriages, which it stops
        s += box(*x(0.1, SHELL), *sorted((f * END, f * e)), Z0, PALM - 2.0)
    y0 = -AXIS_Y - SERVO_AXIS
    body = box(-SERVO_W / 2 - 0.1, SERVO_W / 2 + 0.1, y0 - 0.15, y0 + SERVO_L + 0.15, SERVO_Z - SERVO_H / 2, Z1 + 1)
    s += box(*x(SPINE + 0.1, SHELL), -END, y0 + SERVO_L + 3, Z0, Z1 - 4) - body     # the servo's pocket
    s -= box(-SERVO_W / 2 + 4.6, SERVO_W / 2 - 4.6, y0 - 0.15, y0 + SERVO_L + 0.15, Z0 - 1, SERVO_Z)        # its bottom boss and cables
    s -= box(-SERVO_W / 2 + 0.6, SERVO_W / 2 - 0.6, y0 + 13, y0 + 36, SERVO_Z - SERVO_H / 2 - SERVO_BOSS, SERVO_Z)
    for d in SERVO_BOTTOM[:2]:                      # M2 screws from below into the servo's own holes
        yy = -AXIS_Y + d
        s += cyl_z(3.0, Z0, SERVO_Z - SERVO_H / 2, side * SERVO_BOTTOM[2], yy) & box(*x(SPINE + 0.1, SHELL), -END, END, Z0, Z1)
        s -= cyl_z(M2 / 2, Z0 - 1, SERVO_Z, side * SERVO_BOTTOM[2], yy) + cyl_z(2.1, Z0 - 1, Z0 + 1.0, side * SERVO_BOTTOM[2], yy)
    for y, z in BOLTS + BOLTS_END:
        s += cyl_x(4.3, *x(SPINE, SHELL), y, z) & box(-20, 20, -END, END, Z0, Z1)
        s -= cyl_x(M3 / 2, *x(0, SHELL + 1), y, z)
        if side < 0 or (y, z) in BOLTS_END:         # heads and nuts sit flush
            s -= cyl_x(3.25, *x(SHELL - 3.3, SHELL + 1), y, z)
    for f in (-1, 1):
        s -= cyl_y(M3 / 2, *sorted((f * (END - 1), f * (e + 1))), 0, 105.2)
    s -= cyl_y(M3 / 2, END - 1, e + 1, 0, TENSION_Z)
    for y in COVER_Y:                               # inserts for the side cover's screws
        s += cyl_x(3.4, *x(SHELL - 4.0, SHELL), y, COVER_Z) - body
        s -= cyl_x(M2_INSERT / 2, *x(SHELL - 3.1, SHELL + 1), y, COVER_Z)
    return s


def side_cover():
    """Keeps fur, crumbs and fingertips away from the belt and the rails. One on each side."""
    c = box(SHELL + 1.0, SHELL + 1.9, -END - WALL, END + WALL, Z1 + 0.4, PALM - 0.6)
    for y in COVER_Y:
        c += box(SHELL + 0.01, SHELL + 1.9, y - 4, y + 4, COVER_Z - 4, Z1 + 0.5)
        c -= cyl_x(M2 / 2, 0, 40, y, COVER_Z)
    for f in (-1, 1):
        c += box(SHELL + 0.01, SHELL + 1.9, *sorted((f * END, f * (END + WALL))), Z1 + 0.4, PALM - 0.6)
    return c


def wrist_arm():
    """From the wrist's horn to the body. Low near the roll axis and high beside it, so that the wrist can bend far without its housing
    meeting it. With an arm whose roll axis goes through the hand this becomes a short block. The one part that needs supports."""
    x1, t = ROLL_X, NECK
    top = WRIST_Z + t
    # closed all round, because twist is its worst load
    a = prism_xz([(SHELL, Z0), (RISER[0], Z0), (RISER[0], WRIST_Z), (x1, WRIST_Z), (x1, top), (RISER[1], top), (RISER[1], RISER[2]), (SHELL + 4.5, Z1), (SHELL, Z1)], -16, 16)
    a += box(SHELL, SHELL + 4.5, -25.5, 29.4, Z0, Z1)
    a += cyl_z(16, WRIST_Z, top, x1)
    a -= (cyl_z(13.0, WRIST_Z + 6, top + 60, x1) & box(RISER[1] + 1, 200, -50, 50, 0, 200)) + box(RISER[1], x1, -10.2, 10.2, WRIST_Z + 6, top + 60)
    a -= cyl_z(4.0, 0, 200, x1)                     # the horn's own screw
    for k in range(4):
        t = math.pi / 4 + k * math.pi / 2
        a -= cyl_z(M3 / 2, 0, 200, x1 + HORN_PCD / 2 * math.cos(t), HORN_PCD / 2 * math.sin(t))
    for y, z in BOLTS:
        a -= cyl_x(M3 / 2, 0, SHELL + 5, y, z) + cyl_x(3.2, SHELL + 4.5, 60, y, z)
    for s in (-1, 1):                               # the camera mount's screws, into inserts
        a -= cyl_y(M3_INSERT / 2, *sorted((s * 11, s * 18)), *CAMERA_SCREW)
    return a


def camera_mount():
    """Holds a 38 x 38 mm board camera beside the palm, looking at both fingertips. Another camera needs only this part redrawn."""
    lx, lz, lean, back = CAMERA
    t = math.radians(lean)
    at = Pos(lx + back * math.sin(t), 0, lz - back * math.cos(t)) * Rot(0, -lean, 0)
    p = at * (box(-20, 21, -20.5, 20.5, -8, -5) - box(-11, 11, -11, 11, -9, 0))
    for s in (-1, 1):
        for h in CAMERA_HOLES:
            for u in (-1, 1):
                p -= at * cyl_z(1.1, -9, 0, u * h / 2, s * h / 2)
        y = sorted((s * 16.2, s * 19.2))
        p += box(31, 45, *y, 50, 86) + (at * box(-13, 9, *y, -24, -5) & box(0, 100, -30, 30, 76, 200)) - at * box(-40, 40, -40, 40, -5, 60)
        p -= cyl_y(M3 / 2, *sorted((s * 16, s * 22)), *CAMERA_SCREW)
    return p


def finger():
    """The +y finger with its pad's face at y = 0. The other one is the same part. Printed on its outer face (x = OUTER)."""
    lo, hi = CAR_MID - BASE - CAR_L / 2 - 0.7, BLADE[0][1] + PAD_T
    f = box(FACE, OUTER, lo, hi, 102.4, 123.4)                                          # the plate on the carriages
    f += box(FACE, OUTER, CAR_MID - 17, CAR_MID + 17, BELT_Z - 6.2, 102.5)              # the tab at the belt
    f += prism_yz([(-13, 123), (hi, 123), (PAD_T + 2, 136), (PAD_T, 136)], FACE, OUTER)  # a fillet where plate and blade meet
    back = [(PAD_T + t, z) for z, t in BLADE]
    blade = [(PAD_T, BLADE[0][0]), *back[:-1], (PAD_T + BLADE[-1][1], TIP_Z - 3), (PAD_T + 1.4, TIP_Z), (PAD_T, TIP_Z)]
    f += prism_yz(blade, BLADE_X0, OUTER)
    f -= box(FACE - 1, FACE + R_LAND + BELT_BODY - FACE + 0.05, CAR_MID - 18, CAR_MID + 18, BELT_Z - BELT_W / 2 - 0.3, BELT_Z + BELT_W / 2 + 0.3)
    for c in (-BASE, BASE):
        for i in (-1, 1):
            for j in (-1, 1):
                y, z = CAR_MID + c + i * CAR_C / 2, RAIL_Z + j * CAR_B / 2
                f -= cyl_x(M2 / 2, 0, 40, y, z) + cyl_x(2.2, FACE + 3.0, 40, y, z)
    for y in (-10, 10):
        f -= cyl_x(M3 / 2, 0, 40, CAR_MID + y, 99.0) + cone_x(1.5, 3.2, OUTER - 1.7, OUTER + 0.01, CAR_MID + y, 99.0)
    f -= box(BLADE_X0 - 1, -FACE + 0.6, -50, 50, 123.5, 137.5)                           # room for the other finger's fillet when closed
    # thin corners at the tip, so that it slides under rims and cloth
    f -= prism_xz([(BLADE_X0 - 1, TIP_Z - 5), (BLADE_X0 + 5, TIP_Z + 1), (BLADE_X0 - 1, TIP_Z + 1)], -50, 50)
    f -= prism_xz([(OUTER + 1, TIP_Z - 6), (OUTER - 6, TIP_Z + 1), (OUTER + 1, TIP_Z + 1)], -50, 50)
    return f


def clamp_bar():
    """Presses the belt's teeth against the finger. The belt's two ends meet in the middle of the first finger's bar."""
    b = box(FACE - 4.2, FACE, CAR_MID - 15.5, CAR_MID + 15.5, BELT_Z - 5.6, 102.2)
    b += box(FACE - 1, R_LAND, CAR_MID - 15.5, CAR_MID + 15.5, BELT_Z - BELT_W / 2 - 0.1, BELT_Z + BELT_W / 2 + 0.1)
    for k in range(-6, 7):
        g = cyl_z(0.96, BELT_Z - 8, BELT_Z + BELT_W / 2 + 0.3, R_LAND - 0.34, CAR_MID + PITCH * k)
        b -= g + box(R_LAND - 0.34, R_LAND + 1, CAR_MID + PITCH * k - 0.96, CAR_MID + PITCH * k + 0.96, BELT_Z - 8, BELT_Z + BELT_W / 2 + 0.3)
    for y in (-10, 10):
        b -= cyl_x(M3_INSERT / 2, 0, 40, CAR_MID + y, 99.0)
    return b


def pad():
    """Silicone, 40A, 1/8 in, adhesive back. Edges cut at 45 degrees so that they don't catch a plate."""
    p = box(-PAD_W / 2, PAD_W / 2, 0, PAD_T, TIP_Z - PAD_L, TIP_Z)
    return chamfer(p.faces().sort_by(lambda q: q.center().Y)[0].edges(), 1.5)


def drive_pulley():
    z = SERVO_Z + HORN_FACE
    p = cyl_z(FLANGE_R, z, z + 1.2) + toothed(z + 1.2, z + 10.6)
    p -= cyl_z(3.6, z - 1, z + 20)
    for k in range(4):
        t = math.pi / 4 + k * math.pi / 2
        x, y = HORN_PCD / 2 * math.cos(t), HORN_PCD / 2 * math.sin(t)
        p -= cyl_z(M3 / 2, z - 1, z + 20, x, y) + cyl_z(3.1, z + 8.4, z + 20, x, y)
    return Pos(0, -AXIS_Y, 0) * p


def flange_ring():
    """On top of the drive pulley, under the screws' heads."""
    z = SERVO_Z + HORN_FACE + 10.6
    r = cyl_z(FLANGE_R, z, z + 1.2)
    for k in range(4):
        t = math.pi / 4 + k * math.pi / 2
        r -= cyl_z(3.1, z - 1, z + 2, HORN_PCD / 2 * math.cos(t), HORN_PCD / 2 * math.sin(t))
    return Pos(0, -AXIS_Y, 0) * (r - cyl_z(3.6, z - 1, z + 2))


def idler():
    z = SERVO_Z + HORN_FACE + 0.3
    p = cyl_z(FLANGE_R, z, z + 1.0) + toothed(z + 1.0, z + 10.4)
    return Pos(0, AXIS_Y, 0) * (p - cyl_z(5.03, z - 1, z + 20))


def idler_slide():
    """Carries the idler on a 5 mm pin and straddles the spine. The screw in the end wall pulls it out and tightens the belt."""
    top = BELT_Z + 11.2
    s = box(-6.5, 6.5, 45.5, 75.0, 73.8, BELT_Z - 6.2)
    s += box(-5.5, 5.5, 45.5, 48.6, 73.8, top) + box(-5.5, 5.5, 45.5, AXIS_Y + 5.5, BELT_Z + 6.0, top)
    s += box(-6.5, 6.5, 47.0, 75.0, 69.0, 74) - box(-SPINE - 0.2, SPINE + 0.2, 40, 80, 60, 73.6) - box(-7, 7, 60.5, 71.5, 60, 73.0)
    s -= cyl_z(2.48, BELT_Z - 11.5, top + 1, 0, AXIS_Y)
    s -= cyl_y(M3_INSERT / 2, 70.0, 76.0, 0, TENSION_Z) + cyl_y(1.6, 55.0, 76.0, 0, TENSION_Z)
    return s


def palm_strip():
    """Covers the rails from the fingers' side."""
    p = box(-FACE + 0.6, FACE - 0.6, -END + 0.2, END - 0.2, PALM - 1.9, PALM - 0.4)
    for y in (-45.0, 45.0):
        p -= cyl_z(M2 / 2, PALM - 3, PALM + 1, 0, y)
    return p


# --- bought parts, drawn simply ---------------------------------------------------------------------------
def servo():
    y0 = -AXIS_Y - SERVO_AXIS
    s = box(-SERVO_W / 2, SERVO_W / 2, y0, y0 + SERVO_L, SERVO_Z - SERVO_H / 2, SERVO_Z + SERVO_H / 2)
    s += box(-6, 6, y0 + 14, y0 + 35, SERVO_Z - 17.5, SERVO_Z + 17.4)
    return s + cyl_z(HORN_D / 2, SERVO_Z + 10, SERVO_Z + HORN_FACE, 0, -AXIS_Y)


def rail():
    r = box(SEAT, SEAT + RAIL_H, -RAIL_L / 2, RAIL_L / 2, RAIL_Z - RAIL_W / 2, RAIL_Z + RAIL_W / 2)
    for k in range(10):
        y = -67.5 + RAIL_PITCH * k
        r -= cyl_x(1.2, 0, 20, y, RAIL_Z) + cyl_x(2.1, SEAT + 2.5, 20, y, RAIL_Z)
    return r


def carriage(c):
    y = CAR_MID + c
    b = box(SEAT + CAR_GAP, FACE, y - CAR_L / 2, y + CAR_L / 2, RAIL_Z - CAR_W / 2, RAIL_Z + CAR_W / 2)
    return b - box(0, SEAT + RAIL_H + 0.1, y - 20, y + 20, RAIL_Z - RAIL_W / 2 - 0.1, RAIL_Z + RAIL_W / 2 + 0.1)


def belt():
    """Without its teeth."""
    def loop(r):
        return cyl_z(r, BELT_Z - 4.5, BELT_Z + 4.5, 0, -AXIS_Y) + cyl_z(r, BELT_Z - 4.5, BELT_Z + 4.5, 0, AXIS_Y) \
            + box(-r, r, -AXIS_Y, AXIS_Y, BELT_Z - 4.5, BELT_Z + 4.5)
    return loop(R_LAND + BELT_BODY) - loop(R_LAND)


def screws_fixed():
    out = {}
    for n, (y, z) in enumerate(BOLTS):              # M3 x 45: head on the arm's flange, nut in the plain shell
        x = SHELL + 4.5
        out[f"bolt {n}"] = cyl_x(2.75, x, x + 3, y, z) + cyl_x(1.5, -SHELL + 0.6, x, y, z) + cyl_x(3.18, -SHELL + 0.8, -SHELL + 3.2, y, z)
    for n, (y, z) in enumerate(BOLTS_END):          # M3 x 30
        out[f"end bolt {n}"] = cyl_x(2.75, SHELL - 3.2, SHELL, y, z) + cyl_x(1.5, -SHELL + 0.6, SHELL - 3, y, z) + cyl_x(3.18, -SHELL + 0.8, -SHELL + 3.2, y, z)
    for f in (-1, 1):
        y = f * (END + WALL)
        out[f"end wall screw {f}"] = cyl_y(3.5, *sorted((y, y + f * 2.5)), 0, 105.2) + cyl_y(1.5, *sorted((y, y - f * 7)), 0, 105.2)
    y = END + WALL
    out["tension screw"] = cyl_y(3.5, y, y + 2.5, 0, TENSION_Z) + cyl_y(1.5, y - 16, y, 0, TENSION_Z)
    for k in range(4):                              # M3 x 12 into the horn
        t = math.pi / 4 + k * math.pi / 2
        x, yy, z = HORN_PCD / 2 * math.cos(t), -AXIS_Y + HORN_PCD / 2 * math.sin(t), SERVO_Z + HORN_FACE + 8.4
        out[f"pulley screw {k}"] = cyl_z(2.75, z, z + 3, x, yy)
    out["pin"] = cyl_z(2.47, BELT_Z - 9.5, BELT_Z + 10.5, 0, AXIS_Y)
    return out


def screws_finger():
    out = {}
    for c in (-BASE, BASE):
        for i in (-1, 1):
            for j in (-1, 1):
                y, z = CAR_MID + c + i * CAR_C / 2, RAIL_Z + j * CAR_B / 2
                out[f"M2 {c:g} {i} {j}"] = cyl_x(1.9, FACE + 3, FACE + 5, y, z)
    for y in (-10, 10):
        out[f"belt screw {y}"] = cone_x(1.5, 2.9, OUTER - 1.6, OUTER - 0.15, CAR_MID + y, 99.0) + cyl_x(1.5, OUTER - 8.0, OUTER - 1.6, CAR_MID + y, 99.0)
    return out


def rail_screws(side):
    return [cyl_x(1.9, *sorted((side * (SEAT + 2.5), side * (SEAT + 4.5))), side * y, RAIL_Z) for y in SIDE_A]


# --- the whole hand ------------------------------------------------------------------------------------------
def fixed_parts():
    p = [NS(name=n, shape=s, kind="print") for n, s in (
        ("spine", spine()), ("shell_plain", shell(-1)), ("shell_wrist", shell(1)), ("wrist_arm", wrist_arm()), ("camera_mount", camera_mount()),
        ("drive_pulley", drive_pulley()), ("flange_ring", flange_ring()), ("idler", idler()), ("idler_slide", idler_slide()), ("palm_strip", palm_strip()),
        ("side_cover +x", side_cover()), ("side_cover -x", turned(side_cover())))]
    p += [NS(name=n, shape=s, kind="bought") for n, s in (("servo", servo()), ("rail +x", rail()), ("rail -x", turned(rail())))]
    p.append(NS(name="belt", shape=belt(), kind="belt"))
    z = SERVO_Z + HORN_FACE + 0.4
    p += [NS(name=f"bearing {k}", shape=cyl_z(5.0, z + 5.2 * k, z + 5.2 * k + 4, 0, AXIS_Y) - cyl_z(2.5, z - 1, z + 20, 0, AXIS_Y), kind="bought") for k in (0, 1)]
    p += [NS(name=n, shape=s, kind="screw") for n, s in screws_fixed().items()]
    p += [NS(name=f"rail screw {s} {k}", shape=q, kind="screw") for s in (-1, 1) for k, q in enumerate(rail_screws(s))]
    return p


def finger_parts():
    """One finger with everything that moves with it, pad face at y = 0."""
    p = [NS(name="finger", shape=finger(), kind="finger"), NS(name="clamp_bar", shape=clamp_bar(), kind="print"), NS(name="pad", shape=pad(), kind="pad")]
    p += [NS(name=f"carriage {c:g}", shape=carriage(c), kind="bought") for c in (-BASE, BASE)]
    return p + [NS(name=n, shape=s, kind="screw") for n, s in screws_finger().items()]


def placed(parts, opening, other=False):
    out = []
    for p in parts:
        s = opened(p.shape, opening)
        out.append(NS(name=("-y " if other else "+y ") + p.name, shape=turned(s) if other else s, kind=p.kind))
    return out


if __name__ == "__main__":
    from .build import main
    main()
