"""Our own arm: two level-swinging joints with a pair of servos each, then a wrist that turns, bends and rolls.

    python -m robot.cad.arm.build                # checks, print files, STEP, weights; some minutes
    python -m robot.cad.arm.build --pictures     # also docs/img/own_arm*.png

Drawn from requirements.md and makers' data sheets only. README.md says why it looks like this.

Millimetres. Every link has its own axes, z up with the arm level:
  bracket  origin on the shoulder's axis; x outwards, away from the lift
  upper    origin on the shoulder's axis; x towards the elbow, UPPER away
  fore     origin on the elbow's axis; x towards the wrist, FORE away. The arm folds towards +y
  yoke     origin in the wrist's middle; x the way the hand points, y the axis it bends about
  tilt     the same, and turns about y with the hand
  hand     x the axis it rolls about, origin in the wrist's middle. (sizes.toml calls that axis z)

How it works. Shoulder and elbow: two servos sit back to back in a block, their horns up and down. A fork holds both horns, and a bearing
round each horn carries the arm's weight, 81 mm apart. Wrist: each of the two turning joints is a servo behind a pair of bearings with a
flat cable dish round them; two more servos bend it from both sides.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace as NS

from build123d import Compound, Cone, Pos, Rot, Sphere, chamfer, fillet
from cad_build.geom import box, cyl_x, cyl_y, cyl_z, prism_xy, prism_xz, prism_yz, revolve_rz

HERE = Path(__file__).resolve().parent
OUT = HERE / "print"
IMG = HERE.parents[2] / "docs" / "img"

# --- shared with the other parts of the robot: robot/own/sizes.toml ---------------------------------
UPPER, FORE, DROP = 300.0, 265.0, 85.0              # shoulder to elbow, elbow to wrist, and the wrist's middle below the arm's
PLATE_OUT = 60.0                                    # the shoulder's axis from the face it is bolted to
FACE = 30.0                                         # the hand's mounting face from the wrist's middle

# --- bought parts, from their makers' drawings --------------------------------------------------------
# Servo: Feetech STS3215 / Waveshare ST3215, the maker's outline drawing. MEASURE YOURS before printing everything.
S_L, S_W, S_AX = 45.22, 24.72, 10.11                # case, and the axis from its end
S_HORN, HORN_R, HORN_T, HORN_PCD = 18.625, 10.0, 2.4, 14.0      # the horn's outer face from the middle between both horns; four M3
S_NEAR, S_FACE = 14.6, 16.1                         # the case beside the axis, and further back, from that middle
S_FRONT, S_BACK = 16.9, 18.5                        # low bosses on the horn's side and on the cable side
S_HOLES_F, S_HOLES_B, S_HOLE_Y = (8.3, 29.0), (8.3, 32.75), 10.25   # M2 holes: from the axis, and half their spacing
B_IN, B_OUT, B_T = 12.5, 16.0, 4.0                  # bearing 6705: 25 x 32 x 4 mm (radii here)
T_H, T_W, T_T = 50.8, 25.4, 1.57                    # rectangular tube, 2 x 1 x 0.062 in, 6061-T6

# --- choices --------------------------------------------------------------------------------------------
FIT = 0.15                                          # air round bought parts, each side
MID = 21.5                                          # each servo's middle above and below the arm's middle: leaves room for cables between them
SEAT = MID + S_FRONT + 0.2                          # where the bearing starts
TOP = SEAT + B_T                                    # top of the block
PLATE0, PLATE_T = TOP + 0.6, 8.0                    # the fork's plates
PLATE1 = PLATE0 + PLATE_T
HORN_Z = MID + S_HORN
BLOCK_X0, BLOCK_X1, BLOCK_W = -19.0, 50.0, 18.0     # the block's ends and half its width
SLOT = 5.0                                          # half the height of the cable slot round the block's middle
PLUG = 46.0                                         # how far plugs reach into the tubes
PLUG_BOLTS = (12.0, 36.0)                           # M3 through tube and plug, from the tube's end
PLUG_BOLT_Z = 14.0
WEB0, WEB1, SIDE = 58.0, 70.0, -19.5                # the elbow fork's back, and how far the forearm's tube stands to one side
TUBE_F1 = 213.0                                     # the forearm's tube runs from WEB1 to here
# wrist: a servo, two bearings 8 mm apart with a spacer, a cable dish round them and a hub through them. Heights along the axis, from the hub's outer face
LID, DISC = 3.0, 1.2
BEAR_A = LID                                        # front bearing's face
BEAR_B = LID + B_T + 8.0                            # rear bearing's face
WH = LID + 2 * B_T + 8.0 + DISC                     # the horn's face
TUBE_R = 19.5                                       # outside of the bearings' tube
DISH_R, DISH_WALL, DISH_H = 36.0, 1.5, 9.4          # the dish inside, its wall, its depth
DRUM = (20.3, 21.6)
DISH_FLOOR = 1.4
HUB_BOLT = 30.0                                     # M3 x 30 from the hand or yoke into the servo's horn
Y_HORN = S_W / 2 + FIT + 4.1                        # the bending servos' horns' faces
YM = Y_HORN + S_HORN                                # their middles
Y_BACK = YM + S_FACE                                # their cable faces
YOKE_TOP = DROP - 31.0                              # the yoke's top above the wrist's middle: J4's hub face
ARCH = 48.0                                         # free radius inside the yoke
M2, M3, M5 = 2.4, 3.4, 5.5                          # clearance holes
M3_INSERT, M2_INSERT = 4.0, 3.2
COUNTER = 3.1                                       # radius for an M3 socket head


def part(name, shape, kind, link, **more):
    return NS(name=name, shape=shape, kind=kind, link=link, **more)


def _frame(shape, up):
    """A solid drawn with its axis along z, turned so that z points along `up`."""
    return {"z": Rot(0, 0, 0), "-z": Rot(180, 0, 0), "x": Rot(0, 90, 0), "-x": Rot(0, -90, 0), "y": Rot(-90, 0, 0), "-y": Rot(90, 0, 0)}[up] * shape


# --- bought parts ------------------------------------------------------------------------------------------
def servo(air=0.0):
    """Axis along z, origin on the axis midway between the two horns, driven horn at +z, the case's long end towards +x. Without the idle horn."""
    a, w = air, S_W / 2 + air
    s = box(-S_AX - a, 8.0, -w, w, -S_NEAR - a, S_NEAR + a) + box(8.0 - 0.01, S_L - S_AX + a, -w, w, -S_FACE - a, S_FACE + a)
    s += box(10.5 - a, 34.0 + a, -7.5 - a, 7.5 + a, 0, S_FRONT + a) + box(17.0 - a, 30.0 + a, -9 - a, 9 + a, -S_BACK - a, 0)
    s += cyl_z(4.0 + a, -S_HORN, 0)
    return s


def horn():
    h = cyl_z(HORN_R, S_HORN - HORN_T, S_HORN) + cyl_z(4.5, S_NEAR, S_HORN)
    for x, y in horn_holes():
        h -= cyl_z(1.25, 0, 30, x, y)
    return h


def horn_holes(turned=0.0, r=HORN_PCD / 2):
    return [(r * math.cos(math.radians(turned + 90 * k)), r * math.sin(math.radians(turned + 90 * k))) for k in range(4)]


def bearing(z):
    return cyl_z(B_OUT, z, z + B_T) - cyl_z(B_IN, z - 1, z + B_T + 1)


def tube(x0, x1):
    """With its holes: two rows at each end."""
    t = box(x0, x1, -T_W / 2, T_W / 2, -T_H / 2, T_H / 2) - box(x0 - 1, x1 + 1, -T_W / 2 + T_T, T_W / 2 - T_T, -T_H / 2 + T_T, T_H / 2 - T_T)
    for d in PLUG_BOLTS:
        for z in (-PLUG_BOLT_Z, PLUG_BOLT_Z):
            t -= cyl_y(M3 / 2, -20, 20, x0 + d, z) + cyl_y(M3 / 2, -20, 20, x1 - d, z)
    return t


def bolt_y(x, z, y0, y1, r=1.5, head=2.75, h=3.0, nut=2.4):
    return cyl_y(r, y0 - nut, y1, x, z) + cyl_y(head, y1, y1 + h, x, z) + cyl_y(3.1, y0 - nut, y0, x, z)


# --- shoulder and elbow: block, hub, fork -----------------------------------------------------------------
def block_half():
    """Upper half of the block that holds two servos back to back. The lower half is the same part turned over. Printed on its top face."""
    b = box(BLOCK_X0, BLOCK_X1, -BLOCK_W, BLOCK_W, 0, TOP) + cyl_z(B_OUT + 3.0, SEAT - 6, TOP)
    b = fillet([e for e in b.edges() if e.geom_type.name == "LINE" and abs(e.center().Z - TOP / 2) < 1 and e.center().X < 0 and e.length > 30], 5)
    sv = Pos(0, 0, MID) * servo(FIT)
    b -= sv
    b -= box(-S_AX - FIT, S_L - S_AX + FIT, -S_W / 2 - FIT, S_W / 2 + FIT, -1, MID)          # it goes in from the middle
    b -= cyl_z(B_OUT + 0.05, SEAT, TOP + 1) + cyl_z(14.6, MID, TOP)
    b -= box(BLOCK_X0 - 1, 33.0, -40, 40, -1, SLOT) - box(BLOCK_X0 - 1, -11.5, 8.5, 40, -2, SLOT + 1) - box(BLOCK_X0 - 1, -11.5, -40, -8.5, -2, SLOT + 1)
    for y in (-S_HOLE_Y, S_HOLE_Y):                 # M2 x 8 into the servo's own holes
        b -= cyl_z(M2 / 2, MID, TOP + 1, S_HOLES_F[1], y) + cyl_z(2.1, TOP - 2.2, TOP + 1, S_HOLES_F[1], y)
    # plug for the tube, with the cables' channel in the middle
    i, w = T_H / 2 - T_T - 0.1, T_W / 2 - T_T - 0.1
    p = box(BLOCK_X1 - 1, BLOCK_X1 + PLUG, -w, w, 4.0, i) + box(BLOCK_X1 - 1, BLOCK_X1 + PLUG, -w, w, 0, 4.01) - box(BLOCK_X1 - 12, BLOCK_X1 + PLUG + 1, -w + 2.5, w - 2.5, -1, SLOT)
    b += p
    b -= box(34.0, BLOCK_X1 + 1, -w + 2.5, w - 2.5, -1, SLOT)
    for d in PLUG_BOLTS:
        b -= cyl_y(M3 / 2, -20, 20, BLOCK_X1 + d, PLUG_BOLT_Z)
    for x, y in BLOCK_BOLTS:                        # M3 threaded rod through both halves holds them and squeezes the layers together
        b -= cyl_z(M3 / 2, -1, TOP + 1, x, y) + cyl_z(3.3, TOP - 3.0, TOP + 1, x, y)
    return b


BLOCK_BOLTS = ((-14.8, 13.0), (-14.8, -13.0), (42.0, 13.5), (42.0, -13.5))


def hub():
    """Joins a fork's plate, a servo's horn and the bearing's inner ring. Four screws into the horn, four into the plate. Eight alike for two arms."""
    h = revolve_rz([(0, HORN_Z + 0.1), (HORN_R + 0.4, HORN_Z + 0.1), (HORN_R + 0.4, SEAT + 0.4), (B_IN - 0.02, SEAT + 0.4), (B_IN - 0.02, TOP), (13.6, TOP), (13.6, PLATE0 + 4.7),
                    (HUB_R, PLATE0 + 4.7), (HUB_R, PLATE1), (0, PLATE1)])
    h -= cyl_z(3.2, HORN_Z - 1, PLATE1 + 1)
    for x, y in horn_holes():
        h -= cyl_z(M3 / 2, HORN_Z - 1, PLATE1 + 1, x, y) + cyl_z(COUNTER, PLATE1 - 4.6, PLATE1 + 1, x, y)
    for x, y in horn_holes(45, HUB_PCD / 2):
        h -= cyl_z(M3 / 2, 0, PLATE1 + 1, x, y) + Pos(x, y, PLATE1 - 0.85) * Cone(M3 / 2, 3.2, 1.71)
    return h


HUB_R, HUB_PCD = 20.5, 34.0


def _hub_seat():
    """What a fork's plate needs for the hub: a hole, a recess and four inserts. Upper one; z as in the block."""
    s = cyl_z(13.7, 0, PLATE1 + 1) + cyl_z(HUB_R + 0.15, PLATE0 + 4.7, PLATE1 + 1)
    for x, y in horn_holes(45, HUB_PCD / 2):
        s += cyl_z(M3_INSERT / 2, PLATE0 - 1, PLATE1, x, y)
    return s


def both(shape):
    """A solid and the same turned over about x."""
    return shape + Rot(180, 0, 0) * shape


def _plug(x, direction, y=0.0):
    """Plug that fills a tube's end from x on, hollow for the cables."""
    i, w = T_H / 2 - T_T - 0.1, T_W / 2 - T_T - 0.1
    a, b = sorted((x - direction, x + direction * PLUG))
    p = box(a, b, y - w, y + w, -i, i) - box(a - 1, b + 1, y - w + 2.5, y + w - 2.5, -SLOT - 1.5, SLOT + 1.5)
    for s in (-1, 1):
        for d in PLUG_BOLTS:
            p -= cyl_y(M3 / 2, y - 20, y + 20, x + direction * d, s * PLUG_BOLT_Z)
    return p


def elbow_fork():
    """Carries the forearm from both of the elbow's horns. It stands 19.5 mm to one side, so that the arm folds nearly flat. For the other arm it is
    turned over. Printed on its flat side (-y)."""
    y0, y1 = SIDE - T_W / 2, SIDE + T_W / 2
    r = 23.0
    outline = [(-r * 0.72, -r * 0.72), (0, y0), (WEB1, y0), (WEB1, y1), (WEB0 - 4, r * 0.55), (12, r), (-r * 0.45, r), (-r, r * 0.45), (-r, -r * 0.4)]
    f = prism_xy(outline, PLATE0, PLATE1) + prism_xy(outline, -PLATE1, -PLATE0)
    f += box(WEB0, WEB1, y0, y1, -PLATE1, PLATE1)
    for s in (-1, 1):                               # fills the inner corners
        f += prism_xz([(WEB0 + 1, s * (PLATE0 + 1)), (WEB0 - 9, s * (PLATE0 + 1)), (WEB0 + 1, s * (PLATE0 - 9))], y0, y1)
        f -= prism_xz([(WEB1 + 1, s * (PLATE1 + 1)), (WEB1 - 11, s * (PLATE1 + 1)), (WEB1 + 1, s * (PLATE1 - 11))], y0 - 1, y1 + 1)
    f += _plug(WEB1, 1, SIDE)
    f -= box(WEB0 - 1, WEB1 + 2, SIDE - 8.5, y1 + 1, -SLOT - 1.5, SLOT + 1.5)                # the cables go in here
    f -= both(_hub_seat())
    return f


def bracket():
    """Holds both of the shoulder's horns in front of the sensor mount, or of the left arm's post. Same part for both arms. Printed on its side,
    so that its layers lie along the pull."""
    x0, x1, w = -PLATE_OUT, -PLATE_OUT + BACK_T, BRACKET_W
    b = box(x0, x1, -w, w, -BRACKET_H, BRACKET_H)
    f = prism_xy([(x0, -w), (x1, -w), (-16.3, -16.3), (-9, -23), (9, -23), (23, -9), (23, 9), (9, 23), (-9, 23), (-16.3, 16.3), (x1, w), (x0, w)], PLATE0, PLATE1)
    t = STRUT_T
    f += prism_xz([(-22.0, PLATE1 - 0.01), (x1 - 1, BRACKET_H), (x1 - 1, BRACKET_H - 1.3 * t), (-22.0 - 1.45 * t, PLATE1 - 0.01)], -w, w) & prism_xy(
        [(x0, -w), (x1, -w), (-16.3, -16.3), (-16.3, 16.3), (x1, w), (x0, w)], 0, 99)        # a strut over the fork, as wide as the fork is there
    f += prism_xz([(x1 - 1, PLATE0 + 1), (x1 + 9, PLATE0 + 1), (x1 - 1, PLATE0 - 9)], -w, w)
    b += both(f)
    for s in (-1, 1):
        for y in (-BRACKET_Y, BRACKET_Y):
            for z in BRACKET_Z:
                b -= cyl_x(M5 / 2, x0 - 1, x1 + 30, y, s * z) + cyl_x(5.3, x1, 30, y, s * z)          # the screwdriver's way through the strut
    b -= box(x0 - 1, x1 + 1, -w + 11, w - 11, -32, 32)      # only weight, and the way for the cables
    b -= both(_hub_seat())
    return b


BACK_T, STRUT_T, BRACKET_W = 9.0, 7.0, 40.0
BRACKET_H, BRACKET_Y, BRACKET_Z = 87.0, 30.0, (62.0, 78.5)       # bolts: the outer ones fit the sensor mount, the inner ones the post's tubes


# --- wrist: the turning module, used for the turn and for the roll --------------------------------------
# Drawn with its axis along +z pointing out through the hub, and z = 0 at the hub's outer face. The servo is behind, at negative z.
def turn_hub():
    """Lid of the cable dish, drum and shaft in one. Printed on its face."""
    h = revolve_rz([(0, 0), (DISH_R + DISH_WALL, 0), (DISH_R + DISH_WALL, -LID + 0.6), (DRUM[1], -LID + 0.6), (DRUM[1], -LID - DISH_H + 1.0), (DRUM[0], -LID - DISH_H + 1.0), (DRUM[0], -LID + RING_T + 0.4),
                    (13.5, -LID + RING_T + 0.4), (13.5, -LID), (B_IN - 0.02, -LID), (B_IN - 0.02, -(WH - DISC)), (0, -(WH - DISC))])
    h -= cyl_z(3.0, -60, 1)
    for x, y in horn_holes(45):
        h -= cyl_z(M3 / 2, -60, 1, x, y)
    for s in (-1, 1):                               # cables come out beside the drum
        h -= box(-5.5, 5.5, *sorted((s * (DRUM[1] + 0.01), s * 30.5)), -LID - 1, 1)
        h -= box(-5.5, 5.5, *sorted((s * 19.0, s * 24)), -LID - DISH_H - 1, -LID + 0.6)
    return h


def turn_disc():
    """Between the servo's horn and the rear bearing's inner ring: pulls both bearings together. Goes in from the front, before them."""
    d = cyl_z(13.4, -WH, -WH + DISC)
    d -= cyl_z(3.2, -60, 1)
    for x, y in horn_holes(45):
        d -= cyl_z(M3 / 2, -60, 1, x, y)
    return d


def spacer():
    """Between the two bearings' outer rings."""
    return cyl_z(B_OUT - 0.05, -BEAR_B, -BEAR_A - B_T) - cyl_z(14.6, -99, 0)


def ring():
    """Holds both bearings in their tube. Four M2 x 6 cut their threads in the tube's wall."""
    r = cyl_z(TUBE_R, -LID, -LID + RING_T) - cyl_z(15.0, -99, 0)
    for x, y in horn_holes(0, 2 * RING_SCREW_R):
        r -= cyl_z(M2 / 2, -99, 0, x, y) + Pos(x, y, -LID + RING_T - 0.45) * Cone(M2 / 2, 2.0, 0.91)
    return r


RING_T, RING_SCREW_R = 1.2, 17.75


def dish():
    """Where the cables roll up and off as the joint turns. Pressed over the bearings' tube, held by two screws. Printed on its floor."""
    z0, z1 = -LID - DISH_H - DISH_FLOOR, -LID + 0.1
    d = revolve_rz([(TUBE_R + 0.1, z0), (DISH_R + DISH_WALL, z0), (DISH_R + DISH_WALL, z1), (DISH_R, z1), (DISH_R, z0 + DISH_FLOOR), (TUBE_R + 0.1, z0 + DISH_FLOOR)])
    for y in (-8.0, 8.0):
        d -= cyl_z(M2 / 2, -60, 0, DISH_SCREW, y) + Pos(DISH_SCREW, y, z0 + DISH_FLOOR - 0.5) * Cone(M2 / 2, 2.2, 1.01)
    d -= box(28.0, 36.5, -5.0, 5.0, z0 - 1, z0 + DISH_H)                       # the cables' way in, over the servo's long end
    return d


DISH_SCREW = 24.5


def _module(back):
    """Bearings' tube and servo pocket as (solid, what to cut out of it). The servo's long end points to +x. `back`: how far the pocket's walls reach."""
    z_mid = -WH - S_HORN                            # the servo's middle
    z_front = z_mid + S_FACE + FIT                  # its front face
    z_tube = -LID - DISH_H - DISH_FLOOR             # the dish's floor sits here
    w, x1 = S_W / 2 + FIT + 4.1, S_L - S_AX + FIT + 3.0
    a = cyl_z(TUBE_R, z_front - 1, -LID)
    a += box(-S_AX - FIT - 3.0, x1, -w, w, back, z_tube)
    a += Pos(0, 0, z_front - 1 - 3) * Cone(13.3, TUBE_R, 6.0) & box(-30, 30, -TUBE_R, TUBE_R, -99, 0)
    c = Pos(0, 0, z_mid) * servo(FIT)
    c += box(-S_AX - FIT, S_L - S_AX + FIT, -S_W / 2 - FIT, S_W / 2 + FIT, back - 1, z_mid)
    c += cyl_z(14.6, z_mid, 0) + cyl_z(B_OUT + 0.05, -BEAR_B - B_T, 1)
    for x, y in horn_holes(0, 2 * RING_SCREW_R):
        c += cyl_z(0.8, -LID - 7, 1, x, y)
    for y in (-S_HOLE_Y, S_HOLE_Y):                 # M2 into the servo, from the dish's side
        c += cyl_z(M2 / 2, z_mid, 0, S_HOLES_F[1], y) + cyl_z(2.2, z_front + 3.0, 0, S_HOLES_F[1], y)
    for y in (-8.0, 8.0):
        c += cyl_z(0.9, z_tube - 6, 0, DISH_SCREW, y)                            # M2 x 6 cuts its own thread
    return a, c


def module_servo_z():
    return -WH - S_HORN


def wrist_housing():
    """The forearm's end, with the servo that turns the wrist. Forearm axes. For the other arm a mirror image is printed."""
    a, c = _module(-WH - S_HORN - S_BACK - 1.0)
    put = lambda s: Pos(FORE, 0, -DROP + YOKE_TOP) * (Rot(0, 0, 180) * (Rot(180, 0, 0) * s))  # noqa: E731   axis down, the servo's long end towards the elbow
    top = -DROP + YOKE_TOP + WH + S_HORN + S_BACK + 1.0
    h = put(a)
    w = S_W / 2 + FIT + 4.1
    x0 = FORE - (S_L - S_AX + FIT + 3.0)
    low = -DROP + YOKE_TOP + LID + DISH_H + DISH_FLOOR
    y0, y1 = SIDE - T_W / 2, SIDE + T_W / 2
    # from the tube, which stands to one side, to the pocket
    h += prism_xy([(TUBE_F1, y0), (TUBE_F1, y1), (x0 + 1, w), (x0 + 20, w), (x0 + 20, -w), (x0 + 16, -w), (TUBE_F1 + 8, y0)], low, top)
    h += box(TUBE_F1, TUBE_F1 + 6.0, y0, y1, -T_H / 2, T_H / 2)
    h += prism_xz([(TUBE_F1 + 5, -T_H / 2), (TUBE_F1 + 5, low + 0.1), (TUBE_F1 + 13.5, low + 0.1)], y0, y1)
    h -= prism_xz([(x0 - 1, top + 1), (TUBE_F1 + 7, top + 1), (TUBE_F1 + 7, top + 0.01), (x0 - 1, top + 0.01)], y0 - 1, y1 + 1)
    h += _plug(TUBE_F1, -1, SIDE)
    h -= put(c)
    h -= box(TUBE_F1 - 2, x0 - 1.0, SIDE - 4.5, SIDE + 10.5, -SLOT - 1.5, 9.0)               # the cables come out of the tube here,
    h -= box(x0 - 9.0, x0 - 1.0, -12.5, -2.5, 8.0, top + 5) + box(x0 - 9.0, x0 + 8, -12.5, -2.5, top - 5, top + 5)        # go up to the servo
    h -= box(x0 - 7.0, x0 + 3.2, -7.5, 2.5, low - 1, -2.0) + box(x0 - 1, x0 + 10.5, -5.0, 5.0, low - 1, low + 4.5)          # and down to the dish
    for y in (-w + 2.4, w - 2.4):                   # the cap's screws
        h -= cyl_z(0.9, top - 7, top + 1, FORE + 2, y)
    return h


def cap():
    """Covers the cables behind a turning servo. In the module's axes."""
    z = -WH - S_HORN - S_BACK - 1.0
    w = S_W / 2 + FIT + 4.1
    k = box(-S_AX - FIT - 3.0, S_L - S_AX + FIT + 3.0, -w, w, z - 5.5, z) - box(-S_AX - FIT - 1.4, S_L - S_AX + FIT + 9, -w + 1.5, w - 1.5, z - 4.1, z + 1)
    for y in (-w + 2.4, w - 2.4):
        k += cyl_z(2.4, z - 5.5, z, -2.0, y)
        k -= cyl_z(M2 / 2, z - 9, z + 1, -2.0, y) + cyl_z(2.1, z - 9, z - 3.6, -2.0, y)
    return k


def tilt_body():
    """What the wrist bends: the rolling servo, its bearings, and the two plates that the bending servos' horns hold. Tilt axes."""
    a, c = _module(-WH - S_HORN - S_BACK - 1.0)
    put = lambda s: Pos(FACE, 0, 0) * (Rot(0, 90, 0) * s)  # noqa: E731     axis along x, the servo's long end down
    b = put(a) - put(c)
    for s in (-1, 1):
        b -= box(-60, 10.7, *sorted((s * Y_HORN, s * 60)), -60, 60)             # free for the horns
        for x, z in horn_holes(45):
            b -= cyl_y(M3 / 2, *sorted((s * 10, s * 20)), x, z)
            b -= Pos(x, s * (Y_HORN - 4.1 + 0.85), z) * _frame(Cone(3.1, M3 / 2, 1.71), "y" if s > 0 else "-y")
        b -= cyl_y(3.4, *sorted((s * 10, s * 20)))                               # the horn's own screw
    w = S_W / 2 + FIT + 4.1
    for y in (-w + 2.4, w - 2.4):
        b -= cyl_x(0.9, -40, FACE - WH - S_HORN - S_BACK + 6, y, 2.0)
    return b


def yoke():
    """Turns with the wrist and carries the two bending servos, which point backwards. Printed on its top."""
    x0, x1, side = -(S_L - S_AX) - 0.5, 15.0, Y_BACK + 4.0
    k = prism_yz([(-side, -S_W / 2 - 0.5), (-side, YOKE_TOP - 7), (-side + 12, YOKE_TOP), (side - 12, YOKE_TOP), (side, YOKE_TOP - 7), (side, -S_W / 2 - 0.5)], x0, x1)
    # inside: free for what bends. An arch, lower towards the sides, where that is narrower
    pts = [(y, math.sqrt(max(DISH_R + DISH_WALL, abs(y)) ** 2 - y * y + 28.0 ** 2) + 1.8) for y in range(-38, 39, 2)]
    k -= prism_yz([(-38.5, -40), *pts, (38.5, -40)], x0 - 1, x1 + 1)
    for s in (-1, 1):
        k -= box(x0 - 1, x1 + 1, *sorted((s * 17, s * Y_BACK)), -40, S_W / 2 + FIT)
        k -= Pos(0, s * YM, 0) * (Rot(0, 0, 180) * _frame(servo(FIT), "y" if s > 0 else "-y"))
        k -= box(-31, 6, *sorted((s * (Y_BACK - 1), s * 99)), -7.3, 7.3)          # cables and the servo's back boss
        # the servos are already on what bends when the yoke comes down over them: a way for their back bosses
        k -= box(-30.5, -16.5, *sorted((s * (Y_BACK - 1), s * (YM + S_BACK + 0.3))), -30, 0) + box(-4.5, 4.5, *sorted((s * (Y_BACK - 1), s * (YM + S_HORN + 0.3))), -30, 0)
        for d in S_HOLES_B:
            for z in (-S_HOLE_Y, S_HOLE_Y):
                k -= cyl_y(M2 / 2, *sorted((s * 40, s * 99)), -d, z) + cyl_y(2.2, *sorted((s * (side - 1.5), s * 99)), -d, z)
        # weight, and the cables' way down
        k -= prism_yz([(s * 44, 20), (s * (side - 5), 20), (s * (side - 5), YOKE_TOP - 11), (s * 44, YOKE_TOP - 7)], x0 + 5, x1 - 5)
        k -= cyl_z(5.0, 0, 99, 0, s * 26.0)
    for s in (-1, 1):                               # cut corners: it turns below the forearm
        k -= prism_xy([(x0 - 1, s * (side + 1)), (x0 - 1, s * (side - 12)), (x0 + 11, s * (side + 1))], 20, 99)
    for x, y in horn_holes(45):
        k -= cyl_z(M3 / 2, 0, 99, x, y) + cyl_z(COUNTER + 0.4, 0, YOKE_TOP - 6, x, y)
    k -= cyl_z(4.0, 0, 99)
    return k


def wire_cover():
    """Over the cables of one bending servo."""
    side = Y_BACK + 4.0
    c = box(-33, 8, side, side + 3.2, -9.3, 9.3) - box(-31.6, 9, side - 1, side + 1.9, -7.9, 7.9)
    return c


# --- the whole arm ------------------------------------------------------------------------------------------
def joint_pair(link):
    """Two servos, horns and bearings in a block at the origin, in the block's axes."""
    out = []
    for k, r in (("up", Rot(0, 0, 0)), ("down", Rot(180, 0, 0))):
        out += [part(f"servo {k}", r * Pos(0, 0, MID) * servo(), "servo", link), part(f"bearing {k}", r * bearing(SEAT), "bearing", link)]
    return out


def upper_parts():
    """Upper arm: both blocks, four servos, tube. Axes of the link."""
    out = []
    for end, put in (("shoulder", Pos(0, 0, 0)), ("elbow", Pos(UPPER, 0, 0) * Rot(0, 0, 180))):
        for k, r in (("up", Rot(0, 0, 0)), ("down", Rot(180, 0, 0))):
            out.append(part(f"block {end} {k}", put * r * block_half(), "print", "upper", file="block_half"))
        out += [part(f"{p.name} {end}", put * p.shape, p.kind, "upper") for p in joint_pair("upper")]
        out += [part(f"rod {end}", put * cyl_z(1.5, 3 - TOP, TOP - 3, x, y) , "screw", "upper") for x, y in BLOCK_BOLTS]
        for d in PLUG_BOLTS:
            for z in (-PLUG_BOLT_Z, PLUG_BOLT_Z):
                out.append(part(f"tube bolt {end}", put * bolt_y(BLOCK_X1 + d, z, -T_W / 2, T_W / 2), "screw", "upper"))
    out.append(part("upper tube", tube(BLOCK_X1, UPPER - BLOCK_X1), "alu", "upper"))
    return out


def hubs(link, where):
    """Two hubs and the two horns they hold."""
    out = []
    for k, r in (("up", Rot(0, 0, 0)), ("down", Rot(180, 0, 0))):
        out += [part(f"hub {where} {k}", r * hub(), "print", link, file="hub"), part(f"horn {where} {k}", r * Pos(0, 0, MID) * horn(), "horn", link)]
    return out


def bracket_parts():
    return [part("bracket", bracket(), "print", "bracket", file="bracket"), *hubs("bracket", "shoulder")]


def module_parts(link, name, put):
    """Servo, bearings and dish of a turning module; not the hub."""
    z = module_servo_z()
    return [part(f"servo {name}", put * Pos(0, 0, z) * servo(), "servo", link),
            part(f"bearing {name} a", put * bearing(-BEAR_A - B_T), "bearing", link), part(f"bearing {name} b", put * bearing(-BEAR_B - B_T), "bearing", link),
            part(f"spacer {name}", put * spacer(), "print", link, file="spacer"),
            part(f"ring {name}", put * ring(), "print", link, file="ring"), part(f"dish {name}", put * dish(), "print", link, file="dish"), part(f"cap {name}", put * cap(), "print", link, file="cap")]


def hub_parts(link, name, put):
    return [part(f"turn hub {name}", put * turn_hub(), "print", link, file="turn_hub"), part(f"disc {name}", put * turn_disc(), "print", link, file="turn_disc"),
            part(f"horn {name}", put * Pos(0, 0, module_servo_z()) * horn(), "horn", link)]


TURN = Pos(0, 0, YOKE_TOP) * Rot(0, 0, 180) * Rot(180, 0, 0)            # module axes to yoke axes at wrist turn 0
ROLL = Pos(FACE, 0, 0) * Rot(0, 90, 0)                                  # module axes to tilt axes


def fore_parts():
    put = Pos(FORE, 0, -DROP) * TURN
    out = [part("elbow fork", elbow_fork(), "print", "fore", file="elbow_fork"), *hubs("fore", "elbow"), part("fore tube", Pos(0, SIDE, 0) * tube(WEB1, TUBE_F1), "alu", "fore"),
           part("wrist housing", wrist_housing(), "print", "fore", file="wrist_housing"), *module_parts("fore", "turn", put)]
    for x, d in ((WEB1, 1), (TUBE_F1, -1)):
        for e in PLUG_BOLTS:
            for z in (-PLUG_BOLT_Z, PLUG_BOLT_Z):
                out.append(part("tube bolt", bolt_y(x + d * e, z, SIDE - T_W / 2, SIDE + T_W / 2), "screw", "fore"))
    return out


def yoke_parts():
    out = [part("yoke", yoke(), "print", "yoke", file="yoke"), *hub_parts("yoke", "turn", TURN)]
    for s in (-1, 1):
        put = Pos(0, s * YM, 0) * Rot(0, 0, 180)
        out.append(part(f"servo bend {s:+d}", put * _frame(servo(), "y" if s > 0 else "-y"), "servo", "yoke"))
        out.append(part(f"wire cover {s:+d}", (Rot(0, 0, 0) if s > 0 else Rot(180, 0, 0)) * wire_cover(), "print", "yoke", file="wire_cover"))
    return out


def tilt_parts():
    out = [part("tilt body", tilt_body(), "print", "tilt", file="tilt_body"), *module_parts("tilt", "roll", ROLL)]
    for s in (-1, 1):
        out.append(part(f"horn bend {s:+d}", Pos(0, s * YM, 0) * _frame(horn(), "-y" if s > 0 else "y"), "horn", "tilt"))
    return out


def roll_parts():
    """What turns with the hand."""
    return hub_parts("hand", "roll", ROLL)


LINKS = {"bracket": bracket_parts, "upper": upper_parts, "fore": fore_parts, "yoke": yoke_parts, "tilt": tilt_parts, "hand": roll_parts}


def place(fold=90.0, swing=0.0, turn=0.0, bend=0.0, roll=0.0):
    """{link: Location} in the bracket's axes. swing: upper arm from straight out, + counted left. fold: the angle between upper arm and
    forearm, 180 straight, towards +y of the forearm. turn about z, bend + down, roll about the hand's axis. Degrees."""
    up = Rot(0, 0, swing)
    fo = up * Pos(UPPER, 0, 0) * Rot(0, 0, 180 - fold)
    yo = fo * Pos(FORE, 0, -DROP) * Rot(0, 0, turn)
    ti = yo * Rot(0, bend, 0)
    return {"bracket": Rot(0, 0, 0), "upper": up, "fore": fo, "yoke": yo, "tilt": ti, "hand": ti * Rot(roll, 0, 0)}
