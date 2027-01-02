"""Sizes of the base, mast and head, mm unless said. Everything else in this folder takes them from here.

Axes: x forwards, y to the robot's left, z up from the floor; 0 is midway between the drive wheels.
Chosen for our own needs (requirements.md), with makers' sizes for bought parts.
"""

T = 6.35  # every plate is 1/4 in 6061

# --- drive wheels: 6.5 in hoverboard hub motors. MEASURE YOURS: axle, flat and tyre width differ between makers
WHEEL_D, WHEEL_W = 168.0, 50.0
WHEEL_R = WHEEL_D / 2
WHEEL_Y = 250.0  # middle of the tyre
AXLE_D, AXLE_L = 16.0, 50.0  # the stub on the inner side, from the motor's cover (WHEEL_Y - 28)
WHEEL_KG = 2.7

# --- frame: 30-series T-slot, 8 mm slots. Its height comes from the casters: a 125 mm wheel, 12 mm up when the axle
# is tilted to its stop, and some air have to pass below
RAIL_Y, RAIL_L = 195.0, 500.0  # two full bars of 3030
RAIL_X1 = -2.0  # front end
RAIL_X0 = RAIL_X1 - RAIL_L
RAIL_Z0, RAIL_Z1 = 145.0, 175.0
CROSS_L = 2 * RAIL_Y - 30  # between the rails
CROSS_X = (-59.45, -412.0, -487.0)  # middles of the three cross beams
FRONT_Z0 = 115.0  # the front one is 3060 on edge, its top level with the others

# --- pivoting rear axle (../rear_axle): what the frame sets for it
CASTER_Y = 176.5
AXIS_X = RAIL_X0 - 46.35  # where the casters swivel: 10 mm air, a 1/4 in plate and half the beam behind the frame
SHAFT_Z = RAIL_Z1 + T + 28.0  # a 1/4 in plate and a pillow block on top of the frame

# --- battery across the base, behind the lift motors; 5 lb weight plates on the inside of the side rails
BATTERY = (168.0, 260.0, 210.0)  # as it stands: x, y, z
BATTERY_X1 = -222.0  # its front
BATTERY_Z0 = 62.2
PLATE_D, PLATE_T, PLATE_KG, PLATES = 158.8, 20.3, 2.268, 6  # with four it falls at under 13 degrees since the arms and hands are drawn
PLATE_X = -288.0
PLATE_Z = 160.0  # their bolts go into the rails' inner slots
BALLAST = (38.1, 304.8, 25.4)  # steel bar, 1-1/2 x 1 x 12 in, between the two rear beams: the 20 mm rails make the top heavy
BALLAST_X, BALLAST_KG = (CROSS_X[1] + CROSS_X[2]) / 2, 2.3
HANGER_Y, HANGER_W, HANGER_T = 100.0, 38.1, 3.2  # two U-shaped hangers of 1/8 x 1-1/2 in steel bar, front to back

# --- mast: one square tube, a rail on its left and right face
TUBE, WALL = 76.2, 3.175  # 3 x 1/8 in, 6061-T6
TUBE_Z0, TUBE_Z1 = 100.0, 1806.0  # out of one 6 ft piece; the rest makes the struts' bracket
RAIL_W, RAIL_H, RAIL_PITCH, RAIL_KG_M = 20.0, 17.5, 60.0, 2.21  # HGR20: 15 mm ones would do, but only 20 mm ones are sold cheaply in this length
RAIL_X = -3.0  # its middle, a little behind the mast's, so that the blocks clear the belt
MRAIL_Z0, MRAIL_Z1 = 160.0, 1815.0  # 9 mm more than the tube at the top
BLOCK_L, BLOCK_W, BLOCK_H, BLOCK_UNDER = 77.5, 44.0, 30.0, 4.6  # HGH20CA; H is from the tube to the block's top
BLOCK_HOLES = (32.0, 36.0)  # M5, across and along
BLOCK_GAP = 4.0
CARRIAGE_W, CARRIAGE_L = 101.6, 140.0  # 1/4 x 4 in bar
CARRIAGE_IN = TUBE / 2 + BLOCK_H  # the plate's inner face, from the robot's middle
CARRIAGE_FACE = CARRIAGE_IN + T  # the face the arm bolts to
CARRIAGE_Z0, TRAVEL = 245.0, 1490.0  # its middle at the bottom, and how far up it goes
ARM_X, ARM_DZ = 42.0, 20.0  # M5 threads for the arm: at +-ARM_X, every ARM_DZ up the plate

# --- lift drive: HTD 5M belts 10 mm wide, 15 teeth (75 mm a turn), 3 N m NEMA 23 steppers
MOTOR_Z, MOTOR_Y = 82.0, 36.0  # both shafts run front to back, one each side of the middle; 50 mm of air under the motors
MOTOR, MOTOR_L, MOTOR_HOLES, MOTOR_PILOT = 57.0, 114.0, 47.14, 38.1
PULLEY_R, FLANGE_R, BELT_X, BELT_W, BELT_T = 11.94, 14.0, 26.0, 10.0, 3.6  # pitch radius; the belt's middle
MOTOR_L_LEFT = 152.0  # the left one has a spring brake built in: that arm carries the post, and could drop if its motor or relay went bad
IDLER_Z, IDLER_SLOT = 1828.0, 12.0  # idlers at their lowest, and how far up they can go to tighten the belts
FOOT_Z0, FOOT_Z1, FOOT_W = 50.0, 255.0, 152.4  # the back plate; above FOOT_STEP it is only as wide as the tube
FOOT_STEP = 173.0
FRONT_W = 101.6

STRUT_TOP = (-63.0, 46.0, 660.0)  # the two struts' rod ends, on a bracket on the tube's back
STRUT_FOOT = (-455.0, 172.0, 160.0)  # and on the inside of the side rails

# --- electronics on three plywood boards that lie on the frame. Sizes of the boxes are mostly guesses
ELECTRONICS = {
    "boards": {  # x0, x1, y0, y1
        "front": (-208.0, -76.0, -205.0, 205.0),
        "left rear": (-500.0, -398.0, 58.0, 136.0),
        "right rear": (-500.0, -398.0, -136.0, -58.0),
    },
    "things": {  # board, x, y, (length along x, along y, height)
        "computer": ("front", -146.0, 138.0, (130.0, 130.0, 50.0)),
        "12 V converter": ("front", -146.0, 24.0, (100.0, 85.0, 45.0)),
        "motor board": ("front", -146.0, -52.0, (136.0, 50.0, 30.0)),
        "fuse block": ("front", -146.0, -106.0, (85.0, 48.0, 38.0)),
        "stop relay, base relay": ("front", -146.0, -166.0, (100.0, 50.0, 40.0)),
        "lift drivers, relays, resistors": ("left rear", -449.0, 97.0, (96.0, 70.0, 45.0)),
        "switch ESP32, current sensor": ("right rear", -449.0, -97.0, (90.0, 70.0, 30.0)),
    },
}

# --- head: two STS3215 servos and a Luxonis OAK-D. The pan servo sits inside the top of the mast
SERVO = (45.3, 24.8, 34.0)  # length, width, and along its axis without horns; MEASURE YOURS
SERVO_AXIS = 10.8  # from the nearer short end to the axis
HORN_R, HORN_H = 10.0, 3.5
PAN_X, PAN_Z0 = 2.0, 1770.0
TILT_X, TILT_Z = 86.0, 1890.0  # the tilt axis, far enough forward that the camera can look down in front of the top plates
CAMERA = (33.0, 110.0, 54.5)  # OAK-D: deep, wide, high. Not in the data sheet's text: MEASURE YOURS
CAMERA_BACK = 23.0  # from the tilt axis to the camera's back
CAMERA_HOLES = 75.0  # two M4 on its back
TILT_RANGE = (-75.0, 30.0)  # degrees, down and up
PAN_RANGE = (-100.0, 100.0)

# --- cover: sprung skirts round the base, a gable roof behind the mast, and a hump over the two struts
SKIRT_T, GIVE, SKIRT_Z0, EAVES, RIDGE = 4.0, 15.0, 25.0, 205.0, 545.0
OUTLINE = ((105.0, 300.0), (-598.0, 300.0), (-672.0, 217.0))  # left half, front to back
ROOF_FRONT = -76.0  # the roof starts behind the mast; in front of it only flat lids over the wheels
LID_Z = 180.0
