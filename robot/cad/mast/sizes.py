"""Sizes of the base, mast and head, mm unless said. Everything else in this folder takes them from here.

Axes: x forwards, y to the robot's left, z up from the floor; 0 is midway between the drive wheels.
Chosen for our own needs (README.md, "What it has to do"), with makers' sizes for bought parts.
"""

# --- drive wheels: 6.5 in hoverboard hub motors. MEASURE YOURS: axle size, flat and tyre width differ between makers
WHEEL_D, WHEEL_W = 168.0, 50.0
WHEEL_R = WHEEL_D / 2
WHEEL_Y = 250.0  # middle of the tyre
AXLE_D, AXLE_L = 16.0, 50.0  # the stub that sticks out on the inner side
WHEEL_KG = 2.7

# --- frame: 30-series T-slot, 8 mm slots
RAIL_Y, RAIL_L = 190.0, 500.0  # 3060 on edge, two full bars
RAIL_X1 = 45.0  # front end
RAIL_X0 = RAIL_X1 - RAIL_L
RAIL_Z0, RAIL_Z1 = 104.0, 164.0
CROSS_L = 2 * RAIL_Y - 30  # between the rails
CROSS_X = (-60.0, -440.0)  # middles of the two cross beams, 3060 on edge

# --- mast: one square tube, a rail on its left and right face
TUBE, WALL = 76.2, 3.175  # 3 x 1/8 in, 6061-T6
TUBE_X = 0.0  # its middle
TUBE_Z0, TUBE_Z1 = 100.0, 1794.0
RAIL_W, RAIL_H, RAIL_PITCH = 15.0, 15.0, 60.0  # HGR15
BLOCK_L, BLOCK_W, BLOCK_H = 61.4, 34.0, 28.0  # HGH15CA; H is from the tube to the block's top
BLOCK_GAP = 4.0
CARRIAGE_T, CARRIAGE_W = 6.35, 101.6  # 1/4 x 4 in bar
CARRIAGE_L = 2 * BLOCK_L + BLOCK_GAP
TRAVEL = 1550.0
CARRIAGE_FACE = TUBE / 2 + BLOCK_H + CARRIAGE_T  # from the robot's middle to the face the arm bolts to

STRUT_Z = 620.0  # where the two struts meet the tube's back
