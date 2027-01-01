"""A Swiffer WetJet standing in a holder on the wall, for MuJoCo scenes.

From shop listings: 46 in (1.17 m) long, head 11 x 5 in, pad 11.3 x 5.4 in, about 3.7 lb
packed with its bottle, sprays about 48 cm ahead in half a second. Guesses: where the weight sits,
how stiff the joint is, the button (8 N, 4 mm, on the side of the grip that faces up
while mopping, under the thumb) and how wide the spray is. Nobody has measured a real one.

Mop frame (body `wetjet`): origin at the joint above the head, z up along the handle, x the
way the head points (away from the person mopping). The head hangs on two hinges.

The holder is an open fork on the wall (two prongs, 48 mm apart, 9 cm out from the wall so that fingers fit behind the grip): the mop stands on its own head and
leans into it, so nothing has to be snapped or hooked. A WetJet may stand up by itself, but
not reliably enough to grab in a hurry.
"""

from __future__ import annotations

import math

LENGTH = 1.17  # joint to the top end
GRIP_S = 0.90  # where the hand holds it, along the handle
BUTTON_S = 1.08  # the spray button
JOINT_H = 0.045  # joint above the floor when the pad is flat
PAD = (0.0685, 0.1435, 0.006)  # half sizes: fore-aft, across, thick
BUTTON_TRAVEL, BUTTON_FORCE = 0.004, 8.0
SPRAY_LEN, SPRAY_HALF_W = 0.48, (0.05, 0.18)  # reach ahead of the head; half width at the nozzle and at the far end
LEAN = math.radians(10)
FORK_S = 0.72
WALL_GAP = 0.235  # joint to the wall when parked


def parked_pose(wall_xy, yaw):
    """(position, quaternion) of the mop in its holder. wall_xy: the point on the wall's face;
    yaw: the way into the wall."""
    x, y = wall_xy[0] - WALL_GAP * math.cos(yaw), wall_xy[1] - WALL_GAP * math.sin(yaw)
    cy, sy, cl, sl = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(LEAN / 2), math.sin(LEAN / 2)
    return (x, y, JOINT_H), (cy * cl, -sy * sl, cy * sl, sy * cl)


def mjcf(wall_xy, yaw) -> str:
    (x, y, z), q = parked_pose(wall_xy, yaw)
    cy, sy, cl, sl = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(LEAN / 2), math.sin(LEAN / 2)
    zf = JOINT_H + FORK_S * math.cos(LEAN)
    plate = WALL_GAP - FORK_S * math.sin(LEAN) - 0.012  # the fork's back, from the wall
    grip = 'friction="1.0 0.02 0.0002" condim="4" solref="0.01 1" solimp="0.9 0.97 0.003"'
    prong = 'type="box" size="0.032 0.006 0.012" rgba="0.2 0.2 0.22 1" friction="0.3 0.005 0.0001"'
    stiff = BUTTON_FORCE / (1.25 * BUTTON_TRAVEL)  # preloaded by a quarter of its travel
    return f'''<body name="wetjet_holder" pos="{wall_xy[0]:.4f} {wall_xy[1]:.4f} {zf:.4f}" quat="{cy:.6f} 0 0 {sy:.6f}">
  <geom type="box" size="{plate / 2:.4f} 0.012 0.012" pos="{-plate / 2:.4f} 0 0" rgba="0.2 0.2 0.22 1"/>
  <geom type="box" size="0.004 0.036 0.012" pos="{-plate + 0.004:.4f} 0 0" rgba="0.2 0.2 0.22 1" friction="0.3 0.005 0.0001"/>
  <geom {prong} pos="{-plate - 0.03:.4f} 0.030 0"/><geom {prong} pos="{-plate - 0.03:.4f} -0.030 0"/>
</body>
<body name="wetjet" pos="{x:.5f} {y:.5f} {z + 0.001:.5f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"><freejoint name="wetjet_free"/>
  <geom name="wetjet_pole" type="cylinder" size="0.012" fromto="0 0 0.02 0 0 {GRIP_S - 0.05}" mass="0.25" rgba="0.75 0.77 0.8 1"/>
  <geom name="wetjet_grip" type="box" size="0.016 0.014 {(LENGTH - GRIP_S + 0.05) / 2:.4f}" pos="0 0 {(LENGTH + GRIP_S - 0.05) / 2:.4f}" mass="0.20"
        rgba="0.36 0.22 0.55 1" {grip}/>
  <geom name="wetjet_bottle" type="cylinder" size="0.038" fromto="-0.045 0 0.12 -0.045 0 0.30" mass="0.55" rgba="0.35 0.6 0.35 0.8"/>
  <body name="wetjet_button" pos="0.016 0 {BUTTON_S}">
    <joint name="wetjet_button" type="slide" axis="-1 0 0" range="0 {BUTTON_TRAVEL}" stiffness="{stiff:.0f}" springref="{-BUTTON_TRAVEL / 4}" damping="4"
           solreflimit="0.004 1"/>
    <geom name="wetjet_button" type="box" size="0.006 0.012 0.016" pos="0.005 0 0" mass="0.003" rgba="0.9 0.9 0.95 1" friction="1 0.02 0.0002"/>
  </body>
  <body name="wetjet_yoke" quat="{cl:.6f} 0 {-sl:.6f} 0"><joint name="wetjet_pitch" type="hinge" axis="0 1 0" range="-20 80" damping="0.01" frictionloss="0.01"/>
    <geom type="sphere" size="0.014" mass="0.03" contype="0" conaffinity="0" rgba="0.36 0.22 0.55 1"/>
    <body name="wetjet_head"><joint name="wetjet_roll" type="hinge" axis="1 0 0" range="-45 45" damping="0.01" frictionloss="0.01"/>
      <geom name="wetjet_shell" type="box" size="0.055 0.135 0.012" pos="0 0 -0.021" mass="0.40" rgba="0.36 0.22 0.55 1"/>
      <geom name="wetjet_pad" type="box" size="{PAD[0]} {PAD[1]} {PAD[2]}" pos="0 0 {-JOINT_H + PAD[2]}" mass="0.05" rgba="0.95 0.95 0.92 1"
            friction="0.45 0.005 0.0001" priority="1" condim="3"/>
      <site name="wetjet_nozzle" pos="{PAD[0]} 0 -0.02" size="0.006" rgba="0.2 0.4 0.9 1"/>
    </body>
  </body>
</body>'''


# hinge zero = parked: the head level, the handle leaning LEAN towards the wall
CONTACT = '''<contact><exclude body1="wetjet" body2="wetjet_head"/><exclude body1="wetjet" body2="wetjet_button"/></contact>'''


def item(wall_xy, yaw) -> dict:
    """Its entry in the house tool list."""
    (x, y, z), _ = parked_pose(wall_xy, yaw)
    return {
        "id": "swiffer_wetjet", "name": "Swiffer WetJet mop", "kind": "tool", "sim_body": "wetjet",
        "location": {"room": "hall", "place": "fork on the wall beside the doorway", "frame": "world",
                     "pos": [x, y, z], "yaw_deg": math.degrees(yaw), "lean_deg": math.degrees(LEAN), "known": True,
                     "rests_at": [x + FORK_S * math.sin(LEAN) * math.cos(yaw), y + FORK_S * math.sin(LEAN) * math.sin(yaw), z + FORK_S * math.cos(LEAN)]},
        "size_m": [0.032, 0.028, LENGTH],
        "uses": ["mopping hard floors"],
        "grasp_points": {"grip": {"pos": [0, 0, GRIP_S], "approach": [1, 0, 0], "opening": [0, -1, 0]}},
        "features": {"spray_button": {"pos": [0.027, 0, BUTTON_S], "press": [-1, 0, 0], "force_n": BUTTON_FORCE, "travel_m": BUTTON_TRAVEL}},
        "consumables": ["WetJet pad", "WetJet cleaning solution", "4 AA batteries"],
        "limits": ["Do not drive over floor that is still wet.", "Do not spray furniture, sockets or the cat.",
                   "Hard floors only."],
    }
