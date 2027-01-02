"""MuJoCo scene: a Prusa MK3S-like printer on a table, its removable magnetic steel
sheet with a finished print stuck to it, a waste bin and a wiping pad.

World frame: x to the right of the table, y away from the robot (into the printer),
z up. The table is fixed. Everything else is placed per layout (see `layout`): the
printer stands on the table at `printer_xy`, turned by `printer_yaw` (the printer's own
frame has its origin at the front-centre of its footprint, y into the printer); the
bin, the pad's stand and the robot's start pose vary too.

What is modelled physically: the sheet's mass, friction, the magnet (an adhesion
actuator on the heatbed), the two rear locating pins and the sheet's notches, the
print's mass and friction once it is loose, the gantry as an obstacle, the bin.

What is a proxy (see PROXIES, printed into every run report):
  * the steel sheet is two rigid halves joined by a stiff hinge along its centre line
    (y axis), so "flexing" is a bend at one line rather than a smooth curve;
  * the print's adhesion is a weld that breaks once the sheet is bent past
    BOND_BREAK_DEG (real PEI releases on bending, by an amount that depends on the
    material and the bed temperature);
  * dirt is a grid of virtual spots on the sheet, cleaned when the pad presses on
    them (> WIPE_FORCE_N); there is no fluid or residue simulation;
  * the printer's axes are not simulated: the bed sits at its "presented" position and
    the gantry height is set from the (mock) OctoPrint state.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3] / "robot" / "aharobot"))
import variants  # noqa: E402

TABLE_Z = 0.75  # table top
TABLE_X = (-0.70, 0.70)
TABLE_Y = (0.0, 0.70)
BED_TOP = TABLE_Z + 0.075  # heatbed top surface
SHEET_W, SHEET_D, SHEET_T = 0.254, 0.241, 0.0011  # approx. Prusa MK3S sheet, 1.1 mm with PEI
SHEET_FRONT = 0.050  # y of the sheet's front edge when seated
SHEET_CENTER = np.array([0.0, SHEET_FRONT + SHEET_D / 2, BED_TOP + SHEET_T / 2])
TAB_W, TAB_D = 0.030, 0.025  # front corner tabs, overhanging the bed
TAB_X = SHEET_W / 2 - TAB_W / 2 - 0.004  # tab centres at +-TAB_X
PIN_X, PIN_R, PIN_H = 0.090, 0.0035, 0.004  # rear locating pins
NOTCH_W, NOTCH_D = 0.010, 0.008
BED_W, BED_D = 0.254, 0.236
GANTRY_Y = SHEET_FRONT + SHEET_D - 0.035  # x-axis rods cross over the rear of the bed
BIN = dict(x=-0.60, y=-0.45, w=0.30, d=0.30, h=0.32)  # on the floor, front-left of the table (nominal spot)
CHASSIS = variants.CHASSIS  # robot base footprint in its own frame
PAD_SIZE = (0.06, 0.09, 0.04)
PAD_STAND_H = 0.06  # the pad sits on a small stand so a level gripper can take it by its sides
PAD_HOME = np.array([-0.38, 0.10, TABLE_Z + PAD_STAND_H + PAD_SIZE[2] / 2])
BOND_BREAK_DEG = 6.0
# Bend stiffness of the hinge. A 0.5 mm steel sheet 241 mm deep has D = E t^3 / 12 * depth
# ~ 0.5 N*m^2; bowing it 10 deg over ~0.2 m takes ~0.44 N*m, i.e. ~2.5 N*m/rad.
HINGE_K = 2.5
# A loose stand on the table that the sheet is bowed over: a foot, an upright plate, and a bar along its top.
# High enough for the lower half of a hand (10 cm below its fingers) to pass over the table, and for the arm on
# the 45 cm post, whose hand can't get a level grip lower than 60 cm above the floor.
STAND_FOOT, STAND_H, STAND_MASS = (0.14, 0.24), 0.17, 1.0
MAGNET_N = 30.0  # adhesion gain (N) of the magnetic heatbed, with the sheet flat on it
MAGNET_REACH = 0.003  # m: the pull on a piece of the sheet falls by a factor e over this much gap (a guess)
WIPE_FORCE_N = 2.0
PROXIES = (
    "sheet bends only at its centre line (two rigid halves on a sprung hinge, 2.5 N*m/rad)",
    f"print adhesion is a weld that breaks when the sheet is bent past {BOND_BREAK_DEG} deg",
    f"magnet: {MAGNET_N:.0f} N on the flat sheet, falling by e per {MAGNET_REACH * 1000:.0f} mm of gap (both guesses)",
    "dirt is virtual spots, cleaned when the pad presses on them",
    "printer axes are not simulated; gantry height comes from the mock OctoPrint state",
)


@dataclass
class PrintSpec:
    size: tuple[float, float, float] = (0.040, 0.030, 0.020)  # x, y, z extents
    xy: tuple[float, float] = (-0.055, 0.17)  # position on the sheet (left half), in the printer's frame
    mass: float = 0.015


def _rz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class Layout:
    seed: int | None = 0
    prints: list[PrintSpec] = field(default_factory=lambda: [PrintSpec()])
    gantry_z: float = BED_TOP + 0.150  # after end G-code / OctoPrint "G1 Z150"
    dirt: np.ndarray = None  # (N, 2) sheet-local x, y of dirt spots
    printer_xy: tuple[float, float] = (0.0, 0.0)  # printer frame origin on the table (world)
    printer_yaw: float = 0.0
    bin_xy: tuple[float, float] = (BIN["x"], BIN["y"])
    bin_yaw: float = 0.0
    pad_xy: tuple[float, float] = (float(PAD_HOME[0]), float(PAD_HOME[1]))
    pad_yaw: float = 0.0
    start_base: tuple[float, float, float] = (0.0, -1.0, np.pi / 2)  # robot x, y, heading
    stand_xy: tuple[float, float] = (0.55, 0.13)  # the press stand, on the table right of the printer
    stand_yaw: float = 0.0

    def printer_R(self) -> np.ndarray:
        return _rz(self.printer_yaw)

    def to_world(self, local) -> np.ndarray:
        """A point in the printer's frame -> world."""
        return self.printer_R() @ np.asarray(local, float) + [self.printer_xy[0], self.printer_xy[1], 0.0]

    def seat_pose(self):
        """Pose of the sheet's frame when it sits correctly on the heatbed."""
        return self.to_world(SHEET_CENTER), self.printer_R()

    def pad_home(self) -> np.ndarray:
        return np.array([self.pad_xy[0], self.pad_xy[1], PAD_HOME[2]])

    def describe(self) -> dict:
        """The layout in plain numbers, for the run report."""
        p = self.prints[0]
        return {"printer_xy_m": [round(float(v), 3) for v in self.printer_xy],
                "printer_yaw_deg": round(float(np.degrees(self.printer_yaw)), 1),
                "bin_xy_m": [round(float(v), 3) for v in self.bin_xy],
                "bin_yaw_deg": round(float(np.degrees(self.bin_yaw)), 1),
                "pad_xy_m": [round(float(v), 3) for v in self.pad_xy],
                "pad_yaw_deg": round(float(np.degrees(self.pad_yaw)), 1),
                "stand_xy_m": [round(float(v), 3) for v in self.stand_xy],
                "stand_yaw_deg": round(float(np.degrees(self.stand_yaw)), 1),
                "robot_start": [round(float(self.start_base[0]), 3), round(float(self.start_base[1]), 3),
                                round(float(np.degrees(self.start_base[2])), 1)],
                "print_size_mm": [round(float(v) * 1000) for v in p.size],
                "print_mass_g": round(float(p.mass) * 1000, 1)}


def _rects_overlap(c1, h1, a1, c2, h2, a2) -> bool:
    """Whether two rectangles (centre, half extents, turn about z) overlap (separating
    axes). Plain floats: it is called for every sampled pose of every candidate route."""
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    ux1, uy1, ux2, uy2 = math.cos(a1), math.sin(a1), math.cos(a2), math.sin(a2)
    c = abs(ux1 * ux2 + uy1 * uy2)  # |cos| and |sin| of the angle between the rectangles
    s = abs(ux1 * uy2 - uy1 * ux2)
    return not (abs(dx * ux1 + dy * uy1) > h1[0] + h2[0] * c + h2[1] * s
                or abs(-dx * uy1 + dy * ux1) > h1[1] + h2[0] * s + h2[1] * c
                or abs(dx * ux2 + dy * uy2) > h2[0] + h1[0] * c + h1[1] * s
                or abs(-dx * uy2 + dy * ux2) > h2[1] + h1[0] * s + h1[1] * c)


def chassis_blocked(lay: Layout, x, y, yaw, margin=0.03) -> bool:
    """True if the robot's chassis footprint at base pose (x, y, yaw) comes within `margin`
    of the table (the base cannot go under it: the lift column would hit the top) or the
    bin. This is the quick 2-D test used to search for routes and standing spots; the
    route the robot then takes is also checked with its full collision shapes."""
    (x0, x1), (y0, y1) = CHASSIS
    c, s = math.cos(yaw), math.sin(yaw)
    lc = ((x0 + x1) / 2, (y0 + y1) / 2)
    centre = (x + c * lc[0] - s * lc[1], y + s * lc[0] + c * lc[1])
    half = ((x1 - x0) / 2, (y1 - y0) / 2)
    table_c = ((TABLE_X[0] + TABLE_X[1]) / 2, TABLE_Y[0] + 1.5)  # everything behind the table's front edge
    table_h = ((TABLE_X[1] - TABLE_X[0]) / 2 + margin, 1.5 + margin)
    if _rects_overlap(centre, half, yaw, table_c, table_h, 0.0):
        return True
    return _rects_overlap(centre, half, yaw, lay.bin_xy, (BIN["w"] / 2 + margin, BIN["d"] / 2 + margin), lay.bin_yaw)


def layout(seed: int | None = 0, vary: bool = True) -> Layout:
    """The layout for a seed. Always random: the print's size, mass and spot on the sheet,
    and the dirt spots. With vary=True (the default) also: where the printer stands on
    the table and how it is turned, where the bin and the pad's stand are and how they
    are turned, and where the robot starts. seed=None or vary=False gives the nominal
    room, which is handy for debugging one skill."""
    rng = np.random.default_rng(seed)
    sx, sy, sz = rng.uniform([0.025, 0.025, 0.010], [0.060, 0.060, 0.040])
    x = rng.uniform(-SHEET_W / 2 + 0.03 + sx / 2, -0.01 - sx / 2)  # left half
    y = rng.uniform(SHEET_FRONT + 0.06 + sy / 2, SHEET_FRONT + SHEET_D - 0.05 - sy / 2)
    gx, gy = np.meshgrid(np.linspace(-0.10, 0.10, 6), np.linspace(-0.095, 0.095, 6))
    dirt = np.stack([gx.ravel(), gy.ravel()], 1) + rng.normal(0, 0.004, (36, 2))
    lay = Layout(seed, [PrintSpec((sx, sy, sz), (x, y), 1240 * sx * sy * sz * 0.25 + 0.003)], dirt=dirt)
    if seed is None or not vary:
        return lay
    lay.printer_xy = (float(rng.uniform(-0.10, 0.15)), float(rng.uniform(-0.03, 0.04)))
    lay.printer_yaw = float(np.radians(rng.uniform(-10, 10)))
    # the pad's stand: on the table, left of the printer, near the front edge
    lay.pad_xy = (lay.printer_xy[0] - 0.20 - float(rng.uniform(0.10, 0.22)), float(rng.uniform(0.07, 0.13)))
    lay.pad_yaw = float(np.radians(rng.uniform(-15, 15)))
    for _ in range(500):  # the bin and the robot's start pose must not overlap
        lay.bin_xy = (float(rng.uniform(-0.80, -0.45)), float(rng.uniform(-0.65, -0.40)))
        lay.bin_yaw = float(np.radians(rng.uniform(-20, 20)))
        lay.start_base = (float(rng.uniform(-0.25, 0.45)), float(rng.uniform(-1.25, -0.90)),
                          float(np.pi / 2 + rng.uniform(-0.4, 0.4)))
        if not chassis_blocked(lay, *lay.start_base, margin=0.08):
            break
    # the press stand: right of the printer, with room for the sheet between them, and near the front edge
    lay.stand_xy = (float(rng.uniform(max(0.50, lay.printer_xy[0] + 0.43), 0.62)), float(rng.uniform(0.125, 0.15)))
    lay.stand_yaw = float(np.radians(rng.uniform(-8, 8)))
    return lay


def _half(sign: int) -> str:
    """Geoms of one sheet half (sign -1 = left, +1 = right) in the sheet frame (origin at
    the sheet centre, on the hinge line). A rear strip with a notch around the pin."""
    hw = SHEET_W / 4
    cx = sign * hw
    t = SHEET_T / 2
    main_d = SHEET_D - NOTCH_D
    g = [f'<geom name="sheet_{"lr"[sign > 0]}_main" class="sheet" type="box" pos="{cx:.5f} {-NOTCH_D / 2:.5f} 0" '
         f'size="{hw:.5f} {main_d / 2:.5f} {t:.5f}"/>']
    # rear strip, split around the pin notch at x = sign * PIN_X
    y = SHEET_D / 2 - NOTCH_D / 2
    inner = (0.0, sign * (PIN_X - NOTCH_W / 2)) if sign > 0 else (sign * (PIN_X - NOTCH_W / 2), 0.0)
    outer = (sign * (PIN_X + NOTCH_W / 2), sign * SHEET_W / 2)
    for k, (a, b) in enumerate((inner, outer)):
        lo, hi = min(a, b), max(a, b)
        g.append(f'<geom class="sheet" type="box" pos="{(lo + hi) / 2:.5f} {y:.5f} 0" '
                 f'size="{(hi - lo) / 2:.5f} {NOTCH_D / 2:.5f} {t:.5f}"/>')
    # front corner tab
    g.append(f'<geom name="tab_{"lr"[sign > 0]}" class="sheet" type="box" pos="{sign * TAB_X:.5f} {-SHEET_D / 2 - TAB_D / 2 + 0.0005:.5f} 0" '
             f'size="{TAB_W / 2:.5f} {TAB_D / 2:.5f} {t:.5f}" rgba="0.75 0.6 0.25 1"/>')
    return "\n".join(g)


def _q(yaw: float) -> str:
    return f"{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"


def _v(p) -> str:
    return " ".join(f"{float(x):.5f}" for x in p)


def build_mjcf(lay: Layout) -> str:
    P, pq = lay.to_world, _q(lay.printer_yaw)  # printer frame -> world, and its orientation
    bed_c = (0.0, SHEET_FRONT + BED_D / 2 + 0.002, BED_TOP - 0.003)
    half_mass = 7850 * 0.0005 * SHEET_W * SHEET_D / 2 + 0.01
    pins = "\n".join(
        f'<geom name="pin_{n}" type="cylinder" size="{PIN_R} {PIN_H / 2}" '
        f'pos="{x} {SHEET_FRONT + SHEET_D - NOTCH_D / 2} {BED_TOP + PIN_H / 2}" rgba="0.8 0.8 0.8 1"/>'
        for n, x in (("l", -PIN_X), ("r", PIN_X)))
    prints = []
    welds = []
    for i, p in enumerate(lay.prints):
        sx, sy, sz = p.size
        prints.append(f'''
    <body name="print{i}" pos="{_v(P([p.xy[0], p.xy[1], BED_TOP + SHEET_T + sz / 2 + 0.0001]))}" quat="{pq}">
      <freejoint name="print{i}_free"/>
      <geom name="print{i}" type="box" size="{sx / 2} {sy / 2} {sz / 2}" mass="{p.mass}" rgba="0.9 0.35 0.1 1"
            friction="0.6 0.01 0.001" condim="4"/>
    </body>''')
        welds.append(f'<weld name="bond{i}" body1="print{i}" body2="sheet_l" solref="0.004 1"/>')
    g = lay.gantry_z
    b = BIN
    wall = 0.006
    bin_geoms = "\n".join([
        f'<geom type="box" size="{b["w"]/2} {b["d"]/2} 0.02" pos="0 0 0.02"/>',  # thick floor: thin ones let fast small parts tunnel
        f'<geom type="box" size="{wall/2} {b["d"]/2} {b["h"]/2}" pos="{-b["w"]/2} 0 {b["h"]/2}"/>',
        f'<geom type="box" size="{wall/2} {b["d"]/2} {b["h"]/2}" pos="{b["w"]/2} 0 {b["h"]/2}"/>',
        f'<geom type="box" size="{b["w"]/2} {wall/2} {b["h"]/2}" pos="0 {-b["d"]/2} {b["h"]/2}"/>',
        f'<geom type="box" size="{b["w"]/2} {wall/2} {b["h"]/2}" pos="0 {b["d"]/2} {b["h"]/2}"/>',
    ])
    fx, fy = STAND_FOOT
    return f'''<mujoco model="print bed">
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="10"/>
  <statistic center="0 0.2 0.9" extent="1.4"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global azimuth="210" elevation="-25" offwidth="1280" offheight="960"/>
  </visual>
  <default>
    <default class="sheet">
      <geom friction="0.8 0.01 0.001" condim="4" rgba="0.15 0.15 0.15 1" solref="0.004 1" margin="0.0005"/>
    </default>
  </default>
  <asset>
    <texture type="2d" name="floor" builtin="checker" rgb1="0.55 0.5 0.45" rgb2="0.5 0.45 0.4" width="300" height="300"/>
    <material name="floor" texture="floor" texrepeat="6 6"/>
  </asset>
  <worldbody>
    <light pos="0 -0.5 2.5" dir="0 0.3 -1" directional="true"/>
    <body name="view_target" pos="-0.15 -0.35 0.60"/>
    <camera name="overview" pos="-1.75 -2.15 1.95" mode="targetbody" target="view_target" fovy="52"/>
    <camera name="side" pos="-1.6 -0.5 1.3" mode="targetbody" target="bin" fovy="60"/>
    <!-- an OctoPrint-style webcam on a stalk above the front of the printer -->
    <camera name="printer_cam" pos="{_v(P([0.0, -0.12, 1.30]))}" mode="targetbody" target="heatbed" fovy="50"/>
    <geom name="floor" type="plane" size="4 4 0.05" material="floor"/>
    <body name="table">
      <geom name="table_top" type="box" size="{(TABLE_X[1]-TABLE_X[0])/2} {(TABLE_Y[1]-TABLE_Y[0])/2} 0.02"
            pos="0 {(TABLE_Y[0]+TABLE_Y[1])/2} {TABLE_Z-0.02}" rgba="0.6 0.45 0.3 1"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z-0.04)/2}" pos="{TABLE_X[0]+0.05} 0.05 {(TABLE_Z-0.04)/2}" rgba="0.5 0.38 0.25 1"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z-0.04)/2}" pos="{TABLE_X[1]-0.05} 0.05 {(TABLE_Z-0.04)/2}" rgba="0.5 0.38 0.25 1"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z-0.04)/2}" pos="{TABLE_X[0]+0.05} 0.65 {(TABLE_Z-0.04)/2}" rgba="0.5 0.38 0.25 1"/>
      <geom type="box" size="0.03 0.03 {(TABLE_Z-0.04)/2}" pos="{TABLE_X[1]-0.05} 0.65 {(TABLE_Z-0.04)/2}" rgba="0.5 0.38 0.25 1"/>
    </body>
    <body name="printer" pos="{_v(P([0, 0, 0]))}" quat="{pq}">
      <!-- Y-axis base and the heatbed at its presented position -->
      <geom name="printer_base" type="box" size="0.20 0.19 0.025" pos="0 0.25 {TABLE_Z+0.025}" rgba="0.2 0.2 0.22 1"/>
      <geom name="y_carriage" type="box" size="0.11 0.11 0.012" pos="0 {bed_c[1]} {BED_TOP-0.03}" rgba="0.3 0.3 0.3 1"/>
      <!-- frame plate behind the bed, Z rods, x gantry -->
      <geom name="frame" type="box" size="0.25 0.012 0.21" pos="0 {SHEET_FRONT+SHEET_D+0.03} {TABLE_Z+0.21}" rgba="0.85 0.4 0.1 1"/>
      <geom name="z_left" type="box" size="0.03 0.02 0.21" pos="-0.22 {GANTRY_Y} {TABLE_Z+0.21}" rgba="0.2 0.2 0.22 1"/>
      <geom name="z_right" type="box" size="0.03 0.02 0.21" pos="0.22 {GANTRY_Y} {TABLE_Z+0.21}" rgba="0.2 0.2 0.22 1"/>
      <geom name="frame_top" type="box" size="0.25 0.03 0.015" pos="0 {GANTRY_Y} {TABLE_Z+0.43}" rgba="0.85 0.4 0.1 1"/>
      {pins}
    </body>
    <body name="gantry" mocap="true" pos="{_v(P([0, GANTRY_Y, g]))}" quat="{pq}">
      <geom name="x_rods" type="box" size="0.21 0.025 0.012" rgba="0.6 0.6 0.65 1"/>
      <geom name="extruder" type="box" size="0.035 0.04 0.05" pos="0.06 -0.01 0.0" rgba="0.85 0.4 0.1 1"/>
    </body>
    <body name="heatbed" pos="{_v(P(bed_c))}" quat="{pq}">
      <geom name="heatbed" type="box" size="{BED_W/2} {BED_D/2} 0.003" rgba="0.75 0.75 0.75 1" friction="0.5 0.01 0.001"/>
    </body>
    <body name="sheet_l" pos="{_v(P(SHEET_CENTER))}" quat="{pq}">
      <freejoint name="sheet_free"/>
      <inertial pos="{-SHEET_W/4} 0 0" mass="{half_mass:.4f}" diaginertia="0.0012 0.0006 0.0018"/>
      {_half(-1)}
      <site name="sheet_center" pos="0 0 {SHEET_T/2}" size="0.003"/>
      <body name="sheet_r">
        <joint name="sheet_flex" type="hinge" axis="0 1 0" range="-0.6 0.6" stiffness="{HINGE_K}" damping="0.02"/>
        <inertial pos="{SHEET_W/4} 0 0" mass="{half_mass:.4f}" diaginertia="0.0012 0.0006 0.0018"/>
        {_half(1)}
      </body>
    </body>
    {"".join(prints)}
    <body name="bin" pos="{lay.bin_xy[0]:.5f} {lay.bin_xy[1]:.5f} 0" quat="{_q(lay.bin_yaw)}">
      <!-- looks straight down into the bin and at the floor around it (a ceiling or shelf camera) -->
      <camera name="bin_cam" pos="0 0 1.30" xyaxes="1 0 0 0 1 0" fovy="46"/>
      {bin_geoms}
    </body>
    <body name="press_stand" pos="{lay.stand_xy[0]:.5f} {lay.stand_xy[1]:.5f} {TABLE_Z}" quat="{_q(lay.stand_yaw)}">
      <freejoint name="stand_free"/>
      <geom name="stand_foot" type="box" size="{fx/2} {fy/2} 0.006" pos="0 0 0.006" mass="{0.6*STAND_MASS}" rgba="0.9 0.8 0.2 1" friction="0.5 0.01 0.001"/>
      <geom name="stand_plate" type="box" size="0.006 {fy/2} {(STAND_H-0.024)/2}" pos="0 0 {STAND_H/2}" mass="{0.3*STAND_MASS}" rgba="0.9 0.8 0.2 1"/>
      <geom name="bend_bar" type="box" size="0.006 {fy/2} 0.006" pos="0 0 {STAND_H-0.006}" mass="{0.1*STAND_MASS}" rgba="0.9 0.8 0.2 1" friction="0.4 0.01 0.001"/>
    </body>
    <geom name="pad_stand" type="box" size="0.025 0.04 {PAD_STAND_H/2}" pos="{lay.pad_xy[0]:.5f} {lay.pad_xy[1]:.5f} {TABLE_Z + PAD_STAND_H/2}" quat="{_q(lay.pad_yaw)}" rgba="0.4 0.4 0.4 1" friction="0.9 0.01 0.001"/>
    <body name="wipe_pad" pos="{_v(lay.pad_home())}" quat="{_q(lay.pad_yaw)}">
      <freejoint name="pad_free"/>
      <geom name="wipe_pad" type="box" size="{PAD_SIZE[0]/2} {PAD_SIZE[1]/2} {PAD_SIZE[2]/2}" mass="0.05" rgba="0.3 0.6 0.9 1"
            friction="0.9 0.01 0.001" condim="4" solref="0.01 1"/>
    </body>
  </worldbody>
  <actuator>
    <adhesion name="magnet" body="heatbed" ctrlrange="0 1" gain="{MAGNET_N}"/>
  </actuator>
  <equality>
    {"".join(welds)}
  </equality>
  <contact>
    <exclude body1="sheet_l" body2="sheet_r"/>
  </contact>
</mujoco>'''
