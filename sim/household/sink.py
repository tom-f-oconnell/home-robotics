"""A kitchen counter with a sink and a single-lever tap, as MJCF text (angles in degrees,
MuJoCo's default).

Counter frame: x along the counter, the front edge at y = 0, the wall behind at y = DEPTH.
The lever stands beside the tap and tips forward (towards the robot) to open. Sizes are
ordinary ones, not a measured kitchen's: outlet 24 cm above the counter and 22 cm in front of the tap."""

from __future__ import annotations

import numpy as np

from .shapes import v

TOP, DEPTH = 0.91, 0.63  # counter height and depth
SINK_X, SINK_Y, SINK_DEPTH = 0.27, (0.09, 0.50), 0.20  # half width, front and back edge
OUTLET = (0.0, 0.33, TOP + 0.24)
LEVER_BASE_Z, LEVER_LEN, LEVER_X, LEVER_Y = TOP + 0.10, 0.10, 0.075, 0.55
LEVER_MAX = np.radians(45)
FLOW_MAX = 95.0  # ml/s fully open (1.5 US gal/min)
LEVER_FRICTION = 0.35  # N m, about 4 N at the grip. ASSUMED; the US accessibility limit is 22 N


def counter(x0: float = -1.2, x1: float = 1.2, lever_side: int = 1) -> str:
    """The counter from x0 to x1 with the sink at x = 0. lever_side 1 = right of the tap, -1 = left."""
    c, (f, b), s = 'rgba="0.82 0.8 0.76 1"', SINK_Y, SINK_X
    cab = 'rgba="0.93 0.93 0.9 1"'

    def box(n, xa, xb, ya, yb, za, zb, col):
        return (f'<geom name="{n}" type="box" size="{v((xb - xa) / 2, (yb - ya) / 2, (zb - za) / 2)}" '
                f'pos="{v((xa + xb) / 2, (ya + yb) / 2, (za + zb) / 2)}" {col}/>')

    t = TOP - 0.03
    steel = 'rgba="0.7 0.72 0.74 1"'
    parts = [box("counter_left", x0, -s, 0, DEPTH, t, TOP, c), box("counter_right", s, x1, 0, DEPTH, t, TOP, c),
             box("counter_front", -s, s, 0, f, t, TOP, c), box("counter_back", -s, s, b, DEPTH, t, TOP, c),
             box("cabinet_left", x0, -s - 0.01, 0.02, DEPTH, 0, t, cab), box("cabinet_right", s + 0.01, x1, 0.02, DEPTH, 0, t, cab),
             box("cabinet_mid", -s - 0.01, s + 0.01, 0.02, DEPTH, 0, TOP - SINK_DEPTH - 0.01, cab),
             box("cabinet_front", -s - 0.01, s + 0.01, 0.02, f - 0.006, TOP - SINK_DEPTH - 0.01, t, cab),
             box("sink_floor", -s, s, f, b, TOP - SINK_DEPTH - 0.01, TOP - SINK_DEPTH, steel)]
    ox, oy, oz = OUTLET
    pipe = 'type="capsule" rgba="0.75 0.76 0.78 1"'
    zt = oz + 0.10
    parts += [f'<geom name="tap_post" {pipe} size="0.014" fromto="0 {LEVER_Y} {TOP} 0 {LEVER_Y} {zt}"/>',
              f'<geom name="tap_arm" {pipe} size="0.012" fromto="0 {LEVER_Y} {zt} {ox} {oy} {zt}"/>',
              f'<geom name="tap_nozzle" {pipe} size="0.012" fromto="{ox} {oy} {zt} {ox} {oy} {oz + 0.012}"/>',
              f'<geom name="tap_hub" type="cylinder" size="0.014" fromto="0 {LEVER_Y} {LEVER_BASE_Z} {lever_side * (LEVER_X + 0.012)} {LEVER_Y} {LEVER_BASE_Z}" rgba="0.75 0.76 0.78 1"/>']
    # fixed to the world, but a body of its own so that contacts name it
    return f"""<body name="counter">{chr(10).join(parts)}</body>
<body name="tap_lever" pos="{lever_side * LEVER_X} {LEVER_Y} {LEVER_BASE_Z}">
  <joint name="tap_lever" type="hinge" axis="1 0 0" range="0 {np.degrees(LEVER_MAX):.4f}" limited="true" frictionloss="{LEVER_FRICTION}" damping="0.05" armature="0.0005"/>
  <geom name="tap_lever" type="capsule" size="0.007" fromto="0 0 0.02 0 0 {LEVER_LEN}" mass="0.08" rgba="0.6 0.62 0.65 1" friction="1 0.01 0.001"/>
</body>"""


def items(lever_side: int = 1) -> list[dict]:
    return [dict(id="tap_lever", name="kitchen tap lever", kind="lever", sim_body="tap_lever", sim_joint="tap_lever",
                 location=dict(place="sink", pos=[lever_side * LEVER_X, LEVER_Y, LEVER_BASE_Z], known=True), size_m=[0.014, 0.014, LEVER_LEN],
                 grasp_points=dict(side=dict(pos=[0, 0, 0.082], approach=[0, 1, 0], opening=[1, 0, 0])),
                 hinge=dict(axis=[1, 0, 0], max_deg=45), uses=["open the kitchen tap: tip it forward"]),
            dict(id="tap", name="kitchen tap", kind="fixture", sim_body="counter", outlet=list(OUTLET), flow_ml_s=FLOW_MAX, lever="tap_lever",
                 location=dict(place="sink", pos=[0, 0, 0], known=True), uses=["fill things with water"])]
