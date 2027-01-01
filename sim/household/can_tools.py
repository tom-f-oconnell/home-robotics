"""Things on the counter that let a robot with a two-finger hand open and empty a can: a holder that keeps
the can down, an opener with a thin toe that goes under the tab, a spoon, and a stand they hang in.
HYPOTHETICAL parts, sized to be 3D printed (toe: a steel strip). Each function returns MJCF text.

Both tools have the same handle, so the same grasp works for both: hand pointing down, fingers across y or
x. Friction alone does not hold the opener: a 40 N squeeze with rubber on rubber (1.5) gives 60 N, and the tab
needs 50 to 60 N; on one of the first four layouts tried it was pulled out of the hand. So the opener's handle has a ridge
that sits in a groove across the finger pads. The groove leaves other grips alone. Here it is only a higher friction (RIDGE).
Tool frame: origin at the middle of the handle, z up, the opener's toe points to +x.
"""

from __future__ import annotations

import math

import food_can

HANDLE_H = 0.056  # m
HANDLE_W = 0.018  # m across at its middle
TAPER = 0.0  # rad; the fingers' pads are flat and parallel, so a taper would leave only a line of contact
RIDGE = 3.0  # friction that stands in for the ridge in its groove, opener only
SHANK = 0.075  # m below the handle's flange
TOE_L, TOE_T, TOE_W = 0.0095, 0.0012, 0.008
FLANGE = 0.015  # half size
TOOL_Z = -HANDLE_H / 2 - 0.003  # flange middle in the tool's frame
TIP_Z = TOOL_Z - 0.002 - SHANK  # end of the shank
STAND_H = 0.200  # m from the counter to the top of the prongs
PRONG_GAP = 0.0105  # half the gap between the prongs


def _handle(rgba, grip=0.8):
    c, s = math.cos(TAPER / 2), math.sin(TAPER / 2)
    g = f'friction="{grip} 0.01 0.001" solref="0.004 1"' + (' priority="2"' if grip > 1.5 else '')  # priority: over the fingers' own 1.5; a rubber sleeve: the robot's fingers grip it like everything else (1.5)
    w = HANDLE_W / 2 - 0.003
    out = [f'<geom type="box" size="{w - .001:.4f} {w - .001:.4f} {HANDLE_H / 2}" mass="0.02" contype="0" conaffinity="0" rgba="{rgba}"/>']
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # four faces leaning outwards towards the top
        half = f"{0.003 if sx else w + .0025:.4f} {0.003 if sy else w + .0025:.4f} {HANDLE_H / 2}"
        out.append(f'<geom type="box" size="{half}" pos="{sx * w:.4f} {sy * w:.4f} 0" quat="{c:.6f} {-sy * s:.6f} {sx * s:.6f} 0" mass="0.004" {g} rgba="{rgba}"/>')
    out.append(f'<geom type="box" size="{FLANGE} {FLANGE} 0.002" pos="0 0 {TOOL_Z}" mass="0.004" friction="0.6 0.005 0.0001" rgba="{rgba}"/>')
    return "".join(out)


def opener(name="can_opener", pos=(0, 0, 0), yaw=0.0):
    z0 = TOOL_Z - 0.002
    steel = 'friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.99 0.999 0.0005" rgba="0.55 0.57 0.6 1"'
    q = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
    return (f'<body name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" quat="{q}"><freejoint/>{_handle("0.2 0.45 0.7 1", RIDGE)}'
            f'<geom type="box" size="0.0015 0.004 {SHANK / 2}" pos="0 0 {z0 - SHANK / 2:.5f}" mass="0.010" {steel}/>'
            f'<geom name="{name}_toe" type="box" size="{TOE_L / 2} {TOE_W / 2} {TOE_T / 2}" pos="{TOE_L / 2 + .0015:.5f} 0 {TIP_Z + TOE_T / 2:.5f}" mass="0.002" {steel}/>'
            # not a real part: it only touches a can's ring, and keeps the simulator from pulling the ring through the thin toe
            f'<geom type="box" size="{TOE_L / 2} {TOE_W / 2} 0.003" pos="{TOE_L / 2 + .0015:.5f} 0 {TIP_Z + TOE_T - .003:.5f}" mass="0" contype="4" conaffinity="0" rgba="0 0 0 0" solref="0.004 1" solimp="0.99 0.999 0.0005" friction="0.5 0.005 0.0001"/>'
            # a turned-up end, so that the ring stays on the toe
            f'<geom type="box" size="0.0004 {TOE_W / 2} 0.0008" pos="{TOE_L + .0011:.5f} 0 {TIP_Z + .0008:.5f}" mass="0.0005" {steel}/>'
            f'<site name="{name}_toe" pos="{TOE_L / 2 + .0015:.5f} 0 {TIP_Z + TOE_T:.5f}" size="0.001"/></body>')


def spoon(name="cat_spoon", pos=(0, 0, 0), yaw=0.0):
    z0 = TOOL_Z - 0.002
    q = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
    s = 'friction="0.4 0.005 0.0001" solref="0.004 1" rgba="0.8 0.8 0.83 1"'
    return (f'<body name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" quat="{q}"><freejoint/>{_handle("0.35 0.6 0.35 1")}'
            f'<geom name="{name}_blade" type="capsule" size="0.004" fromto="0 0 {z0:.5f} 0 0 {TIP_Z + .004:.5f}" mass="0.02" {s}/>'
            f'<site name="{name}_tip" pos="0 0 {TIP_Z + .004:.5f}" size="0.001"/></body>')


def stand(name="tool_stand", pos=(0, 0, 0), slots=(-0.07, 0.07)):
    """Two prongs per tool, open towards -y (the robot's side), on a post behind them. A tool hangs by its
    flange. Returns the body; slot_pose() says where a tool hangs."""
    w = 'friction="0.6 0.005 0.0001" rgba="0.9 0.9 0.9 1"'
    xs = [x for x in slots]
    g = [f'<geom type="box" size="{(max(xs) - min(xs)) / 2 + .03:.4f} 0.06 0.005" pos="{(max(xs) + min(xs)) / 2:.4f} 0.05 0.005" {w}/>']
    for x in xs:
        g.append(f'<geom type="box" size="0.022 0.006 {STAND_H / 2}" pos="{x:.4f} 0.045 {STAND_H / 2}" {w}/>')
        for sx in (-1, 1):
            xp = x + sx * (PRONG_GAP + 0.005)
            g.append(f'<geom type="box" size="0.005 0.030 0.003" pos="{xp:.4f} 0.010 {STAND_H - .003:.4f}" {w}/>')
            g.append(f'<geom type="box" size="0.005 0.0015 0.0015" pos="{xp:.4f} -0.0185 {STAND_H + .0015:.4f}" {w}/>')
    return f'<body name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}">{"".join(g)}</body>'


def slot_pose(stand_pos, x):
    """Where a tool's origin is when it hangs in the slot at x."""
    return (stand_pos[0] + x, stand_pos[1], stand_pos[2] + STAND_H + 0.002 - TOOL_Z + 0.0002)


# ------------------------------------------------------------------------------ can holder
LIP = 0.0035  # m the lips reach over the rim
SIDE_PLAY = 0.002  # m between the rim and the posts, on either side
LIP_HALF = 0.008  # half their width along x
PLATE_H = 0.032  # m: what the can stands on, so that the fingers have room below
SLIDE = 0.085  # m: where a can stands free on the rail, to +x of its place under the lips


def holder(name="can_holder", size="3oz", pos=(0, 0, 0), yaw=0.0):
    """Fixed to the counter (clamp or screws). The can stands on a narrow rail; a lip on either side (+y and
    -y) reaches 3 mm over its rim. It goes in from +x, along the rail, and is free on +x, -x and above.
    SLIDE further out on the rail it stands clear of everything, high enough for a level hand."""
    R, h = food_can.SIZES[size]["r"], food_can.SIZES[size]["h"]
    y = R + SIDE_PLAY
    ztop = PLATE_H + h + 0.0026  # play above the rim, so that the can slides in without rubbing on the rail
    w = 'friction="0.8 0.005 0.0001" solref="0.004 1" rgba="0.25 0.27 0.3 1"'
    smooth = w.replace("0.8 0.005", "0.2 0.005") + ' priority="1"'  # polished or taped: what leads the rim in
    g = [f'<geom type="box" size="{(R + SLIDE + .02) / 2:.4f} {R * .45:.4f} {PLATE_H / 2}" pos="{(SLIDE + .02 - R) / 2 + .002:.4f} 0 {PLATE_H / 2}" {w}/>',
         f'<geom type="box" size="0.02 {R + .03:.4f} 0.003" pos="0 0 0.003" {w}/>']
    for sy in (-1, 1):
        g.append(f'<geom type="box" size="{LIP_HALF} 0.005 {(ztop + .004) / 2:.5f}" pos="0 {sy * (y + .005):.5f} {(ztop + .004) / 2:.5f}" {smooth}/>')
        g.append(f'<geom name="{name}_lip{sy}" type="box" size="{LIP_HALF} {(LIP + SIDE_PLAY + .002) / 2:.5f} 0.002" pos="0 {sy * (R - LIP + (LIP + SIDE_PLAY + .002) / 2):.5f} {ztop + .002:.5f}" {w}/>')
        b = math.radians(59)  # a round peg that stops the can under the lips, out of the far finger's way
        g.append(f'<geom type="cylinder" size="0.003 {ztop / 2:.5f}" pos="{-(R + .0035) * math.cos(b):.5f} {sy * (R + .0035) * math.sin(b):.5f} {ztop / 2:.5f}" {w}/>')
        a = sy * math.radians(25)  # a flare that leads the rim in between the posts
        g.append(f'<geom type="box" size="0.013 0.002 {(ztop - PLATE_H * .6) / 2:.5f}" pos="{LIP_HALF + .0118:.5f} {sy * (y + .0074):.5f} {(ztop + PLATE_H * .6) / 2:.5f}" '
                 f'quat="{math.cos(a / 2):.6f} 0 0 {math.sin(a / 2):.6f}" {smooth}/>')
    q = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
    return f'<body name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" quat="{q}">{"".join(g)}</body>'


# ------------------------------------------------------------------ house tool list entries
def _grip(tool_z=0.0):
    # hand pointing down, fingers on the handle's +-y faces; the hand's front is the side away from the toe
    return dict(handle=dict(pos=[0, 0, tool_z], approach=[0, 0, -1], opening=[0, 1, 0]))


# the flange's edge away from the toe and the sides next to it: what the camera on the hand that holds the tool sees of it. Corners, in the tool's frame
SEEN = [[-0.006, FLANGE, TOOL_Z + 0.002], [-FLANGE, FLANGE, TOOL_Z + 0.002], [-FLANGE, -FLANGE, TOOL_Z + 0.002], [-0.006, -FLANGE, TOOL_Z + 0.002]]


def opener_item(name, pos, yaw):
    return dict(id=name, name="pull-tab opener (handle with a thin steel toe)", kind="tool", sim_body=name,
                location=dict(place="tool stand", pos=list(pos), yaw_deg=math.degrees(yaw), known=True, hangs=True, front=[0, -1, 0]),
                size_m=[HANDLE_W, HANDLE_W, HANDLE_H], grasp_points=_grip(), toe=dict(pos=[TOE_L / 2 + 0.0015, 0, TIP_Z], length=TOE_L, thickness=TOE_T, points=[1, 0, 0], seen=SEEN),
                uses=["get under a can's pull tab, lift it and peel the lid off", "carry the sharp lid, hanging from the toe"],
                limits=["A lid may hang on it: keep it upright until it is over the trash can."])


def spoon_item(name, pos, yaw):
    return dict(id=name, name="feeding spoon with a printed handle", kind="tool", sim_body=name,
                location=dict(place="tool stand", pos=list(pos), yaw_deg=math.degrees(yaw), known=True, hangs=True, front=[0, -1, 0]),
                size_m=[HANDLE_W, HANDLE_W, HANDLE_H], grasp_points=_grip(), tip=dict(pos=[0, 0, TIP_Z], radius=0.004, seen=SEEN), uses=["scrape round the inside of a can"])


def holder_item(name, pos, yaw):
    return dict(id=name, name="can holder", kind="fixture", sim_body=name, location=dict(place="counter", pos=list(pos), yaw_deg=math.degrees(yaw), known=True),
                seat=[0, 0, PLATE_H], entry=[SLIDE, 0, PLATE_H], uses=["keeps a can down while its lid is pulled off"])
