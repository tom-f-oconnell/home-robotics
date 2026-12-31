"""Unloading-specific grasp and place poses for AhaRobot.

Pure geometry: given an item's current pose, return TCP frames for grasping it, and
given a storage spot, the item pose to put it in. Motion, base placement and gripper
closing live in robot/aharobot/grasping.py (shared with dishwasher loading).

TCP frame convention (shared with grasping.py): z = approach direction (out of the
gripper), y = finger opening direction. Rotation matrices have these as columns.
"""

from __future__ import annotations

import numpy as np

from . import scene
from .items import ITEM_TYPES

DOWN = np.array([0, 0, -1.0])


def _frame(z, y_hint):
    """Rotation with columns (x, y, z): z given, y as close to y_hint as possible."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    y = np.asarray(y_hint, float) - z * (np.asarray(y_hint, float) @ z)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(z, [1.0, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1.0, 0])
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def grasp_poses(item_type: str, pos, R, finger_depth: float = 0.04, max_open: float = 0.12):
    """Candidate TCP poses [(name, tcp_pos, tcp_R, opening)] to pick an item from
    the dishwasher, best first. `pos`, `R`: the item body's pose. `opening` is the
    per-finger opening (m) to pre-shape to, so neighbours aren't hit."""
    spec = ITEM_TYPES[item_type]
    R = np.asarray(R)
    pos = np.asarray(pos)
    out = []
    if spec.kind == "cutlery":
        # Standing in the basket: grasp the upper end from above, fingers across the
        # flat face so they pinch its thickness.
        axis = R[:, 0]  # handle -> head
        up_end = axis if axis[2] > 0 else -axis
        L, _, _, head_len = spec.dims
        tip = pos + up_end * L / 2
        head_up = axis[2] > 0
        depth = finger_depth
        if head_up and item_type in ("fork", "spoon", "teaspoon"):
            # pinch the neck just below the bowl / tines, not the curved head itself
            depth = head_len + 0.005
        tcp = tip - up_end * (0.015 + depth)
        if abs(axis[2]) > 0.4:
            # approach along the shaft, so a piece slumped against the basket wall
            # is pinched square-on; straight down as a fallback
            out.append(("cutlery_top_along", tcp, _frame(-up_end, R[:, 2]), 0.02))
            out.append(("cutlery_top", tcp, _frame(DOWN, R[:, 2]), 0.02))
            # A piece leaning over in a basket leaves no room above and below it for fingers
            # pinching its thickness. Fingers closing on its two edges stay square to it
            # however far it leans, coming straight down or partly along the shaft.
            width = (spec.dims[2] if head_up else spec.dims[1]) / 2  # of the end being pinched
            for back in (0.010, 0.018, 0.03, 0.045):
                for share in (0.0, 0.5, 1.0):  # along the shaft: fingers stay beyond its end, clear of what is under it
                    z = (1 - share) * DOWN - share * up_end
                    out.append((f"cutlery_edges_{int(back * 1000)}", tip - up_end * back,
                                _frame(z, R[:, 1]), width + 0.012))
                    if item_type == "teaspoon" and back < 0.04 and share < 1:
                        # its end is deep in the basket, often against a wall: hand off centre, so
                        # the finger on that side comes down close to the spoon
                        for off in (-0.009, 0.009):
                            out.append((f"cutlery_edges_{int(back * 1000)}_off", tip - up_end * back + off * R[:, 1],
                                        _frame(z, R[:, 1]), width + 0.013))
            # Against a wall or the basket's handle there's no room for a finger on one side. Turned
            # about the shaft, both fingers find room; the piece turns to fit them as they close.
            for back in (0.018, 0.03, 0.045):
                for deg in (30, -30, 60, -60, 90):
                    a = np.radians(deg)
                    out.append((f"cutlery_turned_{int(back * 1000)}_{deg}", tip - up_end * back,
                                _frame(DOWN, np.cos(a) * R[:, 1] + np.sin(a) * np.cross(up_end, R[:, 1])), width + 0.012))
        else:  # lying flat: pinch the middle of the handle from above, across its width,
            # fingertips just clear of the surface underneath
            mid = pos - axis * (L - head_len) * 0.25
            if item_type != "chef_knife":
                out.append(("cutlery_flat", mid + [0, 0, 0.014], _frame(DOWN, R[:, 1]), 0.025))
            else:  # by its handle: the blade is thinner and slips out
                # Dishes stand close on both sides. Leaning the hand along the knife keeps the
                # fingers square to its edges and moves the wide wrist to where there's room.
                flat = axis * [1, 1, 0] / np.linalg.norm(axis[:2])
                for back in (0.055, 0.07, 0.09, 0.12):
                    for lean in (-45, -25, 0, 25, 45):
                        a = np.radians(lean)
                        up = 0.014 + 0.018 * abs(np.sin(a))  # a leaning fingertip's low corner clears the wires
                        out.append((f"cutlery_flat_{int(back * 100)}_{lean}", pos - axis * back + [0, 0, up],
                                    _frame(np.cos(a) * DOWN + np.sin(a) * flat, R[:, 1]), 0.03))
    elif spec.kind == "plate":
        # Standing on edge in the tines: pinch the top of the rim from above.
        n = R[:, 2]
        r = spec.dims[0]
        top = pos + np.array([0, 0, r])
        out.append(("plate_rim_top", top - [0, 0, finger_depth], _frame(DOWN, n), 0.02))
        # further round the rim toward the robot's side (-y), hand pointing at the plate's
        # centre: closer to where the robot can stand, for plates at the back of a rack
        front = np.cross(n, [0, 0, 1.0])
        front *= -np.sign(front[1]) or 1.0
        for deg in (30, 50):
            u = np.cos(np.radians(deg)) * -DOWN + np.sin(np.radians(deg)) * front
            out.append((f"plate_rim_{deg}", pos + u * (r - finger_depth), _frame(-u, n), 0.02))
    else:
        # Hollow items upside down on the upper rack: side grasp around the body,
        # approaching level from the robot's side (-y), fingers horizontal.
        rb, rt, h, _ = spec.dims
        c = pos + R[:, 2] * h * 0.5
        if 2 * rt + 0.01 <= max_open:
            # fits between the fingers (max_open: 120 mm stock): side grasp around the body
            # from above, around the closed end: the only way past high rack walls. Fingers
            # close across the handle's direction (local x) or diagonally to it, not on it.
            depth = 0.06 if h > 0.11 else 0.045
            for lean in (0, 25):  # hand leaning back toward the robot's side
                appr = np.array([0, np.sin(np.radians(lean)), -np.cos(np.radians(lean))])
                for ang in (90, 45, 135):
                    y = np.cos(np.radians(ang)) * R[:, 0] + np.sin(np.radians(ang)) * R[:, 1]
                    tcp = pos + R[:, 2] * depth  # body origin is at the closed end, on top
                    out.append((f"hollow_top_{ang}_{lean}", tcp, _frame(appr, y), min(max_open / 2, rt + 0.012)))
            # side grasp around the body, level, from any of 8 headings (+y first)
            for k in (2, 1, 3, 0, 4, 5, 7, 6):
                a = np.pi / 4 * k
                appr = [np.cos(a), np.sin(a), 0.0]
                for sgn in (1, -1):  # both finger orders: the wrist roll limits differ
                    out.append((f"hollow_side_{k * 45}", c, _frame(appr, [sgn * np.sin(a), -sgn * np.cos(a), 0.0]),
                                min(max_open / 2, rt + 0.015)))
        else:
            # too wide for the gripper (bowls): pinch the foot ring from above
            foot = pos + R[:, 2] * 0.004
            out.append(("hollow_foot_pinch", foot - DOWN * 0.012, _frame(DOWN, [1.0, 0, 0]), min(0.06, rb + 0.015)))
    return out


def tight_grasp_poses(item_type, pos, R):
    """More ways to hold cutlery by the end that sticks up out of a basket, for when grasp_poses() has
    none with room for the hand: every turn about the shaft, the hand leaning any way, the fingers
    less far open, off centre or nearer the very end. Firmest first."""
    L, wh, wd, _ = ITEM_TYPES[item_type].dims
    axis = np.asarray(R)[:, 0]
    up_end = axis if axis[2] > 0 else -axis
    tip = np.asarray(pos) + up_end * L / 2
    half = (wd if axis[2] > 0 else wh) / 2  # of the end being held
    side, face = np.asarray(R)[:, 1], np.cross(up_end, np.asarray(R)[:, 1])
    out = []
    for back in (0.030, 0.022, 0.016, 0.011):
        for deg in (0, 20, -20, 40, -40, 65, -65, 90):
            a = np.radians(deg)
            y = np.cos(a) * side + np.sin(a) * face
            x = np.cross(y, -up_end)
            for lean in (0, 20, -20, 40, -40, 60):  # from along the shaft, in the plane the fingers don't close in
                b = np.radians(lean)
                z = np.cos(b) * -up_end + np.sin(b) * x
                if z[2] > -0.5:  # from above
                    continue
                for more in (0.012, 0.007):
                    for off in (0.0, more - 0.004, 0.004 - more):
                        out.append((f"cutlery_tight_{round(back * 1000)}_{deg}_{lean}_{round(off * 1000)}_{round(more * 1000)}",
                                    tip - up_end * back + off * y, _frame(z, y), half + more))
    return out


def drawer_item_pose(env, zone: str, head_dir: str, slot_offset_x: float = 0.0, z_above: float = 0.012):
    """World pose (pos, R) for a piece of cutlery lying flat in an organiser slot,
    head pointing +y or -y in the drawer frame."""
    z = env.zones[zone]
    o, Rd = env.frame_pose("organiser")
    others = [n for n in env.items_in_zone(zone)]
    tops = [env.to_frame("organiser", env.data.xpos[env.model.body(n).id])[2] for n in others]
    zz = max(tops + [scene.SLOT_FLOOR]) + z_above
    cx = (z.lo[0] + z.hi[0]) / 2 + slot_offset_x
    head = Rd @ np.array([0, 1.0 if head_dir == "+y" else -1.0, 0])
    up = Rd @ np.array([0, 0, 1.0])
    Ritem = np.stack([head, np.cross(up, head), up], axis=1)
    return o + Rd @ np.array([cx, 0.0, zz]), Ritem
