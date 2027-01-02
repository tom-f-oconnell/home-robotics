"""What the robot weighs, part by part, and how steep a slope it stands on with its arms out. By hand formulas, nothing measured.

    python -m robot.cad.mast.tipping

Two numbers a direction, in degrees of slope: where a front wheel lifts (the body then rocks up to 4 degrees, onto the rear axle's
stop), and where it falls over. Braking counts the same: 10 degrees is 1.7 m/s2, 13 is 2.2. The casters are turned the worst way.
"""

from __future__ import annotations

import numpy as np

from ...own import sizes as own
from . import sizes as S

G = 9.81
AXLE_X, TRAIL = S.AXIS_X / 1000, 0.035
CASTER_Y, PIVOT_Z, STOP = S.CASTER_Y / 1000, S.SHAFT_Z / 1000, np.radians(4)
TRACK = S.WHEEL_Y / 1000
CARRIAGE_KG = 1.0  # plate, two rail blocks, belt block, screws; 0.6 of it the blocks
WAYS = {"forwards": 0, "left": 90, "right": -90, "backwards": 180}


def arm_parts(s, way, lift, payload):
    """[(kg, centre)] of what rides on a lift, from the sizes all our parts share (robot/own). s: "l" or "r"; way: degrees that the
    straight arm points to, or None for folded."""
    m, a = own.mass, own.arm
    face = np.array([0, own.side(s) * S.CARRIAGE_FACE, S.CARRIAGE_Z0 + lift * S.TRAVEL]) / 1000
    sh = np.array(own.shoulder(s, lift * S.TRAVEL)) / 1000
    out = [(CARRIAGE_KG, face - np.array([0, own.side(s) * 0.02, 0])), (m.sensor_mount, face + np.array([0, own.side(s) * 0.01, 0])), (m.bracket, sh - np.array([0, own.side(s) * 0.04, 0]))]
    if s == "l":
        out.append((m.post, face + np.array([0, 0.03, own.post(s) / 2000])))
    d = np.array([0.15, 0, 0]) if way is None else np.array([np.cos(np.radians(way)), np.sin(np.radians(way)), 0])
    L1, L2, L3 = a.upper / 1000, a.fore / 1000, own.hand.tcp_z / 1000
    for kg, at in ((m.upper_arm, L1 / 2), (m.forearm, L1 + L2 / 2), (m.wrist_4 + m.wrist_5, L1 + L2), (m.hand, L1 + L2 + 0.09), (payload, L1 + L2 + L3)):
        out.append((kg, sh + d * at))
    return out


def parts(plates=S.PLATES):
    """{name: (kg, (x, y, z) in m)} of everything but the arms. c: calculated from sizes, m: maker's, e: estimate."""
    z = lambda a, b: (a + b) / 2000  # noqa: E731
    mid = z(S.TUBE_Z0, S.TUBE_Z1)
    L = (S.TUBE_Z1 - S.TUBE_Z0) / 1000
    bx = (S.BATTERY_X1 - S.BATTERY[0] / 2) / 1000
    out = {
        "mast tube": (2.504 * L, (0, 0, mid)),  # c
        "two rails": (2 * S.RAIL_KG_M * (S.MRAIL_Z1 - S.MRAIL_Z0) / 1000, (0, 0, z(S.MRAIL_Z0, S.MRAIL_Z1))),  # m, 2.21 kg/m
        "belts and cables on the mast": (0.9, (0, 0, mid)),  # e
        "mast top, idlers, head, camera, light": (1.6, (0, 0, 1.85)),  # e
        "foot plates, shafts, bearings": (2.2, (0, 0, 0.15)),  # c and e
        "two lift motors": (4.1, (-0.11, 0, S.MOTOR_Z / 1000)),  # m, 1.8, and e, 2.3 with the brake
        "struts and bracket": (0.9, (-0.23, 0, 0.42)),  # c
        "frame": (0.85 * (2 * S.RAIL_L + 2 * S.CROSS_L) / 1000 + 1.49 * S.CROSS_L / 1000 + 0.9, (-0.27, 0, 0.16)),  # m, and e for the joints
        "drive wheels": (2 * S.WHEEL_KG, (0, 0, S.WHEEL_R / 1000)),  # e
        "wheel mounts": (1.0, (0, 0, 0.12)),  # c
        "rear axle": (4.0, (AXLE_X + 0.03, 0, 0.18)),  # as in rear_axle
        "casters": (2.0, (AXLE_X, 0, 0.09)),  # e
        "battery": (9.6, (bx, 0, (S.BATTERY_Z0 + S.BATTERY[2] / 2) / 1000)),  # m
        "battery's floor and hangers": (1.7, (bx, 0, 0.08)),  # c
        "computer, drivers, converter, fuses, wires": (4.0, (-0.33, 0, 0.30)),  # e
        "cover": (4.0, (-0.28, 0, 0.22)),  # e
    }
    out["steel bar at the back"] = (S.BALLAST_KG, (S.BALLAST_X / 1000, 0, (S.RAIL_Z1 - S.BALLAST[2] / 2) / 1000))  # c
    if plates:
        out[f"{plates} weight plates"] = (plates * S.PLATE_KG, (S.PLATE_X / 1000, 0, S.PLATE_Z / 1000))
    return out


def total(items):
    M = sum(k for k, _ in items)
    return M, sum(k * np.asarray(c, float) for k, c in items) / M


def robot(way=None, plates=S.PLATES, payload=1.5, lift=1.0):
    """(kg, centre of mass). way: degrees both arms point to, at the top of the lifts; None: folded and low, for driving."""
    items = list(parts(plates).values())
    for side in "lr":
        items += arm_parts(side, way, lift if way is not None else 0.15, payload if way is not None else 0.0)
    return total(items)


INSIDE = np.array([-0.25, 0, 0])


def _axis(a, b):
    u = (b - a) / np.linalg.norm(b - a)
    return u if np.array([u[1], -u[0]]) @ (a - INSIDE)[:2] > 0 else -u


def _slope(c, a, b, way):
    """Slope (rad) downhill towards `way` at which weight at c starts to tip out over the line a to b."""
    u, r = _axis(a, b), c - a
    tips = lambda s: np.cross(r, way * np.sin(s) - np.array([0, 0, np.cos(s)])) @ u > 0  # noqa: E731
    lo, hi = 0.0, np.radians(80)
    if tips(lo) or not tips(hi):
        return 0.0 if tips(lo) else np.inf
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if tips(mid) else (mid, hi)
    return lo


def _edges():
    fl, fr = np.array([0, TRACK, 0]), np.array([0, -TRACK, 0])
    return [(fl, fr), (fl, np.array([AXLE_X, CASTER_Y - TRAIL, 0])), (fr, np.array([AXLE_X, -CASTER_Y + TRAIL, 0])),
            (np.array([AXLE_X + TRAIL, 1, 0]), np.array([AXLE_X + TRAIL, -1, 0]))]


def margins(c, deg):
    """(a front wheel lifts, falls over) in degrees of slope towards `deg`."""
    way = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0])
    pivot = np.array([AXLE_X, 0, PIVOT_Z])
    lean, side = min((_slope(c, np.array([0, s * TRACK, 0]), pivot, way), s) for s in (1, -1))
    flat = [_slope(c, a, b, way) for a, b in (_edges()[0], _edges()[3])]
    if min(flat) <= lean:
        return (float(np.degrees(min(flat))),) * 2
    a = np.array([0, side * TRACK, 0])
    u, r = _axis(a, pivot), c - a
    leaned = a + r * np.cos(STOP) + np.cross(u, r) * np.sin(STOP) + u * (u @ r) * (1 - np.cos(STOP))
    return float(np.degrees(lean)), float(np.degrees(max(lean, min(_slope(leaned, a, b, way) for a, b in _edges()))))


def table(plates=S.PLATES):
    """{case: (lifts, falls)}"""
    out = {f"reaching {n}": margins(robot(d, plates)[1], d) for n, d in WAYS.items()}
    c = robot(None, plates)[1]
    out["driving, worst"] = min((margins(c, d) for d in range(0, 360, 15)), key=lambda m: m[1])
    return out


def main():
    for name, (kg, c) in parts().items():
        print(f"{name:45} {kg:5.1f} kg  x {c[0] * 1000:5.0f}  z {c[2] * 1000:5.0f} mm")
    for n in (0, 2, 4, 6):
        t = table(n)
        print(f"{n} plates: {robot(None, n)[0]:.0f} kg, falls at (front wheel lifts at): " + ", ".join(f"{k} {b:.0f} ({a:.0f})" for k, (a, b) in t.items()))
    M, c = robot()
    print(f"share of the weight on the casters while driving: {c[0] / AXLE_X:.0%}")


if __name__ == "__main__":
    main()
