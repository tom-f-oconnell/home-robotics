"""What the head camera sees past the arms and the robot's own front. By rays, with the arms as round sticks.

    python -m robot.cad.mast.view
"""

from __future__ import annotations

import math

import numpy as np

from ...own import sizes as own
from . import sizes as S

FOV = (69.0, 55.0)  # OAK-D, colour
RADIUS = 42.0  # of a stick, mm: half of the arm's height in robot/own


def lens(pan, tilt):
    p, t = math.radians(pan), math.radians(tilt)
    d = S.CAMERA_BACK + S.CAMERA[0]
    f = np.array([math.cos(t) * math.cos(p), math.cos(t) * math.sin(p), math.sin(t)])
    out = S.TILT_X - S.PAN_X
    at = np.array([S.PAN_X + out * math.cos(p), out * math.sin(p), S.TILT_Z]) + d * f
    left = np.array([-math.sin(p), math.cos(p), 0])
    return at, f, left, np.cross(f, left)


def rays(pan, tilt, n=(56, 44)):
    at, f, left, up = lens(pan, tilt)
    u = np.tan(np.radians(np.linspace(-FOV[0] / 2, FOV[0] / 2, n[0])))
    v = np.tan(np.radians(np.linspace(-FOV[1] / 2, FOV[1] / 2, n[1])))
    d = f + u[:, None, None] * left + v[None, :, None] * up
    return at, (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)


def arm(s, lift, hand):
    """The arm's corners from its post to the hand at `hand` (x, y), by the shared lengths; the elbow points outwards."""
    x, y, z = own.shoulder(s, lift)
    a, b = own.arm.upper, own.arm.fore + own.hand.tcp_z
    d = np.array(hand) - (x, y)
    r = min(np.linalg.norm(d), a + b - 1)
    k = math.acos(max(-1, min(1, (a * a + r * r - b * b) / (2 * a * r))))
    t = math.atan2(d[1], d[0]) + own.side(s) * k
    e = (x + a * math.cos(t), y + a * math.sin(t))
    w = np.array(e) + (np.array(hand) - e) * own.arm.fore / b
    c = own.base.carriage_z0 + lift
    return [np.array(p, float) for p in ((x, own.arm_face(s), c), (x, y, z), (*e, z), (*w, z), (*w, z - own.arm.wrist_drop), (*hand, z - own.arm.wrist_drop))]


def blocked(at, d, a, b, r=RADIUS):
    """Which rays pass within r of the stick from a to b."""
    w = np.linspace(0, 1, 60)[:, None]
    pts = a + (b - a) * w
    rel = pts - at
    along = rel @ d.T
    off = np.linalg.norm(rel[:, None, :] - along[..., None] * d[None], axis=-1)
    return ((along > 0) & (off < r)).any(axis=0)


def hidden(pan, tilt, lifts, hands):
    """Share of the picture that the arms take up."""
    at, d = rays(pan, tilt)
    hit = np.zeros(len(d), bool)
    for s, lift, h in zip("lr", lifts, hands):
        p = arm(s, lift, h)
        for a, b in zip(p[:-2], p[1:-1]):
            hit |= blocked(at, d, a, b)
    return hit.mean()


def nearest_floor(tilt=S.TILT_RANGE[0]):
    """How far in front of the cover the floor comes into view, mm (negative: under it), past the cover's front edge."""
    at, *_ = lens(0, tilt)
    low = math.radians(tilt - FOV[1] / 2)
    x = at[0] + at[2] / math.tan(-low) if low > -math.pi / 2 else at[0]
    edge = S.OUTLINE[0][0]
    past = edge + (edge - at[0]) * S.EAVES / (at[2] - S.EAVES) if at[0] < edge else edge
    return max(x, past) - edge


def main():
    print(f"floor in view from {nearest_floor():.0f} mm in front of the cover")
    ahead = ((500.0, 130.0), (500.0, -130.0))
    for name, tilt, aim in (("a counter at 0.91 m", -50, 0.91), ("a table at 0.75 m", -55, 0.75), ("the floor", -65, 0.1), ("a shelf at 1.55 m", -18, 1.55)):
        z = aim * 1000 + 150
        lifts = [min(max(z + own.arm.wrist_drop - own.shoulder(s)[2], 0), S.TRAVEL) for s in "lr"]
        print(f"{name:20} both hands 15 cm above it, 50 cm ahead: arms hide {hidden(0, tilt, lifts, ahead):.0%} of the picture")
    worst = max((hidden(0, -45, (a, b), ahead), a, b) for a in range(0, 1491, 149) for b in range(0, 1491, 149))
    print(f"looking 45 degrees down, any two lift heights: at most {worst[0]:.0%} (left lift {worst[1]} mm, right {worst[2]} mm)")


if __name__ == "__main__":
    main()
