"""The head: a pan servo inside the top of the mast, a tilt servo in front of it, and the OAK-D between two arms.

Three printed parts: `socket` holds the pan servo in the tube, `neck` stands on its horn and holds the tilt servo, `yoke` holds the
camera by its two M4 holes. Used by build.py. Angles in degrees: pan to the left, tilt upwards.
"""

from __future__ import annotations

import math

from build123d import Pos, Rot
from cad_build.geom import box, cyl_x, cyl_y, cyl_z

from . import sizes as S

L, W, H = S.SERVO
GAP = 0.25  # round a servo
SCREWS = [(-1, 15.0), (-1, -15.0), (1, 15.0), (1, -15.0)]  # back or front, y: M4 through the top plates and the tube into the socket
SCREW_Z = 1788.0
TX, TZ = S.TILT_X, S.TILT_Z


def servo_pan():
    x1, z0 = S.PAN_X + S.SERVO_AXIS, S.PAN_Z0
    return box(x1 - L, x1, -W / 2, W / 2, z0, z0 + H) + cyl_z(S.HORN_R, z0 + H, z0 + H + S.HORN_H, S.PAN_X, 0)


def servo_tilt():
    x1 = TX + S.SERVO_AXIS
    s = box(x1 - L, x1, -H / 2, H / 2, TZ - W / 2, TZ + W / 2)
    return s + cyl_y(S.HORN_R, -H / 2 - S.HORN_H, H / 2 + S.HORN_H, TX, TZ)


def socket():
    z0, z1 = S.PAN_Z0, 1806.0
    inner = S.TUBE / 2 - S.WALL - 0.4
    s = box(-inner, 17.5, -31, 31, z0, z1) + box(17.0, inner, -18, 18, z0, z1)
    x1 = S.PAN_X + S.SERVO_AXIS
    s -= box(x1 - L - GAP, x1 + GAP, -W / 2 - GAP, W / 2 + GAP, z0 - 1, z1 + 1)
    s -= box(x1 - 14, x1 + 1, 11, 20, z0 - 1, z0 + 14)  # the servo's plugs
    for side, y in SCREWS:
        s -= cyl_x(2.8, *sorted((side * (inner + 1), side * (inner - 9))), y, SCREW_Z)  # M4 heat-set inserts
    return s


def neck():
    """Stands on the pan horn; its arm carries the tilt servo from below and behind, so that the camera can swing under it."""
    z0 = S.PAN_Z0 + H + S.HORN_H
    top = TZ - W / 2 - GAP
    s = cyl_z(17.0, z0, 1868, S.PAN_X, 0) - cyl_z(11.5, z0 + 5, 1900, S.PAN_X, 0)
    for k in range(4):  # M3 into the horn, 14 mm circle
        a = math.radians(45 + 90 * k)
        s -= cyl_z(1.7, z0 - 1, z0 + 6, S.PAN_X + 7 * math.cos(a), 7 * math.sin(a))
    back = TX + S.SERVO_AXIS - L
    wide = H / 2 + GAP + 3.5
    s += box(-15, TX - 15, -wide, wide, 1866, top)
    s += box(back - 6, TX - 17, -wide, wide, top - 1, TZ + W / 2 + 0.5)
    s -= box(back - GAP, 200, -H / 2 - GAP, H / 2 + GAP, top, TZ + 30)
    s -= cyl_z(11.5, z0 + 5, 1900, S.PAN_X, 0)
    for y in (-10, 10):
        s -= cyl_x(1.2, back - 8, back + 1, y, TZ)  # M2 into the servo's back
    return s


def yoke():
    b = TX + S.CAMERA_BACK
    a0 = H / 2 + S.HORN_H
    s = box(b - 5, b, -S.CAMERA[1] / 2 + 4, S.CAMERA[1] / 2 - 4, TZ - 16, TZ + 16)
    for k in (-1, 1):
        y0, y1 = sorted((k * (a0 + 0.1), k * (a0 + 5.1)))
        s += cyl_y(13, y0, y1, TX, TZ) + box(TX, b - 1, y0, y1, TZ - 13, TZ + 13)
        s -= cyl_y(3.2, y0 - 1, y1 + 1, TX, TZ)
        for i in (-1, 1):
            for j in (-1, 1):
                s -= cyl_y(1.7, y0 - 1, y1 + 1, TX + i * 4.95, TZ + j * 4.95)
        s -= cyl_x(2.25, b - 6, b + 1, k * S.CAMERA_HOLES / 2, TZ)
    return s


def camera():
    b = TX + S.CAMERA_BACK
    d, w, h = S.CAMERA
    c = box(b, b + d, -w / 2, w / 2, TZ - h / 2, TZ + h / 2)
    for y in (-37.5, 0, 37.5):
        c += cyl_x(6, b + d, b + d + 1.5, y, TZ)
    return c


def parts(pan=0.0, tilt=0.0):
    """[(name, shape, kind)]"""
    nod = Pos(TX, 0, TZ) * Rot(0, -tilt, 0) * Pos(-TX, 0, -TZ)
    turn = Pos(S.PAN_X, 0, 0) * Rot(0, 0, pan) * Pos(-S.PAN_X, 0, 0)
    return [("head socket", socket(), "print"), ("pan servo", servo_pan(), "bought"), ("head neck", turn * neck(), "print"), ("tilt servo", turn * servo_tilt(), "bought"),
            ("camera yoke", turn * nod * yoke(), "print"), ("camera", turn * nod * camera(), "camera")]


def lens(pan=0.0, tilt=0.0):
    """Where the colour camera's lens is and where it looks: (point, direction), mm."""
    p = Pos(S.PAN_X, 0, 0) * Rot(0, 0, pan) * Pos(TX - S.PAN_X, 0, TZ) * Rot(0, -tilt, 0)
    d = S.CAMERA_BACK + S.CAMERA[0]
    a, b = (p * Pos(d, 0, 0)).position, (p * Pos(d + 1, 0, 0)).position
    return tuple(a), tuple(b - a)
