"""A small printed arm that holds an LED where the wrist camera sees it, in the corner of its picture.

    python -m robot.cad.handheld.light_arm                     # print file
    python -m robot.cad.handheld.light_arm --hand Astra.STEP   # also the fit on the gripper, what the camera sees, and a picture

Its foot is taped to the side of the gripper's body, beside the camera. Frame and units as in build.py.
"""
import argparse

import numpy as np
from build123d import Cylinder, Plane, Pos, Rot, export_stl

from .build import OUT, box

SIDE = 18.0                                     # the body's side face
FOOT = ((SIDE, SIDE + 3), (12, 32), (48, 84))   # 20 x 36 mm of double-sided tape
LENS = np.array([0, 25.5, 87.8])                # the wrist camera, as in the robot's model
LOOK, UP = np.array([0, -.5, .866]), np.array([0, .866, .5])
TIP = np.array([21.5, 24.0, 117.8])             # front of the LED
LED = 5.2                                       # hole for a 5 mm LED
VIEW = (43.5, 33.5)                             # degrees to the picture's side and top: 100 across corners at 4:3


def aim():
    d = LENS - TIP
    return d / np.linalg.norm(d)


def arm():
    a = box(*FOOT) + box((SIDE, SIDE + 3), (16, 32), (80, 129)) + box((SIDE, SIDE + 11), (16, 32), (113, 129))
    d = aim()
    hole = Plane(origin=tuple(TIP + 20 * d), z_dir=tuple(-d)).location * Pos(0, 0, 25) * Cylinder(LED / 2, 50)
    return a - hole


def seen():
    """Degrees from the middle of the picture, sideways and up, of the LED's front."""
    v = TIP - LENS
    f, right = v @ LOOK, np.cross(LOOK, UP)
    return np.degrees(np.arctan2(abs(v @ right), f)), np.degrees(np.arctan2(v @ UP, f))


def check(path):
    from .check import load_hand, overlap
    from .pads import OFFSET, parts
    hand, a, bad = load_hand(path)[0], arm(), []
    made = parts()
    for d in (0, 10, 20, 30, 40, 45):
        for m, q in hand.items():
            if overlap(a, Pos({"7L": d, "7R": -d}.get(m[:2], 0), 0, 0) * q) > .5:
                bad.append((d, m))
        for side, sgn in (("l", 1), ("r", -1)):
            for n in (f"pad_base_{side}", f"pad_tip_near_{side}"):
                if overlap(a, Pos(sgn * d, 0, 0) * made[n]) > .5:
                    bad.append((d, n))
    print("overlaps (opening of one finger in mm, part):", bad or "none")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", help="AhaRobot's Astra.STEP (github.com/hilookas/astra_hardwares)")
    a = ap.parse_args()
    flat = Rot(0, -90, 0) * arm()
    b = flat.bounding_box()
    assert len(flat.solids()) == 1
    export_stl(Pos(-b.center().X, -b.center().Y, -b.min.Z) * flat, str(OUT / "light_arm.stl"), 0.05, 0.3)
    s = seen()
    print(f"light_arm {[round(v) for v in b.size]} mm; the LED is {s[0]:.0f} degrees to the side and {s[1]:.0f} up; the picture ends at {VIEW[0]} and {VIEW[1]}")
    if a.hand:
        check(a.hand)
        picture(a.hand)


def picture(path):
    import cad_render as cr

    from .check import IMG, load_hand
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    hand = load_hand(path)[0]
    ms = [cr.mesh_of(q, color=(.72, .74, .78)).moved((0, 0, 0), turn) for q in hand.values()]
    ms.append(cr.mesh_of(arm(), color=(.93, .55, .2)).moved((0, 0, 0), turn))
    d = aim()
    led = Plane(origin=tuple(TIP), z_dir=tuple(-d)).location * Pos(0, 0, 4) * Cylinder(2.5, 8)
    ms.append(cr.mesh_of(led, color=(.9, .1, .1)).moved((0, 0, 0), turn))
    im = cr.Shot([ms], view_dir=(-.5, .5, -.7), size=(1000, 760)).draw(ms, "Light for lining up the recordings", "Taped to the gripper's side, in the corner of the wrist camera's picture", [
        ("LED", tuple(turn @ TIP)), ("printed arm", tuple(turn @ np.array([SIDE + 3, 22, 66.0])))])
    cr.save(im, str(IMG / "light_arm.png"))


if __name__ == "__main__":
    main()
