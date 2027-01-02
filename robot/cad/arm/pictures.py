"""docs/img/own_arm*.png. Run through build.py --pictures, or alone: python -m robot.cad.arm.pictures"""
from __future__ import annotations

from types import SimpleNamespace as NS

import cad_render as cr
from build123d import Plane, Pos, Rot

from ..belt_hand import hand as H
from ..belt_hand.pictures import cropped, side_by_side
from . import arm as A

COLOUR = {"print": (0.95, 0.60, 0.22), "servo": (0.24, 0.26, 0.30), "horn": (0.78, 0.80, 0.83), "bearing": (0.30, 0.52, 0.82), "alu": (0.70, 0.73, 0.78), "screw": (0.30, 0.30, 0.32)}
HAND = Pos(0, 0, -H.ROLL_X) * Plane(origin=(0, 0, 0), x_dir=(0, 0, 1), z_dir=(1, 0, 0)).location       # the hand's axes in the wrist's


def hand_parts(opening=90):
    G = H.finger_parts()
    return [NS(name=p.name, kind="hand", shape=HAND * p.shape) for p in H.fixed_parts() + H.placed(G, opening) + H.placed(G, opening, True)]


def meshes(pose, links=A.LINKS, hide=(), hand=False, move=None):
    at, out = A.place(**pose), []
    for link in links:
        for p in A.LINKS[link]():
            if not any(p.name.startswith(h) for h in hide):
                d = next((v for k, v in (move or {}).items() if p.name.startswith(k)), (0, 0, 0))
                out.append(cr.mesh_of(at[link] * Pos(*d) * p.shape, COLOUR[p.kind]))
    if hand:
        out += [cr.mesh_of(at["hand"] * p.shape, (0.55, 0.68, 0.58)) for p in hand_parts()]
    return out


def point(pose, link, p):
    return tuple((A.place(**pose)[link] * Pos(*p)).position)


def main():
    pose = dict(fold=105, swing=-10, turn=-20, bend=15, roll=0)
    at = lambda link, *p: point(pose, link, p)  # noqa: E731
    m = meshes(pose, hand=True)
    shot = cr.Shot([m], view_dir=(-0.55, -0.8, -0.42), size=(1500, 1000)).draw(m, "Our own arm", "Orange: printed. Green: the hand. Dark: servos", [
        ("bracket, bolts to the lift", at("bracket", -51, 0, 80)), ("shoulder: two servos back to back", at("upper", 15, 0, 43)), ("aluminium tube, 2 x 1 in", at("upper", 150, 0, 25)),
        ("elbow: the same, in a fork", at("fore", 0, 0, 51)), ("wrist turns here", at("yoke", 0, 0, 62)), ("two servos bend it", at("yoke", -12, -55, 0)),
        ("and rolls here", at("tilt", 25, -37, 0))])
    cr.save(cropped(shot), A.IMG / "own_arm.png")

    # cut open along the arm's middle
    from cad_build.geom import box
    straight = dict(fold=180)
    place = A.place(**straight)
    half = box(-100, 800, 0, 200, -300, 300)
    cut = [cr.mesh_of(s, COLOUR[p.kind]) for link in ("bracket", "upper", "fore", "yoke", "tilt", "hand") for p in A.LINKS[link]()
           if p.kind != "screw" and (s := (place[link] * p.shape) - (half if p.kind != "bearing" else box(-100, 800, 0.1, 200, -300, 300))) is not None and s.volume > 1]
    big = cr.Shot([cut], view_dir=(0, -1, 0.0001), size=(1700, 640), top=60, side=150)
    cr.save(cropped(big.draw(cut, "", "", [])), A.IMG / "own_arm_cut.png")

    move = {"block shoulder up": (0, 0, 60), "servo up": (0, 0, 15), "servo down": (0, 0, -15), "bearing up": (0, 0, 78), "bearing down": (0, 0, -78), "block shoulder down": (0, 0, -60),
            "block elbow up": (0, 0, 60), "block elbow down": (0, 0, -60), "hub shoulder up": (0, 0, 150), "hub shoulder down": (0, 0, -150), "horn shoulder up": (0, 0, 28), "horn shoulder down": (0, 0, -28)}
    a = meshes(dict(swing=0), ("bracket", "upper"), hide=("rod", "tube bolt", "block elbow", "servo up elbow", "servo down elbow", "bearing up elbow", "bearing down elbow"), move=move)
    one = cr.Shot([a], view_dir=(-0.5, -0.85, -0.35), size=(1000, 900), side=120).draw(a, "Shoulder, taken apart", "", [])
    lift = {"yoke": (0, 0, 0), "turn hub": (0, 0, 0)}
    w = {"cap": (-45, 0, 0), "servo roll": (-25, 0, 0), "bearing roll a": (62, 0, 0), "spacer": (45, 0, 0), "bearing roll b": (30, 0, 0), "ring": (80, 0, 0), "dish": (100, 0, 0), "turn hub": (150, 0, 0), "disc": (15, 0, 0)}
    poses = A.place()
    b = [cr.mesh_of(Pos(*next((v for k, v in w.items() if p.name.startswith(k)), (0, 0, 0))) * p.shape, COLOUR[p.kind]) for link in ("tilt", "hand") for p in A.LINKS[link]()
         if not p.name.startswith("horn bend")]
    two = cr.Shot([b], view_dir=(-0.6, -0.75, -0.35), size=(1000, 900), side=120).draw(b, "Wrist's roll, taken apart", "", [])
    del lift, poses
    cr.save(cropped(side_by_side([one, two])), A.IMG / "own_arm_exploded.png")


if __name__ == "__main__":
    main()
