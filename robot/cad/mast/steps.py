"""Pictures for BUYING_GUIDE.md: what there is after steps 2, 3 and 4, with only the parts bought so far.

    python -m robot.cad.mast.steps             # docs/img/guide_step2.png to 4, 30 s (step 1's is from robot/cad/handheld)

Steps 2 and 3: the real frame and mast on a stand, before the wheels exist. The stand (four pieces of 2x6 on a sheet of
plywood, and a tie from the mast's top to the wall) is only a suggestion. Arms are sticks: they are still being drawn.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import cad_render as cr

from . import build as b
from . import pictures as P
from . import sizes as S

BLOCK = (38.0, 139.7)  # a 2x6 on edge: with the plywood the frame stands 13 mm higher than on its wheels
SHEET = (-800.0, 400.0, -400.0, 400.0, 18.0)  # plywood, mm: about 4 ft by 32 in
WALL_X = -830.0
WOOD, SUPPLY, TIE = P.COLOUR["wood"], (.55, .57, .60), P.COLOUR["steel"]
LATER = ("wheel plate", "axle clamp", "wheel spacer")


def stand():
    """Everything of steps 2 and 3 that doesn't move onto the robot."""
    top = S.RAIL_Z0
    x0, x1, y0, y1, t = SHEET
    low = top - BLOCK[1]
    out = [cr.mesh_of(b.box(x0, x1, y0, y1, low - t, low), WOOD)]
    for s in (-1, 1):
        for x in (S.RAIL_X0 + 60, S.RAIL_X1 - 110):
            y = s * S.RAIL_Y
            out.append(cr.mesh_of(b.box(x - 70, x + 70, y - BLOCK[0] / 2, y + BLOCK[0] / 2, low, top), WOOD))
    z = S.TUBE_Z1 - 130
    for s in (-1, 1):  # two battens from the mast to a board on the studs, far enough apart to hold it sideways too
        out.append(cr.mesh_of(b.rod((-S.TUBE / 2 - 8, s * 20.0, z), (WALL_X, s * 300.0, z), 8), TIE))
    out.append(cr.mesh_of(b.box(WALL_X - 18, WALL_X, -400, 400, z - 70, z + 70), WOOD))
    out.append(cr.mesh_of(b.box(-760, -600, -345, -230, low, low + 50), SUPPLY))
    return out


def bench(sides):
    """Frame, mast and the lifts of these sides."""
    lifts = (760.0, 420.0)
    hands = ((430, 230), (430, -230))
    gone = [n for n in ("left", "right") if n[0] not in sides]
    keep = []
    for p in b.parts(lifts):
        mine = p.group in ("frame", "mast", "carriage") and not p.name.startswith(LATER)
        lone = any(p.name.endswith(g) for g in gone) and p.name.startswith(("motor", "coupling", "shaft", "pulley", "belt", "carriage plate", "rail block", "home switch", "idler"))
        if mine and not lone:
            keep.append(cr.mesh_of(p.shape, P.tint(p)))
    k = ["l", "r"]
    sticks = P.arms(lifts, hands) if len(sides) == 2 else []
    if len(sides) == 1:
        i = k.index(sides)
        pts = P.view.arm(sides, lifts[i], hands[i])
        sticks = [cr.mesh_of(b.rod(tuple(p), tuple(q), 22), P.ARM) for p, q in zip(pts[:-1], pts[1:]) if abs(q - p).sum() > 1]
    return keep + sticks + stand()


def draw(body, name, title, sub, marks, size=(1300, 1700)):
    shot = cr.Shot([body], view_dir=P.ISO, size=size, top=90, side=210, bottom=20)
    cr.save(P.trim(shot.draw(body, title, sub, marks)), b.IMG / name)


NOTE = "Arms only as sticks. Nothing is built, and the stand is a suggestion"


def step2():
    draw(bench("r"), "guide_step2.png", "After step 2: one arm on the mast, on a stand", NOTE, [
        ("tie to the wall:\ndon't leave it out", (-400, 160, S.TUBE_Z1 - 130)), ("mast, with both rails", (38, 0, 1400)), ("right arm's lift", (20, -75, S.CARRIAGE_Z0 + 420)),
        ("struts", (-250, 110, 430)), ("2x6 blocks\ninstead of wheels", (S.RAIL_X1 - 110, 215, 70)), ("24 V bench supply", (-680, -290, 55))])


def step3():
    draw(bench("lr"), "guide_step3.png", "After step 3: both arms", NOTE, [
        ("tie to the wall", (-400, 160, S.TUBE_Z1 - 130)), ("left arm's lift", (20, 75, S.CARRIAGE_Z0 + 760)), ("right arm's lift", (20, -75, S.CARRIAGE_Z0 + 420)),
        ("the robot's own\nframe and mast", (S.RAIL_X1, 195, 160)), ("2x6 blocks", (S.RAIL_X1 - 110, 215, 60))])


def step4():
    lifts = (900.0, 350.0)
    body = [cr.mesh_of(p.shape, P.tint(p)) for p in b.parts(lifts) if p.group != "safety"] + P.base_axle() + P.arms(lifts, ((430, 230), (420, -260)))
    draw(body, "guide_step4.png", "After step 4: the whole robot, without its cover", "Arms only as sticks. Nothing is built", [
        ("camera on two servos", (S.TILT_X + 20, 0, S.TILT_Z)), ("battery", (-300, 130, 200)), ("drive wheels\nwith motors inside", (30, 262, 90)), ("pivoting rear axle", (S.AXIS_X, -200, 186))], size=(1300, 1900))


def job(name):
    globals()[name]()


if __name__ == "__main__":
    with ProcessPoolExecutor(3, multiprocessing.get_context("spawn")) as pool:
        list(pool.map(job, ("step2", "step3", "step4")))
