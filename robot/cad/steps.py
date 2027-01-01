"""Pictures for BUYING_GUIDE.md: what there is after each step, with only the parts bought so far.

    python -m robot.cad.steps             # docs/img/guide_step*.png, 30 s (step 1's is from robot/cad/handheld)

Steps 2 and 3: the robot's arms and slides on a plywood board on the wall. That mount isn't designed, so the board,
its battens and the places of the electronics are only a suggestion. Step 4: the whole robot, without the cover and
its switches, which the guide doesn't buy.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cad_render as cr
import numpy as np

from . import base_layout as layout
from . import render as rr
from .robot_base import COLOUR, HANDS, MOTOR, Full, camera_body, trim

LOOK = (-1.0, 0.62, -0.38)
WALL_X, PLY = -116.0, 18.0  # the board's front face, behind the lift motors; the slides stand off it on battens
BOARD = ((-305, 305), (230, 1754))  # 2 x 5 ft
SUPPLY = (215, 115, 50)  # mm, 24 V bench supply (est.)


def on_board(size, y, z, colour):
    """A box on the board's front: size (across, up, out)."""
    return rr.box_mesh((WALL_X, y - size[0] / 2, z - size[1] / 2), (WALL_X + size[2], y + size[0] / 2, z + size[1] / 2), colour)


class Bench(rr.Posed):
    """One or both arms with their slides, without the robot round them."""

    def __init__(self, sides):
        super().__init__("tall_stock_gripper")
        self.sides = sides
        self.base = self.m.body("base_link").id
        self.keep = {i for i in range(self.m.nbody) if self.m.body(i).name.startswith(tuple(f"link_{s}" for s in sides))}

    def meshes(self):
        out = []
        for g, s in self.shapes.items():
            b = self.m.geom_bodyid[g]
            at = self.d.geom_xpos[g] * 1000, self.d.geom_xmat[g].reshape(3, 3)
            if b in self.keep:
                out.append(s.moved(*at))
            elif b == self.base and len(s.triangles) > 1000:
                s = s.moved(*at)
                t = s.vertices[s.triangles]
                for side in self.sides:
                    y = t[..., 1] * (1 if side == "l" else -1)
                    slide = ((t[..., 0] > -113) & (t[..., 0] < -12) & (y > 29) & (y < 88) & (t[..., 2] > 119)).all(axis=1)
                    motor = slide & (t[..., 2] < 178).all(axis=1)
                    out += [cr.Mesh(s.vertices, s.triangles[slide & ~motor], s.color), cr.Mesh(s.vertices, s.triangles[motor], MOTOR)]
        return out


def wall(sides):
    (y0, y1), (z0, z1) = BOARD
    out = [rr.box_mesh((WALL_X - PLY, y0, z0), (WALL_X, y1, z1), COLOUR["wood"])]
    out += [rr.box_mesh((WALL_X, -110, z - 35), (-67, 110, z + 35), (0.78, 0.64, 0.44)) for z in (330, 1000, 1660)]
    out += [on_board(SUPPLY, 195, 1480, (0.62, 0.62, 0.66)), on_board((105, 90, 45), 195, 1340, COLOUR["converter"]),
            on_board((85, 48, 38), 195, 1235, COLOUR["fuse"]), on_board((70, 60, 20), 195, 1135, (0.12, 0.40, 0.62))]
    out += [on_board((118, 75.5, 34), 195, 1040 - 95 * k, COLOUR["driver"]) for k in range(len(sides))]
    out.append(on_board((60, 60, 45), -235, 1100, COLOUR["switch"]))
    x = WALL_X - PLY  # wall and floor, faint
    sheets = [np.array([(x, -600, 0), (x, 450, 0), (x, 450, 1950), (x, -600, 1950)], float), np.array([(x, -600, 0), (650, -600, 0), (650, 450, 0), (x, 450, 0)], float)]
    out += [cr.Mesh(v, np.array([(0, 1, 2), (0, 2, 3)]), (0.72, 0.74, 0.78), 0.18) for v in sheets]
    return out


def bench(step):
    sides = "r" if step == 2 else "rl"
    b = Bench(sides).pose({"r": (0.45, -0.20, 0.95), "l": (0.45, 0.20, 1.10)})
    body = b.meshes() + wall(sides) + [camera_body(b, f"{s}_wrist_cam") for s in sides]
    marks = [("gripper and wrist\ncamera, from step 1", b.tcp("r") * 1000), ("belt slide, its\nmotor at the bottom", (-40, -80, 650)), ("plywood on the wall\n(not designed yet)", (WALL_X, -230, 1600)),
             ("24 V supply", (WALL_X + 50, 195, 1480)), ("12 V converter", (WALL_X + 45, 195, 1340)), ("fuses", (WALL_X + 38, 195, 1235)),
             ("ESP32", (WALL_X + 20, 195, 1135)), ("lift motor driver", (WALL_X + 34, 195, 1040)), ("emergency stop", (WALL_X + 45, -235, 1100))]
    if step == 3:
        marks = [("first arm", b.d.body("link_r3").xpos * 1000), ("second arm", b.d.body("link_l3").xpos * 1000), ("second gripper\nand wrist camera", b.tcp("l") * 1000), ("second slide", (-40, 80, 1500)),
                 ("second lift motor\ndriver", (WALL_X + 34, 195, 945))]
    title = "Step 2: one arm on a fixed rail" if step == 2 else "Step 3: the second arm and rail beside it"
    shot = cr.Shot([body], view_dir=LOOK, size=(1100, 1250), top=90, side=200)
    return shot.draw(body, title, "", marks)


def robot():
    f = Full().pose(HANDS)
    cams = ["head_cam", "r_wrist_cam", "l_wrist_cam"]
    body = f.meshes(cover=False) + [camera_body(f, n) for n in cams]
    (bx, by, _), top = 1000 * np.array(layout.battery_centre()), layout.FLOOR_Z + layout.BATTERY[2]
    shot = cr.Shot([body], view_dir=rr.ISO, size=(1000, 1250), top=90, side=190)
    marks = [("head, pan and tilt,\nwith the OAK-D", f.camera("head_cam")[0]), ("post for the\nhigh arm", (0, 130, 1250)),
             ("both arms and slides,\nfrom steps 2 and 3", f.d.body("link_r3").xpos * 1000), ("battery", (bx + 100, by + 50, top)),
             ("driven front wheels", (0, -262, 70)), ("pivoting rear axle", (-571, -255, 171)), ("weight plates", (-205, -200, 100)),
             ("computer\n(not in the list)", (-190, -230, 215))]
    return shot.draw(body, "Step 4: everything on the wheeled base", "", marks)


def job(a):
    f, *args = a
    return globals()[f](*args)


def main():
    with ProcessPoolExecutor() as pool:
        ims = list(pool.map(job, [("bench", 2), ("bench", 3), ("robot",)]))
    for n, im in zip((2, 3, 4), ims):
        cr.save(trim([im])[0], rr.IMG / f"guide_step{n}.png")


if __name__ == "__main__":
    main()
