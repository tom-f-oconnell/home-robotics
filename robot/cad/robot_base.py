"""The whole tall_onepost robot with everything in its base: pictures.

    python -m robot.cad.robot_base        # docs/img/robot_full*.png, about a minute

The simulation's robot, with its stock casters and electronics box taken off and these put in:
the pivoting rear axle, the battery, weights and electronics of base_layout.py, and the cover,
switches and sensors of safety.py. Covers are drawn see-through.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import cad_render as cr
import numpy as np

from . import base_layout as layout
from . import render as rr
from .rear_axle import build as axle

NAME = "tall_onepost"
COLOUR = {
    "frame": (0.72, 0.74, 0.78), "beam": (0.55, 0.62, 0.72), "plate": (0.95, 0.60, 0.22), "bought": (0.35, 0.55, 0.75),
    "sleeve": (0.25, 0.25, 0.27), "caster": (0.40, 0.40, 0.43), "screw": (0.30, 0.30, 0.32), "hanger": (0.95, 0.60, 0.22),
    "wood": (0.85, 0.72, 0.52), "battery": (0.16, 0.42, 0.72), "strap": (0.15, 0.15, 0.15), "plus": (0.85, 0.15, 0.12), "minus": (0.1, 0.1, 0.1),
    "weight": (0.33, 0.33, 0.36), "computer": (0.45, 0.45, 0.52), "circuit": (0.12, 0.55, 0.32), "fuse": (0.80, 0.25, 0.20),
    "driver": (0.12, 0.55, 0.32), "converter": (0.75, 0.75, 0.80), "switch": (0.85, 0.15, 0.12),
}
MOTOR = (0.62, 0.30, 0.68)
CAMERA = (0.90, 0.10, 0.55)
CONE = {**rr.CONE, "rear_cam": (0.55, 0.25, 0.80)}


def split_base(mesh):
    """The published base without its casters and electronics box: [frame, tyres, motors]."""
    t = mesh.vertices[mesh.triangles]
    x, y, z = t[..., 0], np.abs(t[..., 1]), t[..., 2]
    inside = lambda *c: np.logical_and.reduce([v.all(axis=1) for v in c])  # noqa: E731
    caster = inside(x < -374, y > 170, z < 148)
    box = inside(x < -425, x > -590, y < 95, z > 176.5)
    wheel = inside(z < 148, y > 155, np.abs(x) < 75)
    hub = wheel & inside(np.hypot(x, z - 69.5) < 47)
    lift = inside(z < 178, z > 119, x > -113, x < -13, y > 29, y < 88)
    part = lambda k, c: cr.Mesh(mesh.vertices, mesh.triangles[k], c)  # noqa: E731
    return [part(~(caster | box | wheel | lift), mesh.color), part(wheel & ~hub, rr.TYRE), part(hub | lift, MOTOR)]


class Full(rr.Posed):
    """The robot in any pose, in mm, with everything in its base."""

    def __init__(self, name=NAME):
        os.environ["HOMEBOT_REAR_CAM"] = "1"
        super().__init__(name)
        base = self.m.body("base_link").id
        big = max((g for g in self.shapes if self.m.geom_bodyid[g] == base), key=lambda g: len(self.shapes[g].triangles))
        self.big = big
        self.inner = [cr.mesh_of(i.shape, COLOUR[i.kind], tolerance=0.3) for i in
                      layout.parts() + [i for g in axle.parts((0, 0)).values() for i in g] if i.kind != "frame"]

    def meshes(self):
        out = []
        for g, s in self.shapes.items():
            at, turn = self.d.geom_xpos[g] * 1000, self.d.geom_xmat[g].reshape(3, 3)
            if g == self.big:
                m = s.moved(at, turn)
                out += split_base(m)
            else:
                out.append(s.moved(at, turn))
        return out + self.inner


ROOM = [rr.box_mesh((-690, -300, 0), (110, 300, 420), (1, 1, 1))]  # the base, to frame its pictures by


def base_picture(view):
    """The base with the cover off: "back", "front" or "under"."""
    f = Full().pose()
    (bx, by, bz), (wx, wy, wz) = (1000 * np.array(c) for c in (layout.battery_centre(), layout.weights_centre()))
    y = axle.CASTER_Y
    look, title, text, marks = {
        "back": ((1, -0.75, -0.6), "The base without its cover, from behind", "Orange: parts to make. Purple: motors", [
            ("battery, 24 V 50 Ah", (bx - 60, by + 84, bz + 60)), ("lift motor drivers", (-464, 185, 215)), ("main switch", (-464, -192, 225)),
            ("12 V converter", (-464, -108, 225)), ("fuses", (-330, -165, 222)), ("computer", (-190, -165, 240)), ("wheel motor", (0, 262, 70)),
            ("pivot of the rear axle", (axle.PILLOWS[0], 0, 235)), ("caster", (axle.AXIS_X - 35, -y - 17, 62))]),
        "front": ((-1, 0.75, -0.42), "From the front", "The two lift motors sit at the feet of the column", [
            ("lift motors", (-90, -86, 150)), ("wheel motors", (0, -262, 70)), ("battery", (-125, by + 30, bz + 60)),
            ("weight plates, 9 kg", (wx + 30, wy - 70, wz)), ("computer", (-190, -230, 215)), ("main switch", (-464, -205, 210)),
            ("rear axle", (axle.AXIS_X, -255, 171))]),
        "under": ((0.5, -0.7, 0.5), "From below", "Four hangers of flat steel bar carry two plywood floors", [
            ("battery strap", (bx, by, 51)), ("battery floor", (bx + 60, by + 30, 53)), ("weights floor", (-280, wy, 53)),
            ("hangers", (layout.HANGERS["battery"][0], 220, 110)), ("rear axle", (axle.AXIS_X, -40, 156))]),
    }[view]
    shot = cr.Shot([ROOM], view_dir=look, size=(1100, 800), top=90, side=170)
    return shot.draw(f.meshes(), title, text, marks)


def covers():
    """[(mesh, kind)] of the cover, switches, sensors and light."""
    return []


HANDS = {"r": (0.45, -0.20, 1.00), "l": (0.45, 0.20, 1.48)}
VIEWS = {"head_cam": 900, "r_wrist_cam": 300, "l_wrist_cam": 300, "base_cam": 700, "rear_cam": 700}  # how far out to draw each, mm
CAMERA_NOTES = {"head_cam": "head camera", "r_wrist_cam": "right wrist camera", "l_wrist_cam": "left wrist camera",
                "base_cam": "front base camera", "rear_cam": "rear base camera"}


def camera_body(robot, name):
    """A small block where the camera is, its front at the lens."""
    i = robot.m.camera(name).id
    size = (28, 28, 24) if "base" in name or "rear" in name else (20, 20, 10)
    return rr.box_mesh((-size[0] / 2, -size[1] / 2, 0), (size[0] / 2, size[1] / 2, size[2]), CAMERA).moved(
        robot.d.cam_xpos[i] * 1000, robot.d.cam_xmat[i].reshape(3, 3))


def sight(robot, name):
    """What a camera sees: a tinted pyramid with its edges drawn."""
    p, c = robot.camera(name, VIEWS[name] / 1000)
    k = CONE[name]
    sides = np.array([[0, 1 + i, 1 + (i + 1) % 4] for i in range(4)] + [[0, 1 + (i + 1) % 4, 1 + i] for i in range(4)])
    pane = cr.Mesh(np.vstack([p, c]), sides, k, 0.10)
    return [rr.wire(p, q, k, 3) for q in c] + [rr.wire(c[i], c[(i + 1) % 4], k, 3) for i in range(4)] + [pane]


def full_picture(view):
    """The whole robot: "front", "back", or "cameras"."""
    f = Full().pose(HANDS)
    names = list(VIEWS)
    body = f.meshes() + [camera_body(f, n) for n in names] + [m for m, _ in covers()]
    look = (1, 0.75, -0.42) if view == "back" else rr.ISO
    if view == "cameras":
        body += [m for n in names for m in sight(f, n)]
        shot = cr.Shot([body], view_dir=look, size=(1100, 1150), top=90, side=170)
        marks = [(CAMERA_NOTES[n], f.camera(n)[0], tuple(int(200 * v) for v in CONE[n])) for n in names]
        return shot.draw(body, "What each camera sees", "The views go on further than drawn", marks)
    shot = cr.Shot([body], view_dir=look, size=(900, 1150), top=90, side=150)
    return shot.draw(body, "The whole robot", "", [])


def job(a):
    f, *args = a
    return globals()[f](*args)


def main():
    with ProcessPoolExecutor() as pool:
        ims = list(pool.map(job, [("base_picture", v) for v in ("back", "front", "under")]))
    cr.save(cr.contact_sheet(ims[:2], columns=2), rr.IMG / "robot_base.png")
    cr.save(ims[2], rr.IMG / "robot_base_under.png")


if __name__ == "__main__":
    main()
