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
import mujoco
import numpy as np
from PIL import Image

from . import base_layout as layout
from . import render as rr
from . import safety
from .rear_axle import old_frame as axle

NAME = "tall_onepost"
COLOUR = {
    "frame": (0.72, 0.74, 0.78), "beam": (0.55, 0.62, 0.72), "plate": (0.95, 0.60, 0.22), "bought": (0.35, 0.55, 0.75),
    "sleeve": (0.25, 0.25, 0.27), "caster": (0.40, 0.40, 0.43), "screw": (0.30, 0.30, 0.32), "hanger": (0.95, 0.60, 0.22),
    "wood": (0.85, 0.72, 0.52), "battery": (0.16, 0.42, 0.72), "strap": (0.15, 0.15, 0.15), "plus": (0.85, 0.15, 0.12), "minus": (0.1, 0.1, 0.1),
    "weight": (0.33, 0.33, 0.36), "computer": (0.45, 0.45, 0.52), "circuit": (0.12, 0.55, 0.32), "fuse": (0.80, 0.25, 0.20),
    "panel": (0.35, 0.62, 0.85), "flap": (0.20, 0.20, 0.22), "trip": (0.98, 0.80, 0.10), "strip": (0.98, 0.80, 0.10), "box": (0.20, 0.62, 0.62),
    "stop": (0.85, 0.10, 0.10), "driver": (0.12, 0.55, 0.32), "converter": (0.75, 0.75, 0.80), "switch": (0.85, 0.15, 0.12),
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
        self.safety = self._safety()
        self.inner = [cr.mesh_of(i.shape, COLOUR[i.kind], tolerance=0.3) for i in
                      layout.parts() + [i for g in axle.parts((0, 0)).values() for i in g] if i.kind != "frame"]

    def _safety(self):
        """[(mesh in the frame of its body, body)] of safety.py's parts but the cameras. Those on the arms are given
        for the ready pose with the lifts down."""
        m = self.m
        d = mujoco.MjData(m)
        rr.variants.set_home(m, d, self.name, lift=0.0)
        out = []
        for p in safety.parts():
            if p.kind == "camera":
                continue
            kind = {"switch": "trip", "light": "stop"}.get(p.kind, p.kind)
            if p.name == "stop button":
                kind = "stop"
            if p.corners:
                n = len(p.corners)
                fan = [(0, i, i + 1) for i in range(1, n - 1)]
                both = np.array(fan + [(a, c, b) for a, b, c in fan])  # a sheet, seen from both sides
                mesh = cr.Mesh(np.array(p.corners) * 1000, both, COLOUR[kind])
            elif p.kind == "light":
                out += [(b, m.body("base_link").id) for b in light(p)]
                continue
            else:
                mesh = rr.box_mesh(np.array(p.lo) * 1000, np.array(p.hi) * 1000, COLOUR[kind])
            if p.kind in ("panel", "flap"):
                mesh.alpha = 0.16 if p.kind == "panel" else 0.35
            i = m.body(p.on).id
            R = d.xmat[i].reshape(3, 3)
            out.append((mesh.moved(-R.T @ d.xpos[i] * 1000, R.T), i))
        return out

    def camera(self, name, reach=0.30):
        """The two cameras on the base look out through the cover."""
        p, c = super().camera(name, reach)
        part = {"base_cam": "front camera", "rear_cam": "rear camera"}.get(name)
        if part:
            q = next(s for s in safety.parts() if s.name == part)
            front = q.hi[0] if name == "base_cam" else q.lo[0]
            lens = np.array([front, (q.lo[1] + q.hi[1]) / 2, (q.lo[2] + q.hi[2]) / 2])
            i = self.m.body("base_link").id
            lens = (self.d.xpos[i] + self.d.xmat[i].reshape(3, 3) @ lens) * 1000
            p, c = lens, c + lens - p
        return p, c

    def strip(self, name):
        """Middle of a touch strip, mm."""
        k = [p.name for p in safety.parts() if p.kind != "camera"].index(name)
        mesh, b = self.safety[k]
        return self.d.xpos[b] * 1000 + self.d.xmat[b].reshape(3, 3) @ mesh.vertices.mean(axis=0)

    def meshes(self, cover=True):
        out = []
        for g, s in self.shapes.items():
            at, turn = self.d.geom_xpos[g] * 1000, self.d.geom_xmat[g].reshape(3, 3)
            if g == self.big:
                m = s.moved(at, turn)
                out += split_base(m)
            else:
                out.append(s.moved(at, turn))
        at = lambda b: (self.d.xpos[b] * 1000, self.d.xmat[b].reshape(3, 3))  # noqa: E731
        return out + self.inner + [s.moved(*at(b)) for s, b in self.safety if cover]


def light(p):
    """The light as three lamps on a dark foot."""
    lo, hi = np.array(p.lo) * 1000, np.array(p.hi) * 1000
    z = np.linspace(lo[2], hi[2], 5)
    return [rr.box_mesh((*lo[:2], a), (*hi[:2], b), c) for a, b, c in zip(z[:-1], z[1:], ((0.2, 0.2, 0.2), (0.15, 0.70, 0.30), (0.98, 0.68, 0.10), (0.85, 0.12, 0.10)))]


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
    return shot.draw(f.meshes(cover=False), title, text, marks)


HANDS = {"r": (0.45, -0.20, 1.00), "l": (0.45, 0.20, 1.48)}
VIEWS = {"head_cam": 900, "r_wrist_cam": 300, "l_wrist_cam": 300, "base_cam": 700, "rear_cam": 700}  # how far out to draw each, mm
CAMERA_NOTES = {"head_cam": "head camera", "r_wrist_cam": "right wrist camera", "l_wrist_cam": "left wrist camera",
                "base_cam": "front base camera", "rear_cam": "rear base camera"}


def camera_body(robot, name):
    """A small block where the camera is, its front at the lens."""
    i = robot.m.camera(name).id
    size = (28, 28, 24) if "base" in name or "rear" in name else (20, 20, 10)
    return rr.box_mesh((-size[0] / 2, -size[1] / 2, 0), (size[0] / 2, size[1] / 2, size[2]), CAMERA).moved(
        robot.camera(name)[0], robot.d.cam_xmat[i].reshape(3, 3))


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
    body = f.meshes() + [camera_body(f, n) for n in names]
    look = (1, 0.75, -0.42) if view == "back" else rr.ISO
    if view == "cameras":
        body += [m for n in names for m in sight(f, n)]
        shot = cr.Shot([body], view_dir=look, size=(1500, 1150), top=90, side=190)
        marks = [(CAMERA_NOTES[n], f.camera(n)[0], tuple(int(200 * v) for v in CONE[n])) for n in names]
        return shot.draw(body, "What each camera sees", "Each view goes on further than drawn", marks)
    shot = cr.Shot([body], view_dir=look, size=(900, 1250), top=90, side=170, bottom=20)
    hand = f.tcp("r") * 1000
    marks = [("status light\nand buzzer", (-75, 0, 1780)), ("stop button", (-85, 0, 1050)), ("battery", (-345, 125, 272)), ("roof", (-400, -60, 440)), ("skirt", (-690, -60, 120)),
             ("rear camera", f.camera("rear_cam")[0])] if view == "back" else [
        ("head camera", f.camera("head_cam")[0]), ("post for the\nhigh arm", (0, 130, 1250)), ("wrist cameras", f.camera("r_wrist_cam")[0]),
        ("touch strips\nunder the arms", f.strip("strip r forearm")), ("gripper", hand), ("front camera", f.camera("base_cam")[0]),
        ("skirt on switches", (91, -200, 90)), ("rubber edge", (91, 0, 15))]
    title = "From behind" if view == "back" else "The whole robot, with its cover drawn see-through"
    return shot.draw(body, title, "", marks)


def covered_base(view):
    """Close up, with the cover on: "back" or "front"."""
    f = Full().pose()
    bx, by, bz = 1000 * np.array(layout.battery_centre())
    top = layout.FLOOR_Z + layout.BATTERY[2]
    where = {p.name: tuple(500 * (a + b) for a, b in zip(p.lo, p.hi)) for p in safety.parts()}
    marks = {
        "back": [("battery", (bx - 90, by, top)), ("lift relays", where["lift relays, resistors"]), ("current sensor", where["current sensor and shunt"]),
                 ("switch controller", where["switch controller (ESP32)"]), ("rear camera", where["rear camera"]), ("rear axle", (axle.AXIS_X, -200, 186)),
                 ("skirt switches", where["switch back 1"]), ("computer", (-190, -165, 240)), ("caster", (axle.AXIS_X - 35, -axle.CASTER_Y - 17, 62))],
        "front": [("battery", (-125, by + 30, bz + 60)), ("front camera", where["front camera"]), ("lift motors", (-90, -86, 150)), ("wheel motor", (0, -262, 70)),
                  ("weight plates", (-205, -200, 100)), ("computer", (-125, -165, 215)), ("main switch", (-464, -205, 210)), ("skirt switches", where["switch right 1"]),
                  ("lids over the\nfront wheels", (0, 200, 183))]}[view]
    room = [rr.box_mesh((-700, -335, 0), (95, 335, 535), (1, 1, 1))]
    body = f.meshes() + [camera_body(f, n) for n in ("base_cam", "rear_cam")]
    shot = cr.Shot([room], view_dir=(1, -0.75, -0.6) if view == "back" else rr.ISO, size=(1100, 900), top=90, side=170)
    return shot.draw(body, "The base with its cover, from " + ("behind" if view == "back" else "the front"), "Yellow: touch switches. Purple: motors. Pink: cameras", marks)


def check_cover():
    """The cover and what belongs to it touch nothing else in the base, also when a skirt is pushed in."""
    from build123d import Face, Pos, Vector, Wire, extrude
    from cad_build import checks
    from cad_build.geom import box
    mine, axles = layout.parts(2), [axle.tilted(axle.parts((w, w))["axle"], t) for w in range(0, 360, 45) for t in (-axle.SWING, 0, axle.SWING)]
    solids = []
    for p in safety.parts():
        if p.on != "base_link":
            continue
        if p.corners:
            sheet = extrude(Face(Wire.make_polygon([Vector(*(1000 * c for c in q)) for q in p.corners], close=True)), 2, both=True)
            mid = np.mean(p.corners, axis=0)
            pushed = [(0, 0)]
            if p.name.startswith("skirt"):  # straight in, by as much as it gives
                a, b = np.array(p.corners[0]), np.array(p.corners[1])
                n = np.array([b[1] - a[1], a[0] - b[0]]) / np.hypot(*(b - a)[:2])
                n *= -np.sign(n @ (mid[:2] - [-0.3, 0]))
                pushed.append(tuple(1000 * safety.GIVE * n))
            solids += [layout.NS(name=p.name, shape=Pos(x, y, 0) * sheet, kind=p.kind) for x, y in pushed]
        else:
            solids.append(layout.NS(name=p.name, kind=p.kind, shape=box(*(1000 * v for a in zip(p.lo, p.hi) for v in a))))
    hits = []
    for other in (mine, layout.frame_parts(), *axles):
        hits += checks.cross_interferences(solids, other, tolerance=5)
    return [h for h in hits if "column brace" not in h[1]]  # the gable is cut out round the brace


def trim(ims, head=95, pad=25):
    """Cut the empty rows under the titles and at the bottom, the same for all."""
    ink = [np.nonzero((np.asarray(i.convert("L"))[head:] < 250).any(axis=1))[0] for i in ims]
    a, b = head + min(k[0] for k in ink) - pad, head + max(k[-1] for k in ink) + pad
    out = []
    for i in ims:
        top, rest = i.crop((0, 0, i.width, head)), i.crop((0, max(a, head), i.width, min(b, i.height)))
        new = Image.new("RGB", (i.width, head + rest.height), "white")
        new.paste(top, (0, 0))
        new.paste(rest, (0, head))
        out.append(new)
    return out


def job(a):
    f, *args = a
    return globals()[f](*args)


def main():
    with ProcessPoolExecutor() as pool:
        todo = [("base_picture", v) for v in ("back", "front", "under")] + [("full_picture", v) for v in ("front", "back", "cameras")]
        ims = list(pool.map(job, todo + [("covered_base", v) for v in ("front", "back")]))
    cr.save(cr.contact_sheet(ims[:2], columns=2), rr.IMG / "robot_base.png")
    cr.save(ims[2], rr.IMG / "robot_base_under.png")
    cr.save(cr.contact_sheet(trim(ims[3:5]), columns=2), rr.IMG / "robot_full.png")
    cr.save(trim([ims[5]])[0], rr.IMG / "robot_full_cameras.png")
    cr.save(cr.contact_sheet(ims[6:8], columns=2), rr.IMG / "robot_base_covered.png")


if __name__ == "__main__":
    main()
