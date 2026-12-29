"""Pictures of the candidate robots, drawn from the same models the simulation uses.

    pip install -r robot/cad/requirements.txt
    python -m robot.cad.render            # docs/img/robot_*.png and .gif, about a minute

No GPU or display needed: cad-render draws with numpy alone.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cad_render as cr
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "robot" / "aharobot"))
import aharobot_utils as au  # noqa: E402
import variants  # noqa: E402

from . import reach  # noqa: E402

IMG = REPO / "docs" / "img"
ISO = (-1.0, 0.75, -0.42)
LEVEL = np.array([[0, 0, 1.0], [0, -1.0, 0], [1.0, 0, 0]])  # hand level (columns: up, opening, approach)
NAMES = {"tall": "Modification 1: taller lift, wide fingers", "pitch": "Modification 2: arms that swing up and down"}
PRICE = {"tall": "about $1.1k", "pitch": "about $2.0k to $2.5k"}
COUNTER = 0.90
CONE = {"head_cam": (0.20, 0.45, 0.85), "r_wrist_cam": (0.90, 0.45, 0.10), "l_wrist_cam": (0.90, 0.45, 0.10),
        "base_cam": (0.20, 0.60, 0.30)}
WIDE = 16 / 9  # the cameras' pictures are 640 x 360

NEW = (0.95, 0.60, 0.22)  # parts that differ from the published AhaRobot
TYRE = (0.25, 0.25, 0.27)


class Posed:
    """A robot in MuJoCo, turned into meshes (mm) in any pose."""

    def __init__(self, name: str):
        self.name = name
        self.m = variants.make_spec(name).compile()
        self.d = mujoco.MjData(self.m)
        self.shapes = {}
        for g in range(self.m.ngeom):
            if self.m.geom_contype[g] and self.m.geom_group[g] == 3:
                continue  # a contact shape, not what the robot looks like
            self.shapes[g] = self._shape(g)

    def _shape(self, g):
        m = self.m
        mat = m.geom_matid[g]
        colour = tuple(float(c) for c in (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g])[:3])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]:][: m.mesh_vertnum[i]]
            f = m.mesh_face[m.mesh_faceadr[i]:][: m.mesh_facenum[i]]
            name = m.mesh(i).name
            new_fingers = variants.ROBOTS[self.name].gripper != "stock" and name[5:] in ("r7r_vis", "r7l_vis", "l7r_vis", "l7l_vis")
            if new_fingers or (name.startswith("pitch_") and mat >= 0 and m.mat(mat).name == "printed"):
                colour = NEW
            return cr.Mesh(v * 1000.0, f, colour)
        if m.geom(g).name.endswith("_riser"):
            colour = NEW
        return box_mesh(-m.geom_size[g] * 1000, m.geom_size[g] * 1000, colour)

    def pose(self, tcp=None, opening=0.03, base=(0, 0, 0)):
        """Arms in the ready pose, or with the grippers level, pointing forward, at `tcp`:
        {side: (x, y, z)} in the robot's frame, m."""
        m, d = self.m, self.d
        variants.set_home(m, d, self.name, lift=0.9)
        if tcp:
            ctrl = au.Controller(m, d)
            for side, p in tcp.items():
                q, err = ctrl.ik_pose(side, p, LEVEL)
                if err > 0.005:
                    raise ValueError(f"{self.name}: {side} hand can't reach {p} ({err * 1000:.0f} mm off)")
                d.qpos[ctrl.qadr[side]] = q
        for s in "rl":
            d.qpos[m.joint(f"joint_{s}7r").qposadr[0]] = opening
            d.qpos[m.joint(f"joint_{s}7l").qposadr[0]] = -opening
        for j, v in zip(("base_x", "base_y", "base_yaw"), base):
            d.qpos[m.joint(j).qposadr[0]] = v
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        return self

    def meshes(self):
        d = self.d
        out = []
        for g, s in self.shapes.items():
            mesh = s.moved(d.geom_xpos[g] * 1000, d.geom_xmat[g].reshape(3, 3))
            if self.m.geom_bodyid[g] == self.m.body("base_link").id:  # one mesh upstream: pick out the wheels
                tri = variants._base_points(self.m, None)[s.triangles]
                wheel = (tri[..., 2] < 0.148).all(axis=1) & (np.abs(tri[..., 1]) > 0.155).all(axis=1)
                out += [cr.Mesh(mesh.vertices, mesh.triangles[wheel], TYRE), cr.Mesh(mesh.vertices, mesh.triangles[~wheel], mesh.color)]
            else:
                out.append(mesh)
        return out

    def tcp(self, side):
        return self.d.site(f"{side}_tcp").xpos.copy()

    def camera(self, name, reach=0.30):
        """(position, corners of its view `reach` metres out), in mm."""
        i = self.m.camera(name).id
        p, R = self.d.cam_xpos[i], self.d.cam_xmat[i].reshape(3, 3)
        h = reach * np.tan(np.radians(self.m.cam_fovy[i]) / 2)
        c = [p + R @ np.array([x * h * WIDE, y * h, -reach]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return p * 1000, np.array(c) * 1000


def box_mesh(lo, hi, colour):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return cr.Mesh(v, np.array([t for a, b, c, e in quads for t in ((a, b, c), (a, c, e))]), colour)


def wire(a, b, colour, w=2.5):
    """A thin square bar from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = np.linalg.norm(b - a)
    x = (b - a) / n
    y = np.cross(x, (0, 0, 1) if abs(x[2]) < 0.9 else (1, 0, 0))
    y /= np.linalg.norm(y)
    return box_mesh((0, -w, -w), (n, w, w), colour).moved(a, np.stack([x, y, np.cross(x, y)], axis=1))


def cone(robot, name):
    p, c = robot.camera(name, 0.22 if "wrist" in name else 0.35)
    k = CONE[name]
    return [wire(p, q, k) for q in c] + [wire(c[i], c[(i + 1) % 4], k) for i in range(4)]


def footprint_of(r, height=True):
    """The base's length and width and the robot's height, as something to dimension."""
    v = variants._base_points(r.m, r.d) * 1000
    low = v[v[:, 2] < 350]  # frame, wheels and the box on the rear deck
    top = v[:, 2].max() if height else 1
    return cr.Extent((low[:, 0].min(), low[:, 1].min(), 0), (low[:, 0].max(), low[:, 1].max(), top), "xyz" if height else "xy")


# ------------------------------------------------------------------------- the pictures
HANDS = {"tall": {"r": (0.45, -0.20, 1.10), "l": (0.45, 0.20, 1.48)},
         "pitch": {"r": (0.50, -0.133, 1.00), "l": (0.62, 0.133, 1.46)}}


def whole(name):
    poses = [Posed(n).pose(HANDS[n]) for n in NAMES]
    r = poses[list(NAMES).index(name)]
    shot = cr.Shot([p.meshes() for p in poses], view_dir=ISO, size=(900, 1180), top=100, side=130, bottom=90)
    return shot.draw(r.meshes(), NAMES[name], PRICE[name] + ", not chosen yet", dimensions=footprint_of(r))


def cameras(name):
    r = Posed(name).pose(HANDS[name])
    body = r.meshes()
    cones = [w for c in variants.CAMERAS for w in cone(r, c)]
    shot = cr.Shot([body + cones], view_dir=ISO, size=(1000, 1000), top=100, side=200)
    notes = {"head_cam": "head camera\n(on AhaRobot;\n55 deg down here)", "r_wrist_cam": "right wrist\ncamera (on AhaRobot)",
             "l_wrist_cam": "left wrist\ncamera (on AhaRobot)", "base_cam": "base camera\n(assumed)"}
    marks = [(notes[c], r.camera(c)[0], tuple(int(200 * v) for v in CONE[c])) for c in variants.CAMERAS]
    return shot.draw(body + cones, "Cameras: " + NAMES[name].split(":")[0], "Outlines show what each one sees", marks)


def plan(name):
    r = Posed(name).pose()
    body = r.meshes()
    circle = 1000 * variants.footprint(r.m, r.d)["turning_circle"] / 2
    t = np.radians(np.arange(0, 361, 6))
    ring = [wire((circle * np.cos(a), circle * np.sin(a), 0), (circle * np.cos(b), circle * np.sin(b), 0), (0.35, 0.55, 0.85), 3)
            for a, b in zip(t[:-1], t[1:])]
    shot = cr.Shot([body + ring], view_dir=(0, 0, -1), up=(1, 0, 0), size=(900, 940), top=90, side=110)
    wide = np.ptp(np.vstack([m.vertices for m in body])[:, 1])
    return shot.draw(body + ring, "From above: " + NAMES[name].split(":")[0],
                     f"Ready pose, {wide:.0f} mm across the arms. Blue: turning on the spot, {2 * circle:.0f} mm across",
                     dimensions=footprint_of(r, height=False))


# Front and side: as deep as each hand gets onto the same two shelves (found by reach.py).
DEEPEST = json.loads((Path(__file__).parent / "reach.json").read_text())
SETUPS = {"tall": "Taller lift", "pitch": "New arms", "tall_onepost": "Taller lift + post",
          "pitch_onepost": "New arms + post"}
BLUE = (0.15, 0.40, 0.85)


def cupboard(view):
    """Counter and one bay of the wall cupboard."""
    levels = [DEEPEST["first"], DEEPEST["second"]]
    grey, pale = (0.80, 0.78, 0.74), (0.88, 0.86, 0.82)
    w, y0, y1, t = reach.BAY / 2 * 1000, reach.CAB_FRONT * 1000, reach.CAB_BACK * 1000, reach.BOARD * 1000
    top = 2 * levels[1] - levels[0]
    room = [box_mesh((-600, 0, COUNTER * 1000 - 40), (600, y1, COUNTER * 1000), grey)]
    room += [box_mesh((-w, y0, z * 1000 - t), (w, y1, z * 1000), pale) for z in (*levels, top)]
    if view == "side":  # its back; from the side its walls are left out, to see in
        room.append(box_mesh((-w, y1, levels[0] * 1000 - t), (w, y1 + t, top * 1000), pale))
    else:
        room += [box_mesh((x - t / 2, y0, levels[0] * 1000), (x + t / 2, y1, top * 1000), pale) for x in (-w, w)]
    return room


# Animation: raise the hand, then drive straight in to the deepest pose on the first shelf.
FRAMES = 30
AWAY = 0.75  # m, how far back the robot starts
RISE = 0.70  # m


def smooth(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def on_the_way(found, k, m, d):
    """Set the robot's joints for frame k of the animation; returns how far back it still is (m)."""
    t = k / (FRAMES - 1)
    d.qpos[:] = found["q"]
    back = AWAY * (1 - smooth((t - 0.5) / 0.5))
    yaw = d.qpos[m.joint("base_yaw").qposadr[0]]
    d.qpos[m.joint("base_x").qposadr[0]] -= back * np.cos(yaw)
    d.qpos[m.joint("base_y").qposadr[0]] -= back * np.sin(yaw)
    d.qpos[m.joint("joint_r1").qposadr[0]] -= RISE * (1 - smooth(t / 0.5))
    mujoco.mj_kinematics(m, d)
    return back


def reach_frame(name, k):
    r = Posed(name)
    on_the_way(DEEPEST["reach"][f"{name}_0"], k, r.m, r.d)
    p = r.tcp("r")
    deep = (p[1] - reach.CAB_FRONT) * 100
    ends = [box_mesh((0, -1800, 0), (1, -1799, 1), TYRE), box_mesh((0, 670, 2180), (1, 671, 2181), TYRE)]
    shot = cr.Shot([ends], view_dir=(-1, 0, 0), size=(700, 740), top=90, side=12)
    text = f"Hand at {p[2] * 100:.0f} cm" + (f", {deep:.0f} cm past the shelf's front" if deep > 0.5 else "")
    return shot.draw(r.meshes() + cupboard("side"), NAMES[name].split(":")[0], text)


def deepest(name, shelf, view):
    found = DEEPEST["reach"][f"{name}_{shelf}"]
    r = Posed(name)
    r.d.qpos[:] = found["q"]
    mujoco.mj_kinematics(r.m, r.d)
    room = cupboard(view)
    levels = [DEEPEST["first"], DEEPEST["second"]]
    z = levels[shelf] * 1000
    w, y0, t = reach.BAY / 2 * 1000, reach.CAB_FRONT * 1000, reach.BOARD * 1000
    if found["arrives"]:  # how deep, as a strip on the shelf's edge
        x = w if view == "side" else -w
        room.append(box_mesh((min(x, 0) - 3, y0, z - t - 4), (max(x, 0) + 3, y0 + found["depth"] * 1000, z + 4), BLUE))
    ends = [box_mesh((-620, -1050, 0), (-619, -1049, 1), TYRE), box_mesh((620, 670, 2180), (621, 671, 2181), TYRE)]
    shot = cr.Shot([ends], view_dir=(-1, 0, 0) if view == "side" else (0, -1, 0), size=(620, 860), top=96, side=12)
    text = (f"{found['depth'] * 100:.0f} cm past the front of the {levels[shelf]:.2f} m shelf" if found["arrives"]
            else f"Can't reach the {levels[shelf]:.2f} m shelf: hand stops at {found['depth']:.2f} m")
    return shot.draw(r.meshes() + room, f"{SETUPS[name]}, {view}", text)


def both_hands(name, view):
    """One hand on the second shelf while the other is down in the dishwasher's lower rack."""
    found = DEEPEST["low"][name]
    r = Posed(name)
    r.d.qpos[:] = found["q"]
    mujoco.mj_kinematics(r.m, r.d)
    x = found["dishwasher_x"] * 1000
    room = cupboard(view) + [box_mesh(np.multiply(a, 1000) + (x, 0, 0), np.multiply(b, 1000) + (x, 0, 0), (0.55, 0.62, 0.70))
                             for a, b in reach.dishwasher()]
    ends = [box_mesh((-650, -1050, 0), (-649, -1049, 1), TYRE), box_mesh((1150, 670, 2180), (1151, 671, 2181), TYRE)]
    shot = cr.Shot([ends], view_dir=(-1, 0, 0) if view == "side" else (0, -1, 0), size=(700, 860), top=96, side=12)
    text = f"One hand on the {DEEPEST['second']:.2f} m shelf, the other in the lower rack"
    return shot.draw(r.meshes() + room, f"{SETUPS[name]}, {view}", text)


def job(a):
    f, *args = a
    return globals()[f](*args)


def main():
    todo = [(f, n) for f in ("whole", "cameras", "plan") for n in NAMES]
    todo += [("reach_frame", n, k) for k in range(FRAMES) for n in NAMES]
    pairs = {"robot_deepest": ("tall", "pitch"), "robot_deepest_posts": ("tall_onepost", "pitch_onepost")}
    views = [("deepest", n, s, v) for p in pairs.values() for s in (1, 0) for n in p for v in ("side", "front")]
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(job, todo))
        deep = list(pool.map(job, views))
        both = list(pool.map(job, [("both_hands", n, v) for n in pairs["robot_deepest_posts"] for v in ("side", "front")]))
    cr.save(cr.contact_sheet(both, columns=4), IMG / "robot_both_hands.png")
    for i, f in enumerate(pairs):
        cr.save(cr.contact_sheet(deep[8 * i:8 * i + 8], columns=4), IMG / f"{f}.png")
    for i, f in enumerate(("candidates", "cameras", "footprint")):
        cr.save(cr.contact_sheet(out[2 * i:2 * i + 2]), IMG / f"robot_{f}.png")
    frames = [cr.contact_sheet(out[i:i + 2]) for i in range(6, len(out), 2)]
    cr.animation(frames, IMG / "robot_reach.gif", seconds=0.16, last=14)


if __name__ == "__main__":
    main()
