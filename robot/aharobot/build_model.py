"""Build the simulated AhaRobot (MuJoCo MJCF + cleaned URDF) from the upstream design files.

Upstream: https://github.com/hilookas/Astra_Hardwares (astra_description/, exported from
SolidWorks). That URDF has the right kinematics and inertias but 40 MB of meshes, mesh
collisions for everything, zero effort/velocity limits, no actuators, no cameras and a
fixed base. This script:

  * decimates the visual meshes and builds simple collision geometry
    (boxes for the chassis and column, convex hulls for arm links, piecewise hulls
    along each finger so the curved fingertips still meet),
  * writes aharobot.urdf (fixed base, limits filled in) for Isaac Lab / other tools,
  * writes aharobot.xml (MJCF) with a planar mobile base, position actuators,
    a coupled parallel gripper per arm, TCP sites and the three cameras from the paper,
  * writes scene.xml, an empty floor scene for quick tests.

Run:
    git clone --depth 1 https://github.com/hilookas/Astra_Hardwares /tmp/Astra_Hardwares
    python robot/aharobot/build_model.py /tmp/Astra_Hardwares

Actuator numbers marked ESTIMATE are not from the paper; see README.md.
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------
# Hardware numbers. Sources: AhaRobot paper (arXiv 2503.10070) Table II and Sec. III.
# Feetech STS3215: 35 kg*cm stall per the paper (~3.4 N*m). Shoulder and elbow use two
# servos per joint ("dual-joint control"), so ~6.9 N*m.
# ---------------------------------------------------------------------------------------
STS3215_NM = 3.4
JOINT_SPECS = {
    # suffix: (effort, velocity, kp, damping, armature)
    "1": (150.0, 0.5, 20000.0, 400.0, 0.0),  # belt lift, stepper. ESTIMATE
    "2": (2 * STS3215_NM, 4.0, 150.0, 3.0, 0.04),  # shoulder yaw (dual servo)
    "3": (2 * STS3215_NM, 4.0, 150.0, 3.0, 0.04),  # elbow yaw (dual servo)
    "4": (STS3215_NM, 4.0, 80.0, 1.0, 0.02),  # wrist roll
    "5": (STS3215_NM, 4.0, 80.0, 1.0, 0.02),  # wrist pitch
    "6": (STS3215_NM, 4.0, 80.0, 1.0, 0.02),  # wrist yaw
    "7": (40.0, 0.1, 2000.0, 20.0, 0.0),  # gripper finger (rack and pinion). ESTIMATE
}
HEAD_SPEC = (STS3215_NM, 4.0, 20.0, 0.3, 0.02)

VISUAL_TOLERANCE = 0.0005  # m, how far simplifying may move a visual mesh's surface
FINGER_SLICES = 8
HOLLOW, ARM_PIECES = "2346", 8  # arm parts whose collision shape is made of pieces (shoulder, upper arm, forearm, gripper base), and of how many

# Collision boxes for base_link, from slicing the upstream mesh (min xyz, max xyz).
BASE_BOXES = {
    "chassis": ((-0.583, -0.276, 0.03), (0.069, 0.276, 0.20)),
    "column": ((-0.063, -0.070, 0.20), (-0.018, 0.070, 1.533)),
    "rear_deck": ((-0.583, -0.092, 0.20), (-0.30, 0.078, 0.30)),
    "head_mount": ((-0.07, -0.08, 1.45), (0.068, 0.08, 1.533)),
}

# Lens centres in the upstream meshes (link frame, just in front of the glass).
WRIST_LENS = (0.0345, 0.0, 0.1158)  # link_*6
HEAD_LENS = (0.007, 0.0, 0.013)  # link_head_tilt, camera level (x forward, y down)
# The head tilt's zero is a choice (the servo can turn all the way round). Here it is the
# camera aimed this far down, at a table or counter in front of the robot, so that every
# task sees its work without driving the head.
HEAD_PITCH = math.radians(55)

# Wheels on the real robot are two front BLDC hub motors + two rear casters (in the
# upstream base mesh). The sim base is driven kinematically, so they are visual only.


def rpy_to_quat(rpy):
    """URDF fixed-axis roll-pitch-yaw -> MuJoCo (w, x, y, z) quaternion."""
    r, p, y = rpy
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def fmt(v, nd=6):
    return " ".join(f"{float(x):.{nd}g}" for x in v)


def parse_vec(s, default="0 0 0"):
    return [float(x) for x in (s or default).split()]


# ---------------------------------------------------------------------------------------
# URDF parsing
# ---------------------------------------------------------------------------------------
def load_upstream(upstream: Path):
    urdf = upstream / "astra_description" / "urdf" / "astra_description.urdf"
    root = ET.parse(urdf).getroot()
    links = {}
    for l in root.findall("link"):
        inert = l.find("inertial")
        o = inert.find("origin")
        i = inert.find("inertia").attrib
        links[l.get("name")] = dict(
            mass=float(inert.find("mass").get("value")),
            com=parse_vec(o.get("xyz")),
            com_rpy=parse_vec(o.get("rpy")),
            inertia=[float(i[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")],
        )
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        lim = j.find("limit")
        joints.append(
            dict(
                name=j.get("name"),
                type=j.get("type"),
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                xyz=parse_vec(o.get("xyz")),
                rpy=parse_vec(o.get("rpy")),
                axis=parse_vec(j.find("axis").get("xyz"), "0 0 1"),
                lower=float(lim.get("lower")),
                upper=float(lim.get("upper")),
            )
        )
    return links, joints


def joint_spec(name):
    if name.startswith("joint_head"):
        return HEAD_SPEC
    return JOINT_SPECS[name.split("_")[1][1]]


# ---------------------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------------------
def simplify(mesh: trimesh.Trimesh, tolerance: float = VISUAL_TOLERANCE) -> trimesh.Trimesh:
    """Fewer triangles, with the surface moved by no more than about `tolerance` metres.

    Each separate solid (a wheel, a profile, a servo case) is simplified on its own, to the
    fewest triangles that keep it within the tolerance. One triangle budget for a whole link
    drops big simple parts: it had deleted all four wheels from the base.
    """
    import fast_simplification
    from scipy.spatial import cKDTree

    def points(m, n, seed):
        return np.vstack([trimesh.sample.sample_surface(m, n, seed=seed)[0], m.vertices])

    def deviation(a, b):  # mm, less the spacing of the sample points
        pa, pb = points(a, 60000, 0), points(b, 60000, 1)
        d = max(np.percentile(cKDTree(q).query(p[:4000])[0], 99.5) for p, q in ((pa, pb), (pb, pa)))
        return max(d - 1.2 * math.sqrt(a.area / 60000), np.abs(a.bounds - b.bounds).max())

    mesh = mesh.copy()
    mesh.merge_vertices()
    mesh.apply_scale(1000)
    out = []
    for part in mesh.split(only_watertight=False, repair=False):
        if part.extents.max() < 4:  # mm: specks inside the servos
            continue
        best = part
        if len(part.faces) > 200:
            for reduction in (0.97, 0.95, 0.9, 0.8, 0.65, 0.5):
                v, f = fast_simplification.simplify(part.vertices, part.faces, target_reduction=reduction, agg=4)
                if len(f) and deviation(part, small := trimesh.Trimesh(v, f, process=False)) < tolerance * 1000:
                    best = small
                    break
        out.append(best)
    result = trimesh.util.concatenate(out)
    result.apply_scale(0.001)
    return result


def finger_slices(mesh: trimesh.Trimesh, n: int):
    """Convex hulls of slices along the finger's length (link x axis).

    The finger is a curved blade whose tip bends in toward the gripper centre. One hull
    would fill the inside of the curve, so split it. Points with z < -0.001 (right) /
    z > 0.001 (left) belong to the rack that meshes with the pinion and are dropped.
    """
    pts, _ = trimesh.sample.sample_surface(mesh, 60000, seed=0)
    pts = np.vstack([pts, mesh.vertices])
    sign = 1.0 if np.median(pts[:, 2]) > 0 else -1.0
    pts = pts[sign * pts[:, 2] >= -0.001]
    edges = np.linspace(pts[:, 0].min(), pts[:, 0].max() + 1e-6, n + 1)
    hulls = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = pts[(pts[:, 0] >= a - 0.002) & (pts[:, 0] < b + 0.002)]
        if len(s) >= 8:
            hulls.append(trimesh.convex.convex_hull(s))
    return hulls


def pieces(mesh: trimesh.Trimesh, n: int = ARM_PIECES, lap: float = 0.001):
    """Convex pieces that together follow a hollow part, as a list of meshes.

    One hull round a bent or hollow part fills it in: 79 mm off the real surface at most on the shoulder part, 58 on the upper arm, 45 on the
    gripper base, so the arm "touched itself" with 2 cm to spare. Here the part's surface points are cut along x, y or z, again and again, each
    time where the hulls' total volume shrinks most. With 8 pieces, 99% of their surface is within 13 mm of the real one, and half within 2 mm.
    """
    pts = np.vstack([trimesh.sample.sample_surface(mesh, 15000, seed=0)[0], mesh.vertices])

    def volume(p):
        try:
            return ConvexHull(p).volume
        except QhullError:  # flat
            return 0.0

    def best_cut(p):
        whole, best = volume(p), (0.0, None)
        for ax in range(3):
            for c in p[:, ax].min() + np.ptp(p[:, ax]) * np.linspace(0.06, 0.94, 23):
                a, b = p[p[:, ax] < c + lap], p[p[:, ax] >= c - lap]
                if min(len(a), len(b)) >= 20 and (gain := whole - volume(a) - volume(b)) > best[0]:
                    best = (gain, (a, b))
        return best

    parts = [(pts, best_cut(pts))]
    while len(parts) < n:
        i = max(range(len(parts)), key=lambda i: parts[i][1][0])
        if parts[i][1][1] is None:
            break
        parts += [(p, best_cut(p)) for p in parts.pop(i)[1][1]]
    return [trimesh.convex.convex_hull(p) for p, _ in parts]


def pieces_only():
    """Cut the arm parts' collision shapes anew from the visual meshes, in the model files as they are: needs no upstream files."""
    names = [f"link_{s}{k}" for s in "rl" for k in HOLLOW]
    files = {}
    for name in names:
        for old in (HERE / "meshes/collision").glob(f"{name}*.stl"):
            old.unlink()
        files[name] = []
        for k, h in enumerate(pieces(trimesh.load(HERE / f"meshes/visual/{name}.stl", force="mesh"))):
            h.export(HERE / f"meshes/collision/{name}_{k}.stl")
            files[name].append(f"{name}_{k}")
    for model in (*HERE.glob("aharobot*.xml"), HERE / "aharobot.urdf"):
        text = model.read_text()
        for name in names:
            geom = re.compile(rf'^ *<geom [^>]*mesh="{name}(?:_\d+)?_col"[^>]*>\n', re.M)
            used = geom.search(text)  # the pitch arm has capsules for some parts
            for pattern, new in (
                (re.compile(rf'^ *<mesh name="{name}(?:_\d+)?_col"[^>]*>\n', re.M), lambda old, f: re.sub(rf"{name}(?:_\d+)?(?=_col|\.stl)", f, old)),
                (geom, lambda old, f: re.sub(rf'"{name}(?:_\d+)?(?="|_col)', f'"{f}', old)),
                (re.compile(rf"^    <collision>\n(?:(?!</collision>).)*collision/{name}(?:_\d+)?\.stl.*?</collision>\n", re.M | re.S), lambda old, f: re.sub(rf"{name}(?:_\d+)?(?=\.stl)", f, old)),
            ):
                found = list(pattern.finditer(text))
                if found:
                    put = "".join(new(found[0].group(0), f) for f in files[name]) if used or model.suffix == ".urdf" else ""
                    text = text[: found[0].start()] + put + text[found[-1].end():]
        model.write_text(text)
        print("wrote", model)


def build_meshes(upstream: Path, links):
    src = upstream / "astra_description" / "meshes"
    vis_dir = HERE / "meshes" / "visual"
    col_dir = HERE / "meshes" / "collision"
    for d in (vis_dir, col_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    collision = {}
    for name in links:
        mesh = trimesh.load(src / f"{name}.STL", force="mesh")
        simplify(mesh).export(vis_dir / f"{name}.stl")
        if name == "base_link":
            collision[name] = []
        elif name.endswith(("7l", "7r")):
            files = []
            for k, h in enumerate(finger_slices(mesh, FINGER_SLICES)):
                f = f"{name}_{k}.stl"
                h.export(col_dir / f)
                files.append(f)
            collision[name] = files
        elif name[-1] in HOLLOW and name[:-1] in ("link_r", "link_l"):
            collision[name] = []
            for k, h in enumerate(pieces(mesh)):
                h.export(col_dir / f"{name}_{k}.stl")
                collision[name].append(f"{name}_{k}.stl")
        else:
            f = f"{name}.stl"
            mesh.convex_hull.export(col_dir / f)
            collision[name] = [f]
    return collision


# ---------------------------------------------------------------------------------------
# URDF output (fixed base; for Isaac Lab, PyBullet, RViz ...)
# ---------------------------------------------------------------------------------------
def write_urdf(links, joints, collision, path: Path):
    robot = ET.Element("robot", name="aharobot")
    robot.append(
        ET.Comment(
            " Generated by build_model.py from hilookas/Astra_Hardwares (GPL-3.0, "
            "non-commercial). Changes: decimated meshes, simplified collisions, "
            "effort/velocity limits filled in (some estimated), gripper mimic joint. "
        )
    )
    for name, l in links.items():
        le = ET.SubElement(robot, "link", name=name)
        inert = ET.SubElement(le, "inertial")
        ET.SubElement(inert, "origin", xyz=fmt(l["com"]), rpy=fmt(l["com_rpy"]))
        ET.SubElement(inert, "mass", value=f"{l['mass']}")
        ixx, iyy, izz, ixy, ixz, iyz = l["inertia"]
        ET.SubElement(
            inert, "inertia", ixx=f"{ixx}", iyy=f"{iyy}", izz=f"{izz}", ixy=f"{ixy}", ixz=f"{ixz}", iyz=f"{iyz}"
        )
        vis = ET.SubElement(le, "visual")
        ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
        g = ET.SubElement(vis, "geometry")
        ET.SubElement(g, "mesh", filename=f"meshes/visual/{name}.stl")
        mat = ET.SubElement(vis, "material", name="aluminium" if name == "base_link" else "printed")
        ET.SubElement(mat, "color", rgba="0.7 0.72 0.75 1" if name == "base_link" else "0.92 0.92 0.9 1")
        if name == "base_link":
            for bname, (lo, hi) in BASE_BOXES.items():
                lo, hi = np.array(lo), np.array(hi)
                c = ET.SubElement(le, "collision", name=bname)
                ET.SubElement(c, "origin", xyz=fmt((lo + hi) / 2), rpy="0 0 0")
                g = ET.SubElement(c, "geometry")
                ET.SubElement(g, "box", size=fmt(hi - lo))
        else:
            for f in collision[name]:
                c = ET.SubElement(le, "collision")
                ET.SubElement(c, "origin", xyz="0 0 0", rpy="0 0 0")
                g = ET.SubElement(c, "geometry")
                ET.SubElement(g, "mesh", filename=f"meshes/collision/{f}")
    for j in joints:
        je = ET.SubElement(robot, "joint", name=j["name"], type=j["type"])
        ET.SubElement(je, "origin", xyz=fmt(j["xyz"]), rpy=fmt(j["rpy"]))
        ET.SubElement(je, "parent", link=j["parent"])
        ET.SubElement(je, "child", link=j["child"])
        ET.SubElement(je, "axis", xyz=fmt(j["axis"]))
        eff, vel, *_ = joint_spec(j["name"])
        ET.SubElement(je, "limit", lower=f"{j['lower']}", upper=f"{j['upper']}", effort=f"{eff}", velocity=f"{vel}")
        if j["name"].endswith("7l"):
            ET.SubElement(je, "mimic", joint=j["name"][:-1] + "r", multiplier="-1", offset="0")
    ET.indent(robot)
    ET.ElementTree(robot).write(path, xml_declaration=True, encoding="utf-8")


# ---------------------------------------------------------------------------------------
# MJCF output
# ---------------------------------------------------------------------------------------
def write_mjcf(links, joints, collision, path: Path):
    mj = ET.Element("mujoco", model="aharobot")
    mj.append(
        ET.Comment(
            " Simulated AhaRobot. Generated by build_model.py; edit that, not this file. "
            "Derived from hilookas/Astra_Hardwares (GPL-3.0 with a non-commercial clause). "
        )
    )
    ET.SubElement(mj, "compiler", angle="radian", meshdir="meshes", autolimits="true")
    ET.SubElement(mj, "option", integrator="implicitfast", cone="elliptic", impratio="10")

    default = ET.SubElement(mj, "default")
    top = ET.SubElement(default, "default", {"class": "aharobot"})
    ET.SubElement(top, "joint", damping="0.5", armature="0.01", frictionloss="0.02")
    d = ET.SubElement(top, "default", {"class": "visual"})
    ET.SubElement(d, "geom", type="mesh", contype="0", conaffinity="0", group="2", density="0", material="printed")
    d = ET.SubElement(top, "default", {"class": "collision"})
    ET.SubElement(d, "geom", type="mesh", group="3", density="0", rgba="0.3 0.6 0.9 0.4", friction="0.8 0.02 0.001")
    d = ET.SubElement(top, "default", {"class": "finger"})
    ET.SubElement(
        d, "geom", type="mesh", group="3", density="0", rgba="0.9 0.4 0.3 0.4",
        friction="1.5 0.02 0.001", solref="0.004 1", solimp="0.95 0.99 0.001", condim="4", priority="1",
    )

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "material", name="printed", rgba="0.92 0.92 0.9 1", specular="0.3")
    ET.SubElement(asset, "material", name="aluminium", rgba="0.7 0.72 0.75 1", specular="0.6", shininess="0.6")
    for name in links:
        ET.SubElement(asset, "mesh", name=f"{name}_vis", file=f"visual/{name}.stl")
        for f in collision[name]:
            ET.SubElement(asset, "mesh", name=Path(f).stem + "_col", file=f"collision/{f}")

    wb = ET.SubElement(mj, "worldbody")
    base = ET.SubElement(wb, "body", name="base_link", childclass="aharobot")
    # Planar base: world-frame x/y slides + yaw. Real robot is differential drive; use
    # aharobot_utils.base_velocity_ctrl() to command (forward speed, yaw rate) only.
    ET.SubElement(base, "joint", name="base_x", type="slide", axis="1 0 0", damping="0", armature="0", frictionloss="0")
    ET.SubElement(base, "joint", name="base_y", type="slide", axis="0 1 0", damping="0", armature="0", frictionloss="0")
    ET.SubElement(base, "joint", name="base_yaw", type="hinge", axis="0 0 1", damping="0", armature="0", frictionloss="0")

    def add_inertial(body_el, l):
        ixx, iyy, izz, ixy, ixz, iyz = l["inertia"]
        ET.SubElement(
            body_el, "inertial", pos=fmt(l["com"]), mass=f"{l['mass']}",
            fullinertia=fmt([ixx, iyy, izz, ixy, ixz, iyz]),
        )

    add_inertial(base, links["base_link"])
    ET.SubElement(base, "geom", {"class": "visual", "mesh": "base_link_vis", "material": "aluminium"})
    for bname, (lo, hi) in BASE_BOXES.items():
        lo, hi = np.array(lo), np.array(hi)
        ET.SubElement(
            base, "geom", {"class": "collision", "name": f"base_{bname}", "type": "box",
                           "pos": fmt((lo + hi) / 2), "size": fmt((hi - lo) / 2)},
        )
    # ASSUMED, not on the published robot: a camera on the front of the frame, for driving.
    add_camera(base, "base_cam", (0.072, 0, 0.17), (math.cos(0.17), 0, -math.sin(0.17)), (0, 0, 1), fovy=60)
    # Head camera on the pan/tilt is added below; a fixed site marks the base centre.
    ET.SubElement(base, "site", name="base_center", pos="-0.25 0 0.02", size="0.01", group="4")

    bodies = {"base_link": base}
    for j in joints:  # upstream lists parents before children
        parent = bodies[j["parent"]]
        b = ET.SubElement(parent, "body", name=j["child"], pos=fmt(j["xyz"]), quat=fmt(rpy_to_quat(j["rpy"])))
        bodies[j["child"]] = b
        add_inertial(b, links[j["child"]])
        jt = "slide" if j["type"] == "prismatic" else "hinge"
        eff, vel, kp, damp, arm = joint_spec(j["name"])
        ET.SubElement(
            b, "joint", name=j["name"], type=jt, axis=fmt(j["axis"]), range=fmt([j["lower"], j["upper"]]),
            damping=f"{damp}", armature=f"{arm}", actuatorfrcrange=fmt([-eff, eff]),
        )
        vis = ET.SubElement(b, "geom", {"class": "visual", "mesh": f"{j['child']}_vis"})
        if j["child"] == "link_head_tilt":  # joint zero = camera aimed HEAD_PITCH down
            vis.set("quat", fmt(rpy_to_quat((0, 0, HEAD_PITCH))))
        cls = "finger" if j["child"].endswith(("7l", "7r")) else "collision"
        for f in collision[j["child"]]:
            ET.SubElement(b, "geom", {"class": cls, "name": Path(f).stem, "mesh": Path(f).stem + "_col"})

    # TCP sites and wrist cameras, placed from the finger geometry.
    add_tcp_and_cameras(bodies)

    add_head_camera(bodies)

    contact = ET.SubElement(mj, "contact")
    ET.SubElement(contact, "exclude", body1="base_link", body2="link_head_tilt")
    for side in "lr":
        # Lift carriage and shoulder sit against the column.
        ET.SubElement(contact, "exclude", body1="base_link", body2=f"link_{side}2")
        ET.SubElement(contact, "exclude", body1=f"link_{side}6", body2=f"link_{side}7l")
        ET.SubElement(contact, "exclude", body1=f"link_{side}6", body2=f"link_{side}7r")
        ET.SubElement(contact, "exclude", body1=f"link_{side}5", body2=f"link_{side}7l")
        ET.SubElement(contact, "exclude", body1=f"link_{side}5", body2=f"link_{side}7r")
        ET.SubElement(contact, "exclude", body1=f"link_{side}4", body2=f"link_{side}6")
        ET.SubElement(contact, "exclude", body1=f"link_{side}3", body2=f"link_{side}5")

    eq = ET.SubElement(mj, "equality")
    for side in "lr":
        ET.SubElement(
            eq, "joint", name=f"{side}_gripper_mimic", joint1=f"joint_{side}7l", joint2=f"joint_{side}7r",
            polycoef="0 -1 0 0 0", solref="0.005 1",
        )

    act = ET.SubElement(mj, "actuator")
    ET.SubElement(act, "velocity", name="base_x", joint="base_x", kv="3000", ctrlrange="-0.6 0.6", forcerange="-2000 2000")
    ET.SubElement(act, "velocity", name="base_y", joint="base_y", kv="3000", ctrlrange="-0.6 0.6", forcerange="-2000 2000")
    ET.SubElement(act, "velocity", name="base_yaw", joint="base_yaw", kv="1000", ctrlrange="-1.5 1.5", forcerange="-1000 1000")
    for side in "rl":
        for k in "123456":
            jn = f"joint_{side}{k}"
            jd = next(j for j in joints if j["name"] == jn)
            eff, vel, kp, *_ = joint_spec(jn)
            ET.SubElement(
                act, "position", name=f"{side}{k}", joint=jn, kp=f"{kp}",
                ctrlrange=fmt([jd["lower"], jd["upper"]]), forcerange=fmt([-eff, eff]),
            )
        eff, vel, kp, *_ = joint_spec(f"joint_{side}7r")
        ET.SubElement(
            act, "position", name=f"{side}_gripper", joint=f"joint_{side}7r", kp=f"{kp}",
            ctrlrange="0 0.06", forcerange=fmt([-eff, eff]),
        )
    for jn in ("joint_head_pan", "joint_head_tilt"):
        jd = next(j for j in joints if j["name"] == jn)
        eff, vel, kp, *_ = joint_spec(jn)
        ET.SubElement(
            act, "position", name=jn.replace("joint_", ""), joint=jn, kp=f"{kp}",
            ctrlrange=fmt([jd["lower"], jd["upper"]]), forcerange=fmt([-eff, eff]),
        )

    sens = ET.SubElement(mj, "sensor")
    for side in "rl":
        ET.SubElement(sens, "framepos", name=f"{side}_tcp_pos", objtype="site", objname=f"{side}_tcp")
        ET.SubElement(sens, "framequat", name=f"{side}_tcp_quat", objtype="site", objname=f"{side}_tcp")

    ET.indent(mj)
    ET.ElementTree(mj).write(path, encoding="utf-8")


def add_tcp_and_cameras(bodies):
    """TCP site between the fingertips and a wrist camera, both on link_*6.

    Positions come from the finger geometry: in link_*7* frames the blade runs along x and
    its tip is at x ~= +0.01 (the end that curves in to z = 0). The link_*7* frames share
    the joint origin (0.078, 0, 0.195) in link_*6 with rpy (pi/2, -pi/2, 0).
    """
    from scipy.spatial.transform import Rotation as R

    origin = np.array([0.078, 0.0, 0.195])
    rot = R.from_quat(np.roll(rpy_to_quat((math.pi / 2, -math.pi / 2, 0)), -1))  # xyzw
    tip7 = np.array([-0.005, 0.006, 0.0])  # just inside the fingertips, closed
    back7 = np.array([-0.17, 0.006, 0.0])
    tip6 = origin + rot.apply(tip7)
    back6 = origin + rot.apply(back7)
    fwd = (tip6 - back6) / np.linalg.norm(tip6 - back6)
    for side in "lr":
        b = bodies[f"link_{side}6"]
        # TCP frame: z points out of the gripper (approach), y along the opening direction.
        z = fwd
        y = rot.apply([0, 0, 1.0])
        x = np.cross(y, z)
        ET.SubElement(
            b, "site", name=f"{side}_tcp", pos=fmt(tip6), size="0.008", rgba="1 0.2 0.2 1", group="4",
            xyaxes=fmt(np.concatenate([x, y])),
        )
        # Wrist camera: the lens drawn in the upstream mesh, 30 degrees off the approach axis
        # toward the fingertips. In the tcp frame +x is "up" when the gripper is level (for
        # both arms, given the home pose below).
        add_camera(b, f"{side}_wrist_cam", WRIST_LENS, (0.5, 0, 0.866), x, fovy=75)


def add_camera(body_el, name, pos, look, up, fovy):
    """MuJoCo camera looking along `look` with image-up roughly along `up` (parent frame)."""
    cz = -np.asarray(look, float)
    cz /= np.linalg.norm(cz)
    cx = np.cross(up, cz)
    cx /= np.linalg.norm(cx)
    cy = np.cross(cz, cx)
    ET.SubElement(body_el, "camera", name=name, pos=fmt(pos), xyaxes=fmt(np.concatenate([cx, cy])), fovy=f"{fovy}")


def add_head_camera(bodies):
    """Head camera, at the lens of the upstream mesh turned HEAD_PITCH down about the tilt axis (z)."""
    c, si = math.cos(HEAD_PITCH), math.sin(HEAD_PITCH)
    x, y, z = HEAD_LENS
    add_camera(bodies["link_head_tilt"], "head_cam", (c * x - si * y, si * x + c * y, z), (c, si, 0), (si, -c, 0), fovy=70)


def write_scene(path: Path):
    path.write_text(
        """<mujoco model="aharobot scene">
  <include file="aharobot.xml"/>
  <statistic center="0 0 0.8" extent="1.6"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="150" elevation="-20" offwidth="1280" offheight="960"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
  <keyframe>
    <!-- base x y yaw, then per arm: lift, shoulder, elbow, wrist roll/pitch/yaw, fingers; head -->
    <!-- Grippers level and pointing forward, 18 cm either side of centre, 40 cm ahead.
         Upstream zero has the left wrist turned 180 degrees, hence l4 = 2.041. -->
    <key name="home" qpos="0 0 0  0.5 0.236 0.863 1.099 0 0 0.03 -0.03  0.5 -0.236 -0.864 2.041 0 0 0.03 -0.03  0 0"
      ctrl="0 0 0  0.5 0.236 0.863 1.099 0 0 0.03  0.5 -0.236 -0.864 2.041 0 0 0.03  0 0"/>
  </keyframe>
</mujoco>
"""
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("upstream", type=Path, nargs="?", help="path to a clone of hilookas/Astra_Hardwares")
    ap.add_argument("--pieces-only", action="store_true", help="only cut the arm parts' collision shapes anew")
    args = ap.parse_args()
    if args.pieces_only:
        return pieces_only()
    if not args.upstream:
        ap.error("give the path of the upstream clone, or --pieces-only")
    links, joints = load_upstream(args.upstream)
    collision = build_meshes(args.upstream, links)
    write_urdf(links, joints, collision, HERE / "aharobot.urdf")
    write_mjcf(links, joints, collision, HERE / "aharobot.xml")
    write_scene(HERE / "scene.xml")
    print("wrote", HERE / "aharobot.xml", HERE / "aharobot.urdf", HERE / "scene.xml")


if __name__ == "__main__":
    main()
