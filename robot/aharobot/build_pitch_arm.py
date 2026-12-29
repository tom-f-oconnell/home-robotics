"""Build a HYPOTHETICAL AhaRobot variant with pitch-shoulder arms (aharobot_pitch.xml).

Not a published robot. It keeps AhaRobot's base, column, per-arm belt lifts, wrist
roll joint position on the gripper, gripper and cameras, and swaps the SCARA arm
(horizontal shoulder and elbow) for an arm that pitches in the vertical plane:

    joint_{s}1  lift (stock, 0-1.2 m; shoulder axis tops out at about 1.45 m)
    joint_{s}2  shoulder yaw     DM-J4310 (est. 3 N*m rated, 7 peak)
    joint_{s}3  shoulder pitch   DM-J4340 V4 through a 2:1 belt (24 N*m rated, 80 peak)
    joint_{s}4  elbow pitch      DM-J4340 V4 (12 N*m rated, 40 peak)
    joint_{s}5  wrist pitch      DM-J4310 (est. 3 rated, 7 peak)
    joint_{s}6  wrist roll       STS3215 (3.4 stall), about the gripper's approach axis
    gripper     stock AhaRobot parallel gripper (120 mm)

Links: 30 cm upper arm, 28 cm forearm, wrist pitch axis to TCP 21 cm. DM-J4340 numbers
are published (openelab.io product page); DM-J4310 numbers, masses, gains and
armatures are ESTIMATES. Joint and actuator names match aharobot.xml so
aharobot_utils.Controller and grasping.py work unchanged.

    python robot/aharobot/build_pitch_arm.py      # reads aharobot.xml, writes aharobot_pitch.xml
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

L_UPPER, L_FORE = 0.30, 0.28
ROLL_OFFSET = 0.02  # wrist pitch axis to roll body; roll body to TCP is the stock 0.19
SHOULDER_DZ = 0.02  # shoulder axis above the lift carriage origin

# name: (axis, range, effort (peak), kp, damping, armature)
JOINTS = {
    "2": ("0 0 1", (-2.6, 2.6), 7.0, 300.0, 2.0, 0.03),
    "3": ("0 1 0", (-1.75, 1.75), 80.0, 3000.0, 30.0, 0.20),
    "4": ("0 1 0", (-2.6, 2.6), 40.0, 1500.0, 15.0, 0.08),
    "5": ("0 1 0", (-2.1, 2.1), 7.0, 300.0, 2.0, 0.03),
    "6": ("1 0 0", (-2.75, 2.75), 3.4, 80.0, 1.0, 0.02),
}
RATED = {"2": 3.0, "3": 24.0, "4": 12.0, "5": 3.0, "6": 3.4}  # N*m, for payload checks

# Masses (kg), ESTIMATES: DM-J4340 ~0.36 (published 362 g), DM-J4310 ~0.30, STS3215 0.055,
# aluminium tube and printed brackets per link.
M_YAW_MOTOR = 0.30  # in the lift carriage
M_SHOULDER = 0.36 + 0.15  # pitch motor + belt, housing at shoulder (link 2)
M_UPPER_TUBE = 0.30
M_ELBOW = 0.36
M_FORE_TUBE = 0.25
M_WRIST = 0.30
M_ROLL = 0.08


def _quat_inv(q):
    w, x, y, z = q
    return (w, -x, -y, -z)


def _f(v):
    return " ".join(f"{x:.6g}" for x in v)


def _cyl_inertia(m, r, length, axis):
    """Diagonal inertia of a solid cylinder of mass m along `axis` (0=x, 1=y, 2=z)."""
    ia = 0.5 * m * r * r
    it = m * (3 * r * r + length * length) / 12
    d = [it, it, it]
    d[axis] = ia
    return d


def _body(parent, name, pos, quat=None):
    b = ET.SubElement(parent, "body", name=name, pos=_f(pos))
    if quat is not None:
        b.set("quat", _f(quat))
    return b


def _inertial(b, pos, mass, diag):
    ET.SubElement(b, "inertial", pos=_f(pos), mass=f"{mass:.4g}", diaginertia=_f(diag))


def _joint(b, s, k):
    axis, rng, eff, _, damp, arm = JOINTS[k]
    ET.SubElement(b, "joint", name=f"joint_{s}{k}", type="hinge", axis=axis, range=_f(rng),
                  damping=f"{damp}", armature=f"{arm}", actuatorfrcrange=_f((-eff, eff)))


def _capsule(b, name, a, c, r, rgba="0.70 0.72 0.75 1"):
    ET.SubElement(b, "geom", name=name, type="capsule", fromto=_f(list(a) + list(c)), size=f"{r}",
                  **{"class": "collision"}, rgba="0.3 0.6 0.9 0.4")
    ET.SubElement(b, "geom", type="capsule", fromto=_f(list(a) + list(c)), size=f"{r * 0.95}",
                  **{"class": "visual"}, material="aluminium")


def build(src=HERE / "aharobot.xml", out=HERE / "aharobot_pitch.xml"):
    tree = ET.parse(src)
    root = tree.getroot()
    parents = {c: p for p in root.iter() for c in p}
    bodies = {b.get("name"): b for b in root.iter("body")}

    for s in "rl":
        lift = bodies[f"link_{s}1"]
        old2 = bodies[f"link_{s}2"]
        link6 = copy.deepcopy(bodies[f"link_{s}6"])
        lift.remove(old2)
        # yaw motor mass in the carriage
        inert = lift.find("inertial")
        inert.set("mass", f"{float(inert.get('mass')) + M_YAW_MOTOR:.5g}")

        # link 2: shoulder yaw; frame world-aligned (x forward) when yaw = 0
        q_lift = [float(v) for v in lift.get("quat").split()]
        b2 = _body(lift, f"link_{s}2", (0.068, 0, SHOULDER_DZ), _quat_inv(q_lift))
        _inertial(b2, (0, 0, 0), M_SHOULDER, _cyl_inertia(M_SHOULDER, 0.05, 0.08, 1))
        _joint(b2, s, "2")
        ET.SubElement(b2, "geom", name=f"link_{s}2_motor", type="cylinder", size="0.05 0.04",
                      quat="0.707107 0.707107 0 0", **{"class": "collision"}, rgba="0.3 0.6 0.9 0.4")
        ET.SubElement(b2, "geom", type="cylinder", size="0.048 0.038", quat="0.707107 0.707107 0 0",
                      **{"class": "visual"}, material="aluminium")

        # link 3: shoulder pitch, upper arm along +x (positive pitch = arm down)
        b3 = _body(b2, f"link_{s}3", (0, 0, 0))
        _inertial(b3, (L_UPPER / 2, 0, 0), M_UPPER_TUBE, _cyl_inertia(M_UPPER_TUBE, 0.03, L_UPPER, 0))
        _joint(b3, s, "3")
        _capsule(b3, f"link_{s}3", (0.06, 0, 0), (L_UPPER - 0.04, 0, 0), 0.032)

        # link 4: elbow pitch, motor at the elbow, forearm along +x
        b4 = _body(b3, f"link_{s}4", (L_UPPER, 0, 0))
        m4 = M_ELBOW + M_FORE_TUBE
        com4 = (M_FORE_TUBE * L_FORE / 2) / m4
        _inertial(b4, (com4, 0, 0), m4, _cyl_inertia(m4, 0.035, L_FORE, 0))
        _joint(b4, s, "4")
        ET.SubElement(b4, "geom", name=f"link_{s}4_motor", type="cylinder", size="0.045 0.035",
                      quat="0.707107 0.707107 0 0", **{"class": "collision"}, rgba="0.3 0.6 0.9 0.4")
        ET.SubElement(b4, "geom", type="cylinder", size="0.043 0.033", quat="0.707107 0.707107 0 0",
                      **{"class": "visual"}, material="aluminium")
        _capsule(b4, f"link_{s}4", (0.05, 0, 0), (L_FORE - 0.04, 0, 0), 0.028)

        # link 5: wrist pitch
        b5 = _body(b4, f"link_{s}5", (L_FORE, 0, 0))
        _inertial(b5, (0, 0, 0), M_WRIST, _cyl_inertia(M_WRIST, 0.04, 0.05, 1))
        _joint(b5, s, "5")
        ET.SubElement(b5, "geom", name=f"link_{s}5_motor", type="cylinder", size="0.04 0.03",
                      quat="0.707107 0.707107 0 0", **{"class": "collision"}, rgba="0.3 0.6 0.9 0.4")
        ET.SubElement(b5, "geom", type="cylinder", size="0.038 0.028", quat="0.707107 0.707107 0 0",
                      **{"class": "visual"}, material="aluminium")

        # roll body: wrist roll about the approach axis (+x); the stock gripper body hangs
        # off it, turned so its approach axis (z) points along +x and the TCP is on the axis.
        b5r = _body(b5, f"link_{s}5r", (ROLL_OFFSET, 0, 0))
        _inertial(b5r, (0, 0, 0), M_ROLL, (2e-5, 2e-5, 2e-5))
        _joint(b5r, s, "6")
        old_j6 = link6.find("joint")
        link6.remove(old_j6)
        link6.set("pos", _f((0, 0, 0.072)))
        link6.set("quat", _f((0.7071068, 0, 0.7071068, 0)))
        b5r.append(link6)

    # contacts: drop excludes that name removed bodies, add the new near neighbours
    contact = root.find("contact")
    for ex in list(contact):
        if any(ex.get(k) in {f"link_{s}{n}" for s in "rl" for n in "2345"} for k in ("body1", "body2")):
            contact.remove(ex)
    for s in "rl":
        for b1, b2 in (("base_link", f"link_{s}2"), ("base_link", f"link_{s}3"), (f"link_{s}1", f"link_{s}3"),
                       (f"link_{s}5", f"link_{s}6"), (f"link_{s}5", f"link_{s}7r"), (f"link_{s}5", f"link_{s}7l"),
                       # the wrist is a clevis on the real arm; the simple capsules would touch
                       (f"link_{s}4", f"link_{s}6"), (f"link_{s}4", f"link_{s}5r"),
                       (f"link_{s}5r", f"link_{s}7r"), (f"link_{s}5r", f"link_{s}7l")):
            ET.SubElement(contact, "exclude", body1=b1, body2=b2)

    # actuators with the same names
    act = root.find("actuator")
    for a in list(act):
        for s in "rl":
            for k in JOINTS:
                if a.get("name") == f"{s}{k}":
                    axis, rng, eff, kp, *_ = JOINTS[k]
                    a.set("kp", f"{kp}")
                    a.set("ctrlrange", _f(rng))
                    a.set("forcerange", _f((-eff, eff)))
    root.insert(1, ET.Comment(
        " HYPOTHETICAL AhaRobot variant with pitch-shoulder arms. Generated by build_pitch_arm.py "
        "from aharobot.xml; edit the script, not this file. "))
    root.set("model", "aharobot_pitch")
    ET.indent(tree, "  ")
    tree.write(out)
    return out


def build_no_yaw(out=HERE / "aharobot_pitch_noyaw.xml"):
    """The same arm with the shoulder yaw joint locked at zero (no yaw motor): the
    question is whether the base's own turning can stand in for it."""
    src = build()
    tree = ET.parse(src)
    for j in tree.getroot().iter("joint"):
        if j.get("name") in ("joint_r2", "joint_l2"):
            j.set("range", "-0.001 0.001")
    tree.getroot().set("model", "aharobot_pitch_noyaw")
    tree.write(out)
    return out


if __name__ == "__main__":
    print("wrote", build())
    print("wrote", build_no_yaw())
