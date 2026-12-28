"""Which unloading spots can AhaRobot reach, and from where?

For each spot (dishwasher racks, cupboard shelves, organiser slots, knife block) it
searches base positions in front of the counter and both arms, solves IK for the
TCP with robot/aharobot/aharobot_utils.Controller.ik, and checks that nothing on the
robot overlaps a fixture. Kinematics only: no dynamics, no grasping.

    MUJOCO_GL=egl python scripts/aharobot_reach.py
"""

from __future__ import annotations

import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dish_unloading import scene  # noqa: E402
from dish_unloading.robot import aharobot_controller, scene_with_aharobot  # noqa: E402

TOL = 0.02  # m, IK position error counted as reached


def targets(drawer_open=True):
    t = {}
    # dishwasher racks pulled out (rack frame origin + a point 5 cm above mid-depth)
    for rack, z in (("lower", scene.LOWER_RACK_Z), ("upper", scene.UPPER_RACK_Z)):
        o = scene.rack_world_origin(rack, scene.RACK_OUT_Q)
        for name, dx, dy, h in (("back", 0, 0.2, 0.12), ("middle", 0, 0, 0.12), ("front", 0, -0.2, 0.12)):
            t[f"{rack}_rack_{name}"] = o + [dx, dy, h]
    zones = scene.make_zones()
    for zn, z in zones.items():
        if z.group == "shelf":
            c = (z.lo + z.hi) / 2
            t[f"{zn}_front"] = np.array([c[0], z.lo[1] + 0.08, z.lo[2] + 0.06])
            t[f"{zn}_back"] = np.array([c[0], z.hi[1] - 0.08, z.lo[2] + 0.06])
        elif z.group == "organiser" and zn in ("slot_0", "slot_4"):
            c = (z.lo + z.hi) / 2
            t[zn] = scene.drawer_world_pose() + [c[0], 0, 0.05]
        elif zn == "block_1":
            t["knife_block"] = (z.lo + z.hi) / 2 + [0, 0, 0.15]
    return t


def main():
    lay = scene.sample_layout(0)
    xml = scene.build_mjcf(lay)
    m = scene_with_aharobot(xml)
    d = mujoco.MjData(m)
    au = aharobot_controller()
    robot_bodies = set()
    root = m.body("base_link").id
    for b in range(m.nbody):
        p = b
        while p != 0 and p != root:
            p = m.body_parentid[p]
        if p == root:
            robot_bodies.add(b)
    item_bodies = {m.body(i.name).id for i in lay.items}
    key = np.array([0.5, 0.236, 0.863, 1.099, 0, 0, 0.03, -0.03, 0.5, -0.236, -0.864, 2.041, 0, 0, 0.03, -0.03])

    def set_q(bx, by):
        d.qpos[:] = m.qpos0
        d.qpos[m.joint("lower_rack_slide").qposadr[0]] = scene.RACK_OUT_Q
        d.qpos[m.joint("drawer_slide").qposadr[0]] = scene.DRAWER_OPEN_Q
        for j, v in (("base_x", bx), ("base_y", by), ("base_yaw", np.pi / 2)):
            d.qpos[m.joint(j).qposadr[0]] = v
        d.qpos[m.joint("joint_r1").qposadr[0]: m.joint("joint_r1").qposadr[0] + 16] = key

    def collides():
        mujoco.mj_forward(m, d)
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = b1 in robot_bodies, b2 in robot_bodies
            if r1 != r2 and c.dist < -0.003:
                other = b2 if r1 else b1
                if other not in item_bodies and m.body(other).name != "world" or \
                        (m.body(other).name == "world" and m.geom(c.geom2 if r1 else c.geom1).name != "floor"):
                    return True
        return False

    results = {}
    for name, p in targets().items():
        best = None
        for by in np.arange(-0.08, -0.95, -0.06):
            for bx in np.arange(p[0] - 0.6, p[0] + 0.61, 0.1):
                set_q(bx, by)
                if collides():  # base pose itself hits something
                    continue
                ctl = au.Controller(m, d)
                for side in "rl":
                    for down in (True, False):
                        q = ctl.ik(side, p, down=down)
                        save = d.qpos.copy()
                        for adr, v in zip(ctl.qadr[side], q):
                            d.qpos[adr] = v
                        # keep the idle arm at the same lift height, clear of the counter
                        other = "l" if side == "r" else "r"
                        d.qpos[ctl.qadr[other][0]] = max(q[0], 0.75)
                        mujoco.mj_kinematics(m, d)
                        err = np.linalg.norm(d.site_xpos[m.site(f"{side}_tcp").id] - p)
                        ok = err < TOL and not collides()
                        d.qpos[:] = save
                        if ok and (best is None or (down and not best["down"])):
                            best = dict(base=[round(bx, 2), round(by, 2)], side=side, down=down,
                                        err=round(float(err), 4))
                    if best and best["down"]:
                        break
                if best and best["down"]:
                    break
            if best and best["down"]:
                break
        results[name] = {"target": np.round(p, 3).tolist(), "reachable": best is not None, **(best or {})}
        print(name, results[name], flush=True)
    out = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "aharobot_reach.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
