"""Smoke tests for a simulated robot. Runs on CPU in a few seconds.

    python robot/aharobot/check_model.py            # all checks
    python robot/aharobot/check_model.py --robot own --render   # another robot of variants.py; also writes check_*.png

Checks: the home pose holds under gravity, every actuator moves its joint, the grippers
can reach the floor and a 90 cm counter, a 1.5 kg payload (the paper's rating) can be
held level, and a cup-sized box can be grasped from a table and lifted.
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aharobot_utils as au  # noqa: E402
import variants  # noqa: E402

FAILS: list[str] = []
ROBOT = "tall_onepost"


@lru_cache
def scene() -> str:
    return str(variants.write_scene(ROBOT))


def check(cond: bool, msg: str):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def settle(m, d, seconds):
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)


def test_home_holds():
    m = mujoco.MjModel.from_xml_path(scene())
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    p0 = {s: d.site(f"{s}_tcp").xpos.copy() for s in "rl"}
    mujoco.mj_forward(m, d)
    p0 = {s: d.site(f"{s}_tcp").xpos.copy() for s in "rl"}
    t = time.perf_counter()
    settle(m, d, 2.0)
    rate = 2.0 / (time.perf_counter() - t)
    for s in "rl":
        err = np.linalg.norm(d.site(f"{s}_tcp").xpos - p0[s])
        check(err < 0.01, f"{s} gripper holds home pose under gravity (drift {err * 1000:.1f} mm)")
    print(f"     sim speed: {rate:.1f}x real time on this CPU (robot alone)")


def test_actuators_move():
    m = mujoco.MjModel.from_xml_path(scene())
    d = mujoco.MjData(m)
    for i in range(m.nu):
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        a = m.actuator(i)
        j = a.trnid[0]
        q0 = d.qpos[m.jnt_qposadr[j]]
        lo, hi = a.ctrlrange
        if a.name.startswith("base"):
            d.ctrl[i] = 0.3
        elif a.name.startswith("head"):
            d.ctrl[i] = 0.6
        else:
            d.ctrl[i] = lo + 0.25 * (hi - lo) if q0 > (lo + hi) / 2 else lo + 0.75 * (hi - lo)
        settle(m, d, 1.5)
        moved = abs(d.qpos[m.jnt_qposadr[j]] - q0)
        need = 0.1 if a.name.startswith(("base", "head")) else 0.2 * (hi - lo)
        check(moved > need, f"actuator {a.name} moves its joint ({moved:.3f})")


def reach_height(lift: float, pitch: float):
    """Lowest/highest fingertip-centre height for a lift position and wrist pitch."""
    m = mujoco.MjModel.from_xml_path(scene())
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.qpos[m.joint("joint_r1").qposadr[0]] = lift
    d.qpos[m.joint("joint_r5").qposadr[0]] = pitch
    mujoco.mj_forward(m, d)
    return d.site("r_tcp").xpos.copy()


def test_reach():
    low = reach_height(0.0, 1.5)
    high = reach_height(1.2, -1.5)
    check(low[2] < 0.03, f"gripper reaches the floor (tcp z = {low[2]:.3f} m at lift 0, wrist down)")
    check(high[2] > 1.2, f"gripper reaches above a 90 cm counter (tcp z = {high[2]:.3f} m at full lift, wrist up)")


def test_payload(mass=1.5):
    """Hang `mass` kg at the right TCP with the arm at full horizontal stretch."""
    spec = mujoco.MjSpec.from_file(scene())
    tcp = spec.site("r_tcp")
    body = spec.body("link_r6")
    load = body.add_body(name="payload", pos=tcp.pos)
    load.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], mass=mass, contype=0, conaffinity=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    # stretch the right arm straight out sideways (worst case for the wrist pitch servo)
    for jn, v in (("joint_r2", 0.0), ("joint_r3", 0.0), ("joint_r4", 0.0)):
        d.qpos[m.joint(jn).qposadr[0]] = v
        d.ctrl[m.actuator(jn.replace("joint_", "")).id] = v
    mujoco.mj_forward(m, d)
    z0 = d.site("r_tcp").xpos[2]
    settle(m, d, 2.0)
    sag = z0 - d.site("r_tcp").xpos[2]
    torque = abs(d.actuator_force[m.actuator("r5").id])
    limit = m.actuator("r5").forcerange[1]
    check(sag < 0.02, f"holds {mass} kg at the gripper, arm stretched (sag {sag * 1000:.1f} mm, "
          f"wrist pitch torque {torque:.2f} of {limit:.1f} N*m)")


def test_grasp():
    """Pick a 300 g, 6 cm box off a 75 cm table with the right gripper (scripted)."""
    spec = mujoco.MjSpec.from_file(scene())
    table = spec.worldbody.add_body(name="table", pos=[0.55, -0.2, 0.375])
    table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.25, 0.375], rgba=[0.6, 0.45, 0.3, 1])
    box = spec.worldbody.add_body(name="box", pos=[0.50, -0.2, 0.78])
    box.add_freejoint()
    box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.03], mass=0.3, rgba=[0.9, 0.2, 0.2, 1],
                 friction=[1.0, 0.02, 0.001])
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    variants.set_home(m, d, ROBOT, lift=0.8)  # above the table
    ctrl = au.Controller(m, d)
    target = d.body("box").xpos.copy()
    ctrl.set("r_gripper", 0.06)
    # pre-grasp above, wrist pointing down
    ctrl.move_tcp("r", target + [0, 0, 0.15], down=True, seconds=2.0)
    ctrl.move_tcp("r", target + [0, 0, 0.0], down=True, seconds=1.5)
    ctrl.set("r_gripper", 0.0)
    ctrl.run(1.0)
    ctrl.move_tcp("r", target + [0, 0, 0.2], down=True, seconds=1.5)
    ctrl.run(1.0)
    lifted = d.body("box").xpos[2] - target[2]
    check(lifted > 0.12, f"grasps and lifts a 300 g box off a table ({lifted * 100:.1f} cm)")
    return m, d


def render(m, d, path):
    r = mujoco.Renderer(m, 360, 480)
    imgs = []
    for cam in ("head_cam", "r_wrist_cam"):
        r.update_scene(d, cam)
        imgs.append(r.render())
    c = mujoco.MjvCamera()
    c.lookat[:] = [0.3, 0, 0.7]
    c.distance = 2.2
    c.azimuth = 150
    c.elevation = -20
    r.update_scene(d, c)
    imgs.append(r.render())
    from PIL import Image

    Image.fromarray(np.concatenate(imgs, 1)).save(path)
    print("     wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--robot", default=ROBOT)
    args = ap.parse_args()
    globals()["ROBOT"] = args.robot
    test_home_holds()
    test_actuators_move()
    test_reach()
    test_payload()
    m, d = test_grasp()
    if args.render:
        render(m, d, HERE / "check_grasp.png")
    print(f"\n{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
