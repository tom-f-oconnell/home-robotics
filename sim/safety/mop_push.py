"""The base pushes the mop that it carries upright, 5 cm off the floor, into a cat that can't get away: how hard, with nothing watching the servos.

    python sim/safety/mop_push.py        # about a minute

The hand holds the handle 90 cm above the head by friction alone, as in mopping.py, and the wheels keep going for 30 cm after the first touch.
head    the mop's head, hit in the middle or near one end
handle  the handle, 45 cm above the floor
side    the same while the head goes sideways, as it does when the base turns
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "robot" / "aharobot")]
warnings.filterwarnings("ignore")
os.environ["HOMEBOT_PLAN"] = "0"
import grasping as g  # noqa: E402
import variants  # noqa: E402
from aharobot_utils import Controller  # noqa: E402

from homebot.coverage import Mop  # noqa: E402
from homebot.skills.candidates.mopping import RAISE  # noqa: E402
from sim.household import wetjet  # noqa: E402

K = 5000.0  # N/m, as in carry_push.py


def case(job):
    """(N over 0.1 s, peak N, mop still held, handle's lean at the end in degrees)"""
    way, part, speed = job
    M = Mop()
    spec = variants.make_spec("tall_onepost")
    spec.option.timestep = 0.001
    frame = spec.worldbody.add_frame()
    tool = mujoco.MjSpec.from_string(f"<mujoco><worldbody>{wetjet.mjcf((5.0, 0.0), 0.0)}</worldbody>{wetjet.CONTACT}</mujoco>")
    frame.attach_body(tool.body("wetjet"), "", "")
    u = np.array([1.0, 0, 0]) if way == "ahead" else np.array([0, -1.0, 0])
    head = np.array([M.shoulder[0] + M.hand_near, M.shoulder[1], M.joint_h + RAISE])
    half = np.array([0.03, 0.05, 0.05])
    if part == "handle":
        at = head + [0, 0, 0.45 - head[2]] + u * 0.10
    else:
        reach = wetjet.PAD[0] if way == "ahead" else wetjet.PAD[1]
        at = head + [0, 0, 0.06 - head[2]] + u * (reach + 0.10) + ([0, 0.10, 0] if part == "head's end" else [0, 0, 0])
    size = half if way == "ahead" else half[[1, 0, 2]]
    cat = spec.worldbody.add_body(name="soft", pos=at, gravcomp=1)
    cat.add_joint(name="give", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=u, stiffness=K, damping=0.4 * K ** 0.5)
    cat.add_geom(name="cat", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, mass=1, contype=3, conaffinity=3)
    m = spec.compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost")
    mujoco.mj_forward(m, d)
    c = Controller(m, d)
    p = head + [0, 0, M.length]
    q, e = c.ik_pose("r", p, g.tcp_frame([1.0, 0, 0], [0, -1.0, 0]))
    assert e < 0.01, e
    for a, j, v in zip(c.aids["r"], c.qadr["r"], q):
        d.qpos[j] = d.ctrl[a] = v
    j = m.joint("wetjet_free").qposadr[0]
    d.qpos[j:j + 7] = [*head, 1, 0, 0, 0]
    d.qpos[m.joint("wetjet_pitch").qposadr[0]] = wetjet.LEAN
    mujoco.mj_forward(m, d)
    grav = m.opt.gravity.copy()
    m.opt.gravity[:] = 0
    g.close_gripper(c, "r")
    m.opt.gravity[:] = grav
    c.run(0.7)
    felt, give = [], m.joint("give").qposadr[0]
    c.on_step = lambda *_: felt.append(K * abs(d.qpos[give]))
    wheels, sign = m.actuator("base_x" if way == "ahead" else "base_y").id, float(u.sum())
    t0, touch, back = d.time, None, None
    b = m.joint("base_x" if way == "ahead" else "base_y").qposadr[0]
    v = 0.0
    mop = m.body("wetjet").id
    body = m.geom_bodyid
    while d.time - t0 < 1.0 / speed + 3:
        v = min(speed, v + 0.5 * 0.001)
        d.ctrl[wheels] = sign * v
        c.step()
        if touch is None and felt[-1] > 1.0:
            touch = d.qpos[b]
        for k in range(d.ncon):
            x, y = (int(body[i]) for i in d.contact.geom[k])
            for a, o in ((x, y), (y, x)):
                if m.body_rootid[a] == mop and m.body_rootid[o] == m.body("base_link").rootid[0] and not m.body(o).name.startswith("link_r") and back is None:
                    back = len(felt), m.body(o).name, abs(d.qpos[b] - touch) if touch is not None else 0.0
        if back is not None or touch is not None and abs(d.qpos[b] - touch) > 0.30:
            break
    f = np.array(felt)
    R = d.body("wetjet").xmat.reshape(3, 3)
    held = np.linalg.norm(d.body("wetjet").xpos + R[:, 2] * M.length - d.site("r_tcp").xpos) < 0.10
    return np.convolve(f, np.ones(100) / 100, "valid").max(), f.max(), held, float(np.degrees(np.arccos(R[2, 2]))), touch is not None, back and back[1:]


if __name__ == "__main__":
    jobs = [(w, p, v) for w in ("ahead", "side") for p in (("head", "head's end", "handle") if w == "ahead" else ("head", "handle")) for v in (0.05, 0.18, 0.35)]
    with ProcessPoolExecutor(3, max_tasks_per_child=1) as ex:
        for (w, p, v), (mean, peak, held, lean, hit, back) in zip(jobs, ex.map(case, jobs)):
            print(f"{w:6}{p:11} {v:5} m/s  {mean:5.1f} N over 0.1 s, peak {peak:5.1f}  {'held' if held else 'lost the mop'}, leans {lean:3.0f} deg{'' if hit else '  NO TOUCH'}{f'  reaches {back[0]} after {100 * back[1]:.0f} cm' if back else ''}", flush=True)
