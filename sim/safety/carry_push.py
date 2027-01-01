"""The base pushes a hand that carries something into a cat that can't get away: how hard, with the servos watched and not.

    python sim/safety/carry_push.py        # about a minute

Wheels with up to 175 N, the whole plan of robot/aharobot/plan.py (servos read every 50 ms; 2 or 1 N·m counts as a touch; then it brakes and backs off).
one    a 20 cm long thing of 0, 0.5 or 1.5 kg held out in front by the right hand
both   a rigid 50 cm wide tray or basket of 1.5 or 3 kg held by both hands, hit in the middle or near one end
reach  how far the hands are in front of where they rest, 0 or 15 cm: further out, the arms are straighter
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
warnings.filterwarnings("ignore")
import variants  # noqa: E402
from aharobot_utils import Controller  # noqa: E402


def case(job):
    """(N over 0.1 s, peak N, which way it ended)"""
    hands, kg, reach, at, k, plan, speed, feel = job
    os.environ.update(HOMEBOT_COVER="axle", HOMEBOT_PLAN="1", HOMEBOT_DELAYS="/nowhere")
    import plan as P
    P.lim.SERVO_FEEL = feel
    if not plan:
        P.Plan._pushed_arm = lambda self: None
    lift = {"r": 0.50, "l": 0.05}  # hands at one height: the left arm stands on a 45 cm post

    def start(spec_or_model):
        m = spec_or_model
        d = mujoco.MjData(m)
        variants.set_home(m, d, "tall_onepost", lift=0.3)
        for s in "rl":
            j = m.joint(f"joint_{s}1")
            d.qpos[j.qposadr[0]] = d.ctrl[m.actuator(f"{s}1").id] = lift[s]
        mujoco.mj_forward(m, d)
        os.environ["HOMEBOT_PLAN"] = "0"
        c = Controller(m, d)
        os.environ["HOMEBOT_PLAN"] = "1"
        for s in "rl":
            p = d.site(f"{s}_tcp").xpos.copy() + [reach, 0, 0]
            q = c.ik(s, p)
            for i, v in enumerate(q):
                d.qpos[c.qadr[s][i]] = d.ctrl[c.aids[s][i]] = v
        mujoco.mj_forward(m, d)
        return d

    probe = variants.make_spec("tall_onepost").compile()
    d = start(probe)
    R, L = d.site("r_tcp").xpos.copy(), d.site("l_tcp").xpos.copy()
    spec = variants.make_spec("tall_onepost")
    spec.option.timestep = 0.001
    if hands == "both":
        mid, half = (R + L) / 2, [0.15, 0.25, 0.02]
        held = mid + [0.15, 0, 0]
    else:
        held, half = R + [0.10, 0, 0], [0.10, 0.02, 0.02]
    if kg:
        b = spec.worldbody.add_body(name="held", pos=held, gravcomp=1)  # its weight is left out: it only makes the simulated wrist sag out of the way
        b.add_freejoint(name="held")
        b.add_geom(name="held", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=kg, contype=2, conaffinity=2)
        for s in "rl" if hands == "both" else "r":
            e = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=f"link_{s}6", name2="held")
            e.solref = [0.004, 1]
            # where the thing is as seen from the wrist at the start
            w = probe.body(f"link_{s}6").id
            rot = d.xmat[w].reshape(3, 3)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rot.T.ravel())
            e.data = np.r_[np.zeros(3), rot.T @ (held - d.xpos[w]), quat, 1.0, 0.0]
    front = held[0] + half[0] if kg else R[0]
    y = {"middle": held[1], "end": held[1] - half[1] + 0.05}[at] if kg else R[1]
    b = spec.worldbody.add_body(name="soft", pos=[front + 0.12, y, held[2] if kg else R[2]], gravcomp=1)
    b.add_joint(name="give", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], stiffness=k, damping=0.4 * k ** 0.5)
    b.add_geom(name="cat", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.06, 0.08], mass=1, contype=3, conaffinity=3)
    m = spec.compile()
    d = start(m)
    if kg:
        j = m.joint("held").qposadr[0]
        d.qpos[j:j + 7] = [*held, 1, 0, 0, 0]
    felt, give = [], m.joint("give").qposadr[0]
    c = Controller(m, d, on_step=lambda *_: felt.append(k * abs(d.qpos[give])))
    wheels, end = m.actuator("base_x").id, "never noticed"
    c.step()
    c.plan.L = replace(c.plan.L, hand_out=speed, start=min(speed, c.plan.L.start), base=speed)
    while d.time < 0.25 / speed:
        d.ctrl[wheels] = 0.2
        c.step()
        if c.plan.log["touches"]:
            end = "noticed"
            break
    felt = np.array(felt)
    return np.convolve(felt, np.ones(100) / 100, "valid").max(), felt.max(), end


if __name__ == "__main__":
    jobs = [("one", kg, r, "middle", 5000, 1, v, 2.0) for kg in (0, 1.5) for r in (0.0, 0.15) for v in (0.1, 0.05)]
    jobs += [("both", kg, r, at, 5000, 1, v, f) for kg, r in ((1.5, 0.0), (3.0, 0.15)) for at in ("middle", "end") for v, f in ((0.1, 2.0), (0.05, 2.0), (0.1, 1.0), (0.05, 1.0), (0.03, 1.0))]
    jobs += [(h, kg, 0.15, "middle", 5000, 0, 0.1, 2.0) for h, kg in (("one", 1.5), ("both", 3.0))]
    with ProcessPoolExecutor(3, max_tasks_per_child=1) as ex:
        for (h, kg, r, at, k, p, v, f), (mean, peak, end) in zip(jobs, ex.map(case, jobs)):
            print(f"{h:5}{kg:4} kg, {100 * r:3.0f} cm further out, hit at the {at:7} {v:4} m/s, {f'servos at {f:g} N·m' if p else 'servos not watched':18} {mean:4.0f} N over 0.1 s, peak {peak:4.0f}  {end}", flush=True)
