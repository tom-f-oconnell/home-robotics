"""How hard the hand or forearm hits something soft from the side, where no switch strip is.

    python sim/safety/swing.py        # about 20 s

hand     the stretched right arm swings from the shoulder, and the hand hits the plate
forearm  the same, hitting it near the elbow, where the arm is stronger
turn     the base turns on the spot with the arm stretched out to its side
ahead    the base drives straight on with the arm stretched out in front (or the elbow a little bent): the push goes along the arm
drive    the hand, held out in front with the elbow bent (as at rest) or nearly straight, is pushed into the plate by the base

"Something soft" is the plate on a spring of pinch.py (2 to 5 N/mm for a cat's body, a guess), here held against a wall, which is the
worst case. The arm's strength is the model's: 6.8 N·m at the shoulder and elbow. Nothing is measured.
stop: None: the motor goes on pushing; "load": the servos' load is read 20 times a second, and 2 N·m more than the move needs backs off.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot" / "aharobot"))
warnings.filterwarnings("ignore")
import variants  # noqa: E402

ROBOT = "tall_onepost"
WHEELS = 175.0  # N, the limit in docs/safety.md
SPARE = 2.0  # N·m more than expected: touched something
LATE = 0.05  # s between looks at the servos' load


def case(what, v, k, stop, bend=0.0):
    """v: m/s where it hits. Returns (peak N, N after 3 s)."""
    probe = variants.make_spec(ROBOT).compile()
    pd = mujoco.MjData(probe)
    variants.set_home(probe, pd, ROBOT, lift=0.05)
    # shoulder straight out to the right of the robot for a swing, forward for a drive; the elbow bent by `bend`
    q2, q3 = {"drive": (1.0, bend), "ahead": (1.57, bend)}.get(what, (0.0, 0.0))
    joint = lambda m, n: m.joint(f"joint_r{n}").qposadr[0]  # noqa: E731
    pose = ((2, q2), (3, q3), (4, 0.0), (5, 0.0), (6, 0.0)) if what != "drive" or bend else ()  # (): the arm's resting pose, elbow bent
    for n, q in pose:
        pd.qpos[joint(probe, n)] = q
    mujoco.mj_kinematics(probe, pd)
    sh, el, tip = pd.xanchor[probe.joint("joint_r2").id].copy(), pd.xanchor[probe.joint("joint_r3").id].copy(), pd.site("r_tcp").xpos.copy()
    way = tip[:2] - sh[:2]
    if what in ("drive", "ahead"):
        at, n, r = tip, np.array([1.0, 0.0]), None
    elif what == "turn":  # the base turns on the spot, and the arm stretched out to the side sweeps round
        at, r = tip, float(np.hypot(*tip[:2]))
        n = np.array([-tip[1], tip[0]]) / r
    else:
        at = tip if what == "hand" else el + 0.35 * (tip - el)
        u = way / np.hypot(*way)
        n, r = np.array([-u[1], u[0]]), np.hypot(*(at[:2] - sh[:2]))
    yaw = np.arctan2(n[1], n[0])
    size = "0.01 0.05 0.12"
    gap = 0.12
    p = at[:2] + gap * n
    xml = f"""<mujoco><option integrator="implicitfast" timestep="0.0005"/><worldbody>
    <body name="soft" pos="{p[0]} {p[1]} {at[2]}" euler="0 0 {np.degrees(yaw)}" gravcomp="1"><joint name="soft" type="slide" axis="1 0 0" stiffness="{k}" damping="{0.4 * k ** 0.5}"/>
    <geom name="soft" type="box" size="{size}" mass="0.5" friction="0.5" solref="0.004 1"/></body></worldbody></mujoco>"""
    m = variants.attach(xml, ROBOT).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, ROBOT, lift=0.05)
    for j, q in pose:
        d.qpos[joint(m, j)] = d.ctrl[m.actuator(f"r{j}").id] = q
    soft, dt = m.joint("soft").qposadr[0], m.opt.timestep
    wheels = m.actuator("base_x").id
    yaw_a = m.actuator("base_yaw").id
    m.actuator_forcerange[wheels], m.actuator_forcelimited[wheels] = [-WHEELS, WHEELS], 1
    m.actuator_forcerange[yaw_a], m.actuator_forcelimited[yaw_a] = [-WHEELS * 0.24, WHEELS * 0.24], 1
    watch = [(m.actuator(f"r{j}").id, m.joint(f"joint_r{j}").dofadr[0]) for j in (2, 3)]
    a2 = watch[0][0]
    peak, trig, rest, look, cmd = 0.0, None, [], 0.0, q2
    while d.time < 4.0:
        t = d.time - 0.3
        sign = 1.0 if trig is None else -1.0 if t < trig + 0.1 / v else 0.0
        ramp = float(np.clip(t / 0.1, 0, 1))
        if what in ("drive", "ahead"):
            d.ctrl[wheels] = sign * ramp * v
        elif what == "turn":
            d.ctrl[yaw_a] = sign * ramp * v / r
        else:
            cmd += sign * ramp * v / r * dt
            d.ctrl[a2] = cmd
        mujoco.mj_step(m, d)
        f = k * d.qpos[soft]
        peak = max(peak, f)
        if stop and trig is None and t > 0.25 and d.time >= look:
            look = d.time + LATE
            extra = [abs(d.actuator_force[a] - m.dof_damping[q] * d.qvel[q]) for a, q in watch]
            if max(extra) > SPARE:
                trig = t
        if d.time > 3.5:
            rest.append(f)
    return peak, float(np.mean(rest))


def job(a):
    return case(*a)


if __name__ == "__main__":
    jobs = [(w, v, k, s, b) for w, b in (("hand", 0.0), ("forearm", 0.0), ("drive", 0.0), ("drive", 0.3)) for v in (0.1, 0.25, 0.5, 1.0)
            if w != "drive" or v <= 0.25 for k in (2000, 5000) for s in (None, "load")]
    with ProcessPoolExecutor(3) as ex:
        for j, (peak, rest) in zip(jobs, ex.map(job, jobs)):
            w, v, k, s, b = j
            print(f"{w:8}{('straight' if b else 'bent') if w == 'drive' else '':10}{v:5} m/s {k / 1000:g} N/mm  {s or 'goes on':8} peak {peak:5.0f} N  after 3 s {rest:5.0f} N", flush=True)
