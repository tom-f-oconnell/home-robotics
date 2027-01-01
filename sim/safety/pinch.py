"""How hard the robot squeezes something that gets in its way, and how well different ways of stopping work.

    python sim/safety/pinch.py            # both tables, about 10 s
    python sim/safety/pinch.py lift       # or base

lift   the right arm comes down on something soft lying on the floor or on the base
base   the base (55 kg) drives into something soft that stands against a wall

"Something soft" is a plate on a spring: 2 to 5 N/mm for a cat's body (a guess: 45 N, a cat's weight, squeezes it by 1 to 2 cm),
60 N/mm for a shin. The robot's limits are those of its model; the 150 N of the lift and the wheel motors' numbers are
estimates (robot/aharobot/README.md, sim/power/energy.py). Nothing here is measured.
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
G = 9.81
MASS = 55.0
LATE = 0.02  # s, from a switch closing to the motors being told something else
# wheel motors, both together: as in sim/power/energy.py
WHEEL_R, KT, OHM, AMPS, ROLL = 0.0695, 0.35, 0.4, 20.0, 0.03
WHEELS_MAX = 2 * AMPS * KT / WHEEL_R


# ---------------------------------------------------------------- the arm coming down
def lift_case(stop, v, k, push=150.0, top=0.30, travel=0.012):
    """Right arm lowered at v (m/s) onto a plate whose top is at `top`. Returns (peak N, N after 3 s).
    push: N, the most the lift's motor gives. stop: None; "current": the lift's own force is watched, and 25 N less than it takes
    to lower the arm freely means contact; "switch": a strip under the arm that gives `travel` (1 N/mm) and switches after 3 mm.
    Either way the lift then goes back up 5 cm."""
    strip = f'''<body name="strip"><joint name="strip" type="slide" axis="0 0 1" stiffness="1000" damping="5" range="{-travel} 0"/>
      <geom name="strip" type="box" size="0.2 0.12 0.005" pos="0 0 {travel + 0.015}" mass="0.2" friction="0.5" solref="0.004 1"/></body>'''
    xml = f"""<mujoco><option integrator="implicitfast" timestep="0.0005"/><worldbody>
    <body name="soft" pos="0 -0.30 {top - 0.01}" gravcomp="1"><joint name="soft" type="slide" axis="0 0 1" stiffness="{k}" damping="{0.4 * k ** 0.5}"/>
    <geom name="soft" type="box" size="0.2 0.12 0.01" mass="0.5" friction="0.5" solref="0.004 1"/>{strip if stop == "switch" else ""}</body></worldbody></mujoco>"""
    m = variants.attach(xml, ROBOT).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, ROBOT, lift=0.5)
    a, dof, q = m.actuator("r1").id, m.joint("joint_r1").dofadr[0], m.joint("soft").qposadr[0]
    weight = m.body_subtreemass[m.body("link_r1").id] * G
    m.actuator_forcerange[a] = [-push, push]
    dt, drag = m.opt.timestep, m.dof_damping[dof]
    peak, low, cmd, trig, rest = 0.0, weight, 0.5, None, []
    while d.time < 4.0:
        if d.time > 0.3:
            if trig is None:
                cmd = max(cmd - v * dt, 0.12)
            elif d.time > trig + LATE:
                cmd = min(cmd + v * dt, back)
        d.ctrl[a] = cmd
        mujoco.mj_step(m, d)
        force = -k * d.qpos[q]
        peak = max(peak, force)
        low += (d.actuator_force[a] - drag * d.qvel[dof] - low) * dt / 0.01  # the motor's force less the drag, over 10 ms
        if trig is None and d.time > 0.4 and ((stop == "current" and low < weight - 25) or (stop == "switch" and d.qpos[m.joint("strip").qposadr[0]] < -0.003)):
            trig, back = d.time, cmd + 0.05
        if d.time > 3.5:
            rest.append(force)
    return peak, float(np.mean(rest))


# ---------------------------------------------------------------- the base driving into something
def base_case(stop, v, k, limit=WHEELS_MAX, travel=0.0, slow=2.0, dt=1e-4):
    """The base at v into a spring k (N/m) against a wall. Returns (peak N, N at the end).
    travel (m): how far the skirt gives (1 N/mm) before it is solid; its switch closes after 3 mm.
    stop: None: the drive goes on pushing, up to `limit`; "cut": the switch cuts the power and the base rolls on;
    "short": the same, and the motors' wires are shorted together, which brakes; "back": the switch makes the motor
    board brake at `slow` m/s2, then back off 5 cm."""
    x, u, t, peak, trig, f = -0.02, v, 0.0, 0.0, None, 0.0
    roll, kb = ROLL * MASS * G, 1000.0
    while t < 3.0:
        if x <= 0:
            f = 0.0
        else:  # skirt and soft thing in series; then the soft thing alone
            give = x * k / (k + kb)
            f = kb * give if give < travel else k * (x - travel)
            f = max(0.0, f + (0.4 * k ** 0.5 * u if give >= travel else 0.0))
        peak = max(peak, f)
        if trig is None and stop and x > 0 and (f >= 3.0):
            trig = t
        if trig is None or t < trig + LATE:
            drive = np.clip(3000 * (v - u), -limit, limit)
        elif stop == "cut":
            drive = 0.0
        elif stop == "short":
            drive = -2 * KT ** 2 * u / OHM / WHEEL_R ** 2
        else:
            want = v - slow * (t - trig - LATE)
            want = max(want, -0.1 if x > -0.05 else 0.0)
            drive = np.clip(3000 * (want - u), -WHEELS_MAX, WHEELS_MAX)
        u += (drive - f - roll * np.tanh(u / 0.002)) / MASS * dt
        x += u * dt
        t += dt
    return peak, f


def job(a):
    f, args, kw = a
    return {"lift": lift_case, "base": base_case}[f](*args, **kw)


def main(which):
    jobs = {}
    if "lift" in which:
        for v in (0.1, 0.25, 0.5):
            for k in (2000, 5000, 60000):
                for s, push in ((None, 150.0), (None, 80.0), ("current", 80.0), ("switch", 80.0)):
                    jobs["lift", f"{v} m/s", f"{k / 1000:g} N/mm", s, f"motor {push:g} N"] = ("lift", (s, v, k, push), {})
    if "base" in which:
        for v in (0.1, 0.2, 0.3, 0.5):
            for k in (2000, 5000, 60000):
                for s, lim, tr in ((None, WHEELS_MAX, 0.0), (None, 60.0, 0.0), ("back", 60.0, 0.0), ("cut", 60.0, 0.015),
                                   ("short", 60.0, 0.015), ("back", 60.0, 0.015), ("back", 60.0, 0.03)):
                    jobs["base", f"{v} m/s", f"{k / 1000:g} N/mm", s, f"wheels {lim:.0f} N", f"skirt gives {1000 * tr:g} mm"] = (
                        "base", (s, v, k), {"limit": lim, "travel": tr})
    with ProcessPoolExecutor() as ex:
        res = dict(zip(jobs, ex.map(job, jobs.values())))
    for key, r in res.items():
        print(*key, "->", *(f"{x:.2f}" if abs(x) < 10 else f"{x:.0f}" for x in r))


if __name__ == "__main__":
    main(sys.argv[1:] or ["lift", "base"])
