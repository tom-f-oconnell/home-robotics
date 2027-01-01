"""How hard and for how long the robot can press on a trapped cat, with everything working and with one thing broken.

    python sim/safety/worst.py                  # table, about a minute
    python sim/safety/worst.py --film out_dir   # needs MUJOCO_GL=egl

base   the base backs into a cat that stands against a wall, with the skirt of docs/safety.md (15 mm of give, switches after 3 mm)
arm    the right arm comes down on a cat on the floor, with the strip under it (12 mm of give)

The cat's body is a spring of 2 to 5 N/mm, as in pinch.py. Calculated, nothing measured. What the plan promises and this takes for granted:
switch -> ESP32 -> motor board brakes and backs off 5 cm, 20 ms later; 0.5 s later the relay cuts the power if the switch is still pressed;
the relays need a pulse from the ESP32 and open 0.5 s after it goes quiet; the ESP32 stops everything 0.2 s after the computer goes quiet;
the base also stops if its wheels turn at less than half the speed asked for 0.3 s.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pinch  # noqa: E402
import variants  # noqa: E402

LATE, RELAY, STALL = 0.02, 0.5, 0.3  # s
SKIRT, STRIP = 0.015, 0.012  # m of give
SKIRT_K = 1000.0  # N/m
LIFT_N, WHEELS_N = 80.0, 175.0  # the limits of the plan
LONG = 6.0  # s simulated

# name: (what closes the switch: m of give, or None; the motor board obeys; the relay cuts; the force limit holds)
BASE_FAULTS = {
    "no protection at all, as the robot comes": "bare",
    "everything works": dict(trip=0.003),
    "computer hangs": dict(trip=0.003),
    "relay sticks": dict(trip=0.003, relay=False),
    "nearest switch stuck, its neighbour closes late": dict(trip=0.009),
    "all switches of that side dead": dict(trip=None, stall=True),
    "ESP32 dies as it touches": dict(trip=None, quiet=True),
    "motor board ignores the stop": dict(trip=0.003, obeys=False),
    "motor board runs away, limit lost": dict(trip=0.003, obeys=False, limit=pinch.WHEELS_MAX),
}
ARM_FAULTS = {
    "no protection at all, as the robot comes": "bare",
    "everything works": dict(trip=0.003),
    "computer hangs": dict(trip=0.003),
    "relay sticks": dict(trip=0.003, relay=False),
    "nearest switch stuck, its neighbour closes late": dict(trip=0.009),
    "all switches of the strip dead": dict(trip=None),
    "ESP32 dies as it touches": dict(trip=None, quiet=True),
    "lift driver ignores the stop": dict(trip=0.003, obeys=False),
}


def base(fault, v, k, dt=1e-4, late=LATE, brake=2.0, brake_n=None, seconds=LONG):
    """late: s from the switch to the motors. brake: m/s2 asked for; brake_n: the most the wheels may brake with. Trace of (t, x of the base beyond first touch, N on the cat), every ms."""
    bare = fault == "bare"
    f_ = {} if bare else fault
    limit = pinch.WHEELS_MAX if bare else f_.get("limit", WHEELS_N)
    x, u, t, f, touch, trig, slow_since, cut, out = -0.10 * v / 0.2, v, 0.0, 0.0, None, None, None, None, []
    while t < seconds:
        if x <= 0:
            f = give = 0.0
        else:
            give = x * k / (k + SKIRT_K)
            if bare or give >= SKIRT:
                give = 0.0 if bare else SKIRT
                f = max(0.0, k * (x - give) + 0.4 * k ** 0.5 * u)
            else:
                f = SKIRT_K * give
        if x > 0 and touch is None:
            touch = t
        if not bare and touch is not None:
            if trig is None and f_.get("trip") is not None and give >= f_["trip"]:
                trig = t
            slow_since = (slow_since if slow_since is not None else t) if u < 0.5 * v and trig is None else None
            if f_.get("stall") and slow_since is not None and t - slow_since > STALL:
                trig = t
            if cut is None and (f_.get("quiet") and t > touch + RELAY or
                                f_.get("relay", True) and trig is not None and t > trig + RELAY and give >= 0.003):
                cut = t
        if cut is not None:
            drive = 0.0
        elif trig is None or t < trig + late or not f_.get("obeys", True):
            drive = np.clip(3000 * (v - u), -limit, limit)
        else:
            want = max(v - brake * (t - trig - late), -0.1 if x > -0.05 else 0.0)
            drive = np.clip(3000 * (want - u), -(brake_n or pinch.WHEELS_MAX), brake_n or pinch.WHEELS_MAX)
        roll = pinch.ROLL * pinch.MASS * pinch.G
        u += (drive - f - roll * np.tanh(u / 0.002)) / pinch.MASS * dt
        x += u * dt
        t += dt
        if len(out) < t * 1000:
            out.append((t, x, f))
    return np.array(out)


def arm(fault, v, k, late=LATE, brake=None, seconds=LONG):
    """late: s from the switch to the lift's pulses. brake: m/s2 the lift slows down with (None: stops at once). Trace of (t, height of the arm's lift, N on the cat), every ms. Empty right arm."""
    bare = fault == "bare"
    f_ = {} if bare else fault
    top = 0.30
    strip = "" if bare else f'''<body name="strip"><joint name="strip" type="slide" axis="0 0 1" stiffness="1000" damping="5" range="{-STRIP} 0"/>
      <geom name="strip" type="box" size="0.2 0.12 0.005" pos="0 0 {STRIP + 0.015}" mass="0.2" friction="0.5" solref="0.004 1"/></body>'''
    xml = f"""<mujoco><option integrator="implicitfast" timestep="0.0005"/><worldbody>
    <body name="soft" pos="0 -0.30 {top - 0.01}" gravcomp="1"><joint name="soft" type="slide" axis="0 0 1" stiffness="{k}" damping="{0.4 * k ** 0.5}"/>
    <geom name="soft" type="box" size="0.2 0.12 0.01" mass="0.5" friction="0.5" solref="0.004 1"/>{strip}</body></worldbody></mujoco>"""
    m = variants.attach(xml, pinch.ROBOT, cover=False).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, pinch.ROBOT, lift=0.5)
    a, q, s = m.actuator("r1").id, m.joint("soft").qposadr[0], m.joint("joint_r1").qposadr[0]
    push = 150.0 if bare else LIFT_N
    m.actuator_forcerange[a] = [-push, push]
    g, dt, cmd, touch, trig, cut, out = None if bare else m.joint("strip").qposadr[0], m.opt.timestep, 0.5, None, None, None, []
    while d.time < seconds:
        t = d.time
        f = max(0.0, -k * d.qpos[q] - (0.0 if bare else 0.2 * 9.81))  # the strip, really fixed to the arm, lies on the plate here
        give = 0.0 if bare else -d.qpos[g]
        if touch is None and f > 4.0 and t > 0.3:
            touch = t
        if not bare and touch is not None:
            if trig is None and f_.get("trip") is not None and give >= f_["trip"]:
                trig, back = t, cmd + 0.05
            if cut is None and (f_.get("quiet") and t > touch + RELAY or f_.get("relay", True) and trig is not None and t > trig + RELAY and give >= 0.003):
                cut = t
                m.actuator_forcerange[a] = [0.0, 0.0]  # the model's own drag on the lift (400 N per m/s) stands for the shorted motor
        if t > 0.3:
            if trig is not None and t > trig + late and f_.get("obeys", True):
                u = v if brake is None else min(-v + brake * (t - trig - late), v)
                cmd = min(cmd + u * dt, back)
            else:
                cmd = max(cmd - v * dt, 0.02)
        d.ctrl[a] = cmd
        mujoco.mj_step(m, d)
        if len(out) < d.time * 1000:
            out.append((d.time, d.qpos[s], f))
    return np.array(out)


def sums(tr):
    """Peak N, s over 20 N, s over 40 N, s over 4 N, N at the end."""
    f = tr[:, 2]
    return f.max(), (f > 20).sum() / 1000, (f > 40).sum() / 1000, (f > 4).sum() / 1000, f[-200:].mean()


def job(a):
    what, name, v, k = a
    tr = (base(BASE_FAULTS[name], v, k) if what == "base" else arm(ARM_FAULTS[name], v, k))
    return sums(tr)


def main():
    jobs = [("base", n, v, k) for n in BASE_FAULTS for v in (0.1, 0.2) for k in (2000, 5000)]
    jobs += [("arm", n, 0.25, k) for n in ARM_FAULTS for k in (2000, 5000)]
    print("what, fault, speed, stiffness: peak N, s over 20 N, s over 40 N, s over 4 N, N after 6 s")
    with ProcessPoolExecutor(3) as ex:
        for j, r in zip(jobs, ex.map(job, jobs)):
            print(f"{j[0]:4} {j[1]:48} {j[2]:4} m/s {j[3] / 1000:g} N/mm: {r[0]:4.0f}  {r[1]:5.2f}  {r[2]:5.2f}  {r[3]:5.2f}  {r[4]:4.0f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--film")
    args = ap.parse_args()
    if args.film:
        from worst_film import film

        film(args.film)
    else:
        main()
