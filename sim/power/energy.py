"""Estimate the battery power a robot draws while it does a simulated chore.

A Meter records every joint's torque and speed from the simulator and turns them into power
at the battery, with a simple motor model for each kind of motor. What the simulator doesn't
know (standby power, computer, cameras, converter losses) is in CONSTANT. Nothing here has been
measured on hardware.

    MUJOCO_GL=egl python sim/power/energy.py --robot tall_onepost --chore load --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "sim" / "dishwasher_loading"), str(ROOT / "sim" / "design_study"),
                str(ROOT / "sim" / "dish_unloading"), str(ROOT / "sim" / "dishwasher_cycle"),
                str(ROOT / "sim" / "dishwasher_loading" / "scripts"), str(ROOT / "robot" / "aharobot")]

G = 9.81
CONV = 0.90        # 24 V to 12 V converter, for the servos (assumed)

# Servo STS3215, 12 V: 2.7 A and 30 kg cm at stall, 0.18 A running free (published).
SERVO = dict(kt=30 * 0.0981 / 2.7, r=12 / 2.7, free=0.18 * 12)
# Damiao, seen from the output shaft. J4340: 14 N m at 4.11 A, 0.72 ohm (published; the page says milliohm,
# which can't be right). J4310: 3 N m at 2.5 A (published); resistance assumed to be the same.
J4340 = dict(kt=14 / 4.11, r=1.5 * 0.72, free=2.0)
J4310 = dict(kt=3 / 2.5, r=1.5 * 0.72, free=2.0)
# Lift stepper, 57 x 115 mm: 0.9 ohm. The driver holds 4.2 A peak (3 A rms in each of two windings)
# whether or not it moves, or half of that at rest if its half-current switch is on.
LIFT_FULL, LIFT_HALF, LIFT_EFF = 2 * 3.0**2 * 0.9 + 3, 2 * 1.5**2 * 0.9 + 3, 0.7
# Base: rolling resistance on carpet (assumed), hub motor (assumed: 0.35 N m/A, 0.4 ohm).
MASS, CRR, WHEEL_R, TRACK, HUB_KT, HUB_R = 55.0, 0.03, 0.0695, 0.436, 0.35, 0.4


def motors(m, robot):
    """{actuator id: (model, motors sharing the joint, drive ratio per metre or 1)}"""
    out = {}
    for i in range(m.nu):
        n = m.actuator(i).name
        if n[0] in "rl" and n[1:].isdigit():
            k = int(n[1:])
            if k == 1:
                continue
            if robot.startswith("pitch") and k in (2, 3, 4, 5):
                lim = m.actuator_forcerange[i, 1]
                if k == 3:  # 2:1 belt from a pair of motors: 80 N m
                    out[i] = (J4340, 1, 0.5)
                elif k == 4:
                    out[i] = (J4340, 1, 1.0)
                else:
                    out[i] = (J4310, 1, 1.0) if lim <= 7 and k == 2 else (J4340, 1, 1.0)
            else:
                out[i] = (SERVO, 2 if m.actuator_forcerange[i, 1] > 5 else 1, 1.0)
        elif n.endswith("gripper"):
            out[i] = (SERVO, 1, 0.015)  # 30 mm gear on a rack; 40 N per finger, both fingers on one servo
        elif n.startswith("head"):
            out[i] = (SERVO, 1, 1.0)
    return out


class Meter:
    EVERY = 5  # simulator steps between samples

    def __init__(self, robot):
        self.robot, self.k, self.rows, self.m = robot, 0, [], None

    def __call__(self, m, d):
        if self.m is None:
            self.m, self.mot = m, motors(m, self.robot)
            self.v = {i: m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)}
            self.lift = [m.actuator(n).id for n in ("r1", "l1")]
            self.base = [m.jnt_dofadr[m.joint(n).id] for n in ("base_x", "base_y", "base_yaw")]
            self.last = np.zeros(3)
        self.k += 1
        if self.k % self.EVERY:
            return
        dt = self.EVERY * m.opt.timestep
        servo = damiao = 0.0
        for i, (mod, n, ratio) in self.mot.items():
            tau, w = d.actuator_force[i], d.qvel[self.v[i]]
            if self.m.actuator(i).name.endswith("gripper"):
                tau = 2 * tau  # the model drives one finger and mirrors the other
            tau, w = tau * ratio, w / ratio
            amps = abs(tau) / n / mod["kt"]
            p = n * (amps**2 * mod["r"] + (mod["free"] if abs(w) > 0.02 else 0.0)) + max(0.0, tau * w)
            if mod is SERVO:
                servo += p
            else:
                damiao += p
        lift = still = 0.0
        for i in self.lift:
            f, v = d.actuator_force[i], d.qvel[self.v[i]]
            mech = max(0.0, f * v) / LIFT_EFF
            lift += LIFT_FULL + mech
            still += (LIFT_FULL if abs(v) > 0.003 else LIFT_HALF) + mech
        vel = d.qvel[self.base].copy()
        acc, self.last = (vel - self.last) / dt, vel
        sp, yaw = np.hypot(*vel[:2]), abs(vel[2])
        base = 0.0
        if sp > 0.005 or yaw > 0.01:
            along = float(acc[:2] @ vel[:2] / sp) if sp > 1e-6 else 0.0
            force = MASS * (np.clip(along, -1.0, 1.0) + CRR * G)      # both wheels together
            twist = 5.0 * np.clip(acc[2] * np.sign(vel[2]), -2, 2) + CRR * MASS * G * TRACK / 2  # inertia 5 kg m2 (assumed)
            for s in (1, -1):
                t = (force * (sp > 0.005) / 2 + s * twist / TRACK * (yaw > 0.01)) * WHEEL_R
                w = (sp + s * yaw * TRACK / 2) / WHEEL_R
                base += (t / HUB_KT) ** 2 * HUB_R + max(0.0, t * w)
        self.rows.append((servo / CONV, damiao, lift, still, base))
        if len(self.rows) % 60000 == 0:  # every 10 minutes, in case a long run is cut short
            print(json.dumps(dict(so_far=self.report())), flush=True)

    def report(self):
        a, dt = np.array(self.rows), self.EVERY * self.m.opt.timestep
        n = max(1, round(0.1 / dt))
        smooth = lambda x: np.convolve(x, np.ones(n) / n, "valid")
        names = ("servos", "arm_motors", "lifts_full_current", "lifts_half_at_rest", "base")
        tot = a[:, [0, 1, 2, 4]].sum(1)
        return dict(minutes=round(len(a) * dt / 60, 1),
                    mean_W={k: round(float(a[:, i].mean()), 1) for i, k in enumerate(names)},
                    moving_total_W=round(float(tot.mean()), 1),
                    p99_W=round(float(np.percentile(tot, 99)), 1), peak_0p1s_W=round(float(smooth(tot).max()), 1),
                    peak_servo_0p1s_W=round(float(smooth(a[:, 0]).max()), 1),
                    base_moving_share=round(float((a[:, 4] > 0).mean()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--chore", choices=("load", "start", "unload"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dishwasher", default="real", choices=("simple", "real"))
    a = ap.parse_args()
    meter = Meter(a.robot)
    from dish_unloading import scene

    scene.use_dishwasher(a.dishwasher)
    say = lambda s: print(s, flush=True)
    if a.chore == "load":
        import full_load

        r, _ = full_load.run(a.robot, "wide_flat_pads", a.seed, on_step=meter, log=say)
        r = dict(done=r["loaded"])
    elif a.chore == "unload":
        import unload_full

        scene.set_cupboard_height(1.55, 0.28)
        r = unload_full.run(a.robot, a.seed, on_step=meter, log=say, cutlery=True, door=True)
        r = dict(done=r["total"], cutlery=r.get("cutlery"))
    else:
        import run_cycle

        r = run_cycle.run(a.robot, a.seed, on_step=meter, say=say)
        r = dict(done=r["ok"])
    print(json.dumps(dict(robot=a.robot, chore=a.chore, seed=a.seed) | r | meter.report(), default=str), flush=True)


if __name__ == "__main__":
    main()
