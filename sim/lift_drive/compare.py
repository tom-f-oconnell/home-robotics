"""Compares motors and drivers for the arm lifts. A few seconds.

    python sim/lift_drive/compare.py                  # speed, heat, falling, pressing on a cat
    python sim/lift_drive/compare.py --chore u.npz    # energy and lift travel in a chore recorded with sim/safety/feel_record.py

All calculated, nothing measured. Motor data are from shop pages (links in README.md) unless marked as guessed.
"""

import argparse

import numpy as np

G, R = 9.81, 0.075 / (2 * np.pi)  # the belt moves 75 mm a turn
VBUS = 25.6
ARMS = {"right": 2.25, "left": 3.15}  # kg moving, from the robot's model (sim/safety/lift_drop.py)
HAND, FRICTION = 1.5, 10.0  # kg, N (guessed, 5 to 15)

# amps are the peak of one phase. kt: N m per amp at the motor. res: ohm a phase. lq: H a phase. phases 2 (stepper) or 3.
# gear: motor turns per pulley turn. rotor: kg m2, guessed from size except the stepper's (typical for the size).
STEPPER = dict(kt=3.0 / (np.sqrt(2) * 4.2), res=0.88, lq=3.4e-3, poles=50, phases=2, rotor=8e-5, gear=1)
MOTORS = {
    "stepper, 3 N m": STEPPER,
    "6374, 170 KV, straight on the pulley": dict(kt=8.27 / 170, res=0.04, lq=24e-6, poles=7, phases=3, rotor=3.5e-4, gear=1),
    "6374, 170 KV, 3:1 belt": dict(kt=8.27 / 170, res=0.04, lq=24e-6, poles=7, phases=3, rotor=3.5e-4, gear=3),
}


def amps(mot, force):
    return force * R / mot["gear"] / mot["kt"]


def copper(mot, i):
    return mot["phases"] / 2 * i**2 * mot["res"]


def top_speed(mot, force):
    """Fastest lift speed (m/s) at which the supply can still push the current for `force` through the windings. No field weakening."""
    i, limit = amps(mot, force), VBUS if mot["phases"] == 2 else VBUS / np.sqrt(3)
    ke = mot["kt"] * 2 / mot["phases"] if mot["phases"] == 3 else mot["kt"]  # V per rad/s, peak of a phase
    for v in np.arange(0.01, 10, 0.01):
        w = v / R * mot["gear"]
        if np.hypot(ke * w + mot["res"] * i, mot["poles"] * w * mot["lq"] * i) > limit:
            return v - 0.01
    return 10.0


def sink(mot, force, extra=0.0):
    """Steady speed (m/s) at which the motor with shorted windings holds `force`, or None if it can't at any speed."""
    ke = mot["kt"] * 2 / mot["phases"] if mot["phases"] == 3 else mot["kt"]
    w = np.linspace(0.01, 400, 400000)
    r = mot["res"] + extra
    hold = mot["kt"] * ke * w * r / (r**2 + (mot["poles"] * w * mot["lq"]) ** 2) * mot["gear"] / R
    ok = np.nonzero(hold >= force)[0]
    return w[ok[0]] * R / mot["gear"] if len(ok) else None


def press(v, kg, rotor, k, floor, foam=False, spread=0.0, notice=None, dt=2e-5):
    """N on a cat (spring k, N/m, against the floor) when the motor never carries less than weight - friction - floor.

    The motor lowers at v and may drop only to that force, so the arm can't be pushed down harder than `floor` (+ spread, N that friction
    differs from what was assumed). notice: seconds after the speed has halved until the motor lifts with 20 N more than the weight.
    """
    m, w = kg + rotor, kg * G
    fr = FRICTION - spread  # less friction than thought: presses harder
    low = w - FRICTION - floor
    z, u, t, seen, out = 0.0, v, 0.0, None, []
    while t < 0.6 + 0.02 / v:
        if foam:
            ks, flat = 1000.0 * k / (1000.0 + k), 12.0
            f = ks * z if ks * z < flat else flat + k * (z - flat / ks)
        else:
            f = k * z
        f = max(f, 0.0)
        motor = w - FRICTION + 300 * (u - v)
        if seen is None and u < v / 2 and f > 0:
            seen = t
        up = notice is not None and seen is not None and t > seen + notice
        motor = (w + 20 + fr if u > -0.05 else w) if up else np.clip(motor, low, w + 80)
        push = w - motor - f
        if abs(u) < 1e-4 and abs(push) <= fr:
            u = 0.0
        else:
            new = u + (push - fr * np.sign(u if abs(u) > 1e-4 else push)) / m * dt
            u = 0.0 if u * new < 0 else new
        z += u * dt
        t += dt
        out.append(f)
        if z < 0:
            break
    return np.array(out)


def ok(f, dt):
    n = int(0.1 / dt)
    mean = np.convolve(np.r_[f, np.zeros(n)], np.ones(n) / n, "valid").max()
    return mean <= 20 and f.max() <= 40


def fastest(rotor, **kw):
    dt, best = 1e-4, 0.0
    for v in np.arange(0.02, 0.61, 0.02):
        if all(ok(press(v, kg, rotor, k, dt=dt, **kw), dt) for k in (2000.0, 5000.0) for kg in (ARMS["right"], ARMS["left"] + HAND)):
            best = v
        else:
            break
    return best


def table():
    need = (ARMS["left"] + HAND) * G
    print(f"left arm with {HAND} kg: {need:.0f} N, {need * R:.2f} N m at the pulley. Going up with friction: {need + FRICTION:.0f} N, {(need + FRICTION) * R:.2f} N m")
    print("heat in the windings (W) holding the left arm empty / loaded; fastest up loaded; sinks with shorted windings, loaded; rotor as felt at the belt")
    for name, mot in MOTORS.items():
        e, l = (copper(mot, amps(mot, f)) for f in (ARMS["left"] * G, need))
        s, s0 = sink(mot, need), sink(mot, need, 4.7)
        felt = mot["rotor"] * mot["gear"] ** 2 / R**2
        show = lambda x: "falls" if x is None else f"{x:.2f} m/s"
        print(f"{name:38}{e:5.1f} /{l:5.1f} W {amps(mot, need):5.1f} A  up {top_speed(mot, need + FRICTION):4.2f} m/s  {show(s)} (with 4.7 ohm {show(s0)})  {felt:4.1f} kg")
    full = copper(STEPPER, 4.2)
    print(f"stepper at a fixed 4.2 A: {full:.0f} W; at a fixed 80 N: {copper(STEPPER, amps(STEPPER, 80)):.1f} W")
    print("\nfastest lowering onto a cat (20 N over 0.1 s, 40 N at most), motor carries the arm's weight all but `floor` N, no force sensor")
    for rotor, what in ((0.95, "small direct-drive motor, rotor 0.95 kg"), (2.5, "6374 straight on, 2.5 kg"), (8.4, "small 7.75:1 gear motor, 8.4 kg"), (22.0, "6374 with 3:1, 22 kg")):
        for spread in (0.0, 3.0):
            cells = [f"{'foam' if foam else 'bare'} {'stays' if n is None else 'backs off'} {fastest(rotor, floor=5.0, foam=foam, spread=spread, notice=n):4.2f}" for foam in (False, True) for n in (None, 0.012)]
            print(f"  {what:42} friction off by {spread:.0f} N: ", "  ".join(cells))


def chore(path):
    """Winding heat at a fixed current against current that follows the load, and how long the lifts move."""
    d = np.load(path)
    for s, arm in (("r", "right"), ("l", "left")):
        t, v, _, _, _, motor = d[s].T
        move = np.abs(v) > 0.01
        i = amps(STEPPER, np.abs(motor))
        way = np.abs(v).sum() * 0.01
        print(f"{arm}: {t[-1] - t[0]:.0f} s, moving {move.mean():.0%}, travels {way:.1f} m, fastest {np.abs(v).max():.2f} m/s; motor force usually {np.median(np.abs(motor)):.0f} N, 99 of 100 under {np.percentile(np.abs(motor), 99):.0f} N")
        print(f"   heat: fixed 4.2 A {copper(STEPPER, 4.2):.1f} W, following the load {copper(STEPPER, i).mean():.1f} W, following it with 50% in hand {copper(STEPPER, 1.5 * i).mean():.1f} W")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chore", nargs="+")
    a = ap.parse_args()
    if a.chore:
        for p in a.chore:
            print(p)
            chore(p)
    else:
        table()
