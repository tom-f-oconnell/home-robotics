"""What the lift does when its power goes, and what slows it down.

    python sim/safety/lift_drop.py        # a few seconds

The stepper's two windings are simulated, with a 24 V, 4.2 A, 3 N m motor of the same size as the lift's (57 x 115 mm; AhaRobot doesn't
say more): 0.88 ohm and 3.4 mH a winding, 50 pole pairs (https://www.omc-stepperonline.com/nema-23-bipolar-3nm-425oz-in-4-2a-57x57x114mm-4-wires-stepper-motor-cnc.html).
75 mm a turn and at most 300 mm/s are from AhaRobot's own lift firmware (hilookas/AstraLiftController, src/main.cpp).
Not known, so tried over a range: the friction of belt, rail and motor. Nothing is measured.
"""

import numpy as np

G = 9.81
LEAD = 0.075
RADIUS = LEAD / (2 * np.pi)
R, L, POLES, KT = 0.88, 3.4e-3, 50, 3.0 / (np.sqrt(2) * 4.2)  # holding torque is with both windings at 4.2 A
ROTOR = 8e-5 / RADIUS ** 2  # kg as felt at the belt; 800 g cm2 (typical for the size)
RELAY = 0.025  # s until the relay has dropped out (Omron LY2, as its shop page gives it)
ARMS = {"right arm": 2.25, "left arm, with its post": 3.15}  # kg, from the robot's model


def drop(kg, friction, short=None, brake=None, v0=0.0, travel=1.5, balance=0.0, dt=2e-5):
    """Falls from `travel`. short: ohms added to each shorted winding, or None for open ones. brake: (N, seconds until it bites).
    v0: speed downwards when the power goes. balance: kg of counterweight. Returns (s to the bottom or None, m fallen, fastest m/s, m/s at the end)."""
    M, load = kg + ROTOR + balance, (kg - balance) * G
    y = t = fast = ia = ib = 0.0
    v, rr = v0, R + (short or 0.0)
    ke = KT / RADIUS  # V per m/s, N per A
    while t < 60.0 and y < travel:
        on = short is not None and t > RELAY
        if on:
            a = POLES * y / RADIUS
            s, c = np.sin(a), np.cos(a)
            ia += (-rr * ia + ke * v * s) / L * dt
            ib += (-rr * ib + ke * v * c) / L * dt
            hold = ke * (ia * s + ib * c)
        else:
            hold = 0.0
        fr = friction + (brake[0] if brake and t > brake[1] else 0.0)
        push = load - hold
        if abs(v) < 1e-4 and abs(push) <= fr:
            return None, y, fast, 0.0
        new = v + (push - fr * np.sign(v if abs(v) > 1e-4 else push)) / M * dt
        v = 0.0 if v * new < 0 else new
        y += v * dt
        t += dt
        fast = max(fast, v)
        if t > 12 and y < 0.002:
            return None, y, fast, v
    return t, y, fast, v


def steady(kg, short, v):
    """Newtons the shorted motor holds back at a steady speed (the usual formula), to check the simulation with."""
    w = v / RADIUS
    return KT ** 2 * w * (R + short) / ((R + short) ** 2 + (POLES * w * L) ** 2) / RADIUS


CASES = [("nothing", {}), ("windings shorted", dict(short=0.0)), ("shorted through 2.2 ohm", dict(short=2.2)),
         ("shorted through 4.7 ohm", dict(short=4.7)), ("spring brake, 2 N m, 50 ms", dict(brake=(2.0 / RADIUS, 0.05))),
         ("counterweight as heavy as the arm", dict(balance=-1))]


def main():
    from concurrent.futures import ProcessPoolExecutor
    print(f"most the shorted motor can hold back: {max(steady(1, 0, v) for v in np.linspace(0.001, 1, 2000)):.0f} N")
    rows = [(name, kw, arm, kg, load, fr, v0) for name, kw in CASES for arm, kg in ARMS.items() for load in (0.0, 1.5) for fr in (5.0, 15.0) for v0 in (0.0, 0.3)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_row, rows))
    for (name, _, arm, kg, load, fr, v0), (t, y, fast, end) in zip(rows, res):
        what = f"stops after {100 * y:.1f} cm" if t is None else f"down in {t:5.1f} s, {end:.2f} m/s at the bottom, {0.5 * (kg + load) * end ** 2:.1f} J"
        print(f"{name:34}{arm:24}{load:4} kg  friction {fr:4} N  {'lowering at 0.3 m/s' if v0 else 'standing':20}{what}")


def _row(a):
    _, kw, _, kg, load, fr, v0 = a
    kw = dict(kw)
    if kw.get("balance"):
        kw["balance"] = kg
    return drop(kg + load, fr, v0=v0, **kw)


if __name__ == "__main__":
    main()
