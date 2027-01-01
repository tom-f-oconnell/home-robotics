"""Could the lift feel by itself that the arm comes down on something, instead of switches under the arm?

    python sim/safety/lift_feel.py              # a few seconds: how hard the cat is pressed
    python sim/safety/lift_feel.py --chore F    # false alarms, from a recording made with feel_record.py

The arm comes down at a steady speed on a spring (2 or 5 N/mm, a cat against the floor). The lift notices once the force passes `trip`: what the
sensor is set to, plus whatever friction hides. After `late` the motor brakes at 10 m/s2 and goes back up. The arm itself counts as stiff, which
is the hard case. Foam: 12 mm, 1 N/mm, then it is flat.
"""

import argparse

import numpy as np

KS = (2000, 5000)
BRAKE = 10.0


def press(v, trip, late, k, foam=False, limit=80.0, dt=1e-4):
    """N on the cat, every dt."""
    z = t = 0.0
    u, seen, out = v, None, []
    while t < 0.6 + 0.02 / max(v, 0.02):
        if foam:
            soft = 1000.0 * k / (1000.0 + k)
            flat = 0.012 * 1000.0
            f = soft * z if soft * z < flat else flat + k * (z - flat / soft)
        else:
            f = k * z
        f = max(f, 0.0)
        if seen is None and f >= trip:
            seen = t
        if seen is not None and t > seen + late:
            u = max(u - BRAKE * dt, -0.1)
        if not (f >= limit and u > 0):  # the motor slips
            z += u * dt
        out.append(f)
        t += dt
        if z < 0:
            break
    return np.array(out)


def gentle(v, *a, **kw):
    for k in KS:
        f = press(v, a[0], a[1], k, **kw)
        n = int(0.1 / 1e-4)
        mean = np.convolve(np.r_[f, np.zeros(n)], np.ones(n) / n, "valid").max()
        if mean > 20 or f.max() > 40:
            return False
    return True


def fastest(*a, **kw):
    good = [v for v in np.arange(0.02, 0.52, 0.02) if gentle(v, *a, **kw)]
    return max(good) if good and gentle(0.02, *a, **kw) else 0.0


def force():
    print("fastest the arm may come down (m/s): 20 N over 0.1 s and 40 N at most, on 2 and 5 N/mm")
    print("trips at, N          ", *(f"{x:5}" for x in (3, 5, 10, 15, 20, 30)))
    for foam in (False, True):
        for late in (0.007, 0.012, 0.025, 0.05):
            print(f"{'foam' if foam else 'bare'}, {1000 * late:3.0f} ms late   ", *(f"{fastest(x, late, foam=foam):5.2f}" for x in (3, 5, 10, 15, 20, 30)))


def chore(path):
    """False alarms: how far the force at the lift is from what it was just before, while the arm comes down."""
    d = np.load(path)
    for s in "rl":
        t, v, _, touch, own = d[s].T[:5]
        n = len(t)
        before = np.array([np.median(touch[max(0, i - 100):max(1, i - 30)]) for i in range(n)])  # what it held 0.3 to 1 s ago
        down = v < -0.01
        if not down.any():
            print(f"{s}: this lift never comes down")
            continue
        change, count = touch - before, lambda x: int((np.diff(np.r_[0, x.astype(int)]) == 1).sum())
        print(f"{s}: comes down {down.sum() * 0.01:.0f} s of {n * 0.01:.0f} s. Its own movement adds up to {np.abs(own[down]).max():.0f} N, 99 of 100 under {np.percentile(np.abs(own[down]), 99):.1f} N")
        for trip in (3, 5, 10, 15, 20):
            print(f"   {trip:2} N: touches the chore means to make {count(down & (change > trip)):3}; more alarms from its own movement: {count(down & (np.abs(own) > trip)):3}"
                  f" if it isn't worked out, {count(down & (np.abs(own) * 0.2 > trip)):3} if it is worked out to within 20%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chore")
    a = ap.parse_args()
    chore(a.chore) if a.chore else force()
