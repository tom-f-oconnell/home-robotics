"""The lift feels the load on its belt, learns its own friction and weighs what it holds at the start of each move. Is that enough?

    python sim/safety/lift_scheme.py        # about a minute

One move down of 0.5 m, many times over, with made-up friction. The force the sensor reads (a load cell at the belt's clamp, or the motor's
current or shaft encoder) while going down is

    weight of arm and load  -  friction  -  push of whatever is underneath  +  mass x acceleration  +  noise

The scheme: a friction map over the stroke, learned on earlier moves (every 5 cm); each move starts with 1 cm up and back down, which tells weight and
today's friction apart; after that nothing is learned, and the lift stops once the force is `trip` away from what it should be.
Scatter: how much friction differs from one pass to the next at the same place (standard deviation, N), which is what no calibration can remove.
Cat: 2 or 5 N/mm, squeezed against the floor. Late: 12 ms. Brakes at 10 m/s2.
"""

import numpy as np

DT, LATE, WEIGH, BINS = 0.001, 0.012, 0.03, 11
M, G = 2.25, 9.81


def moves(n, v, trip, scatter, cat=None, rng=None, drift=3.0, pose=0.0, learn="start", check=None, noise=1.0, bump=0.0, weigh="above"):
    """cat: None, "later" (30 to 100% of the way) or "already" (the arm starts out touching it). pose: N of friction more or less because the arm is
    stretched differently from when the map was made. weigh: "above" the start first, or "down" in the first 3 cm. learn: "start", or "always" (goes on adapting, 1 s). check: N the weighing may be off from what the
    robot knows it holds (None: believes the scale). bump: N of new friction at one place. Returns (stopped, N over 0.1 s, peak N) for each move."""
    rng = rng or np.random.default_rng(0)
    held = rng.uniform(0, 1.5, n)
    known = held + rng.normal(0, 0.05, n)  # kg: what it knows from the last time it weighed it, or from what the thing should weigh
    true_map = 10 + rng.normal(0, 2, (n, BINS)).cumsum(1) * 0.7  # N, the friction along the stroke when learned
    now = true_map + rng.normal(0, drift, (n, 1)) + rng.normal(0, scatter, (n, BINS)) + pose * rng.choice([-1, 1], (n, 1))
    if bump:
        now[np.arange(n), rng.integers(3, BINS - 1, n)] += bump
    k = rng.choice([2000.0, 5000.0], n)
    at = {"later": rng.uniform(0.15, 0.45, n), "already": np.zeros(n), None: np.full(n, 9.0)}[cat]
    z, u, a = np.zeros(n), np.zeros(n), np.zeros(n)
    if weigh == "above":  # 1 cm up and back down first, where nothing can be underneath: gives weight and friction apart
        offset0 = (held - known) * G - (now - true_map)[:, 0] + rng.normal(0, 0.7 * scatter + 0.2, n)
    seen, offset, count = np.full(n, np.inf), np.zeros(n), np.zeros(n)
    weighed = np.zeros(n, bool)
    if weigh == "above":
        offset, weighed = offset0, np.ones(n, bool)
    hist, total, peak, mean = [], np.zeros(n), np.zeros(n), np.zeros(n)
    err = np.zeros(n)
    for i in range(int((0.5 / v + 0.6) / DT)):
        t = i * DT
        x = np.clip(z / 0.05, 0, BINS - 1.001)
        j = x.astype(int)
        r = np.arange(n)
        mix = lambda q: q[r, j] * (1 - x + j) + q[r, j + 1] * (x - j)  # noqa: E731
        push = np.maximum(0, k * (z - at))
        moving = u > 0.005
        fric = np.where(moving, mix(now), 0)
        read = (M + held) * (G - a) - fric - push + rng.normal(0, noise, n)
        expect = (M + known) * (G - a) - np.where(moving, mix(true_map), 0)
        # a 3 ms filter; the robot knows its own speed, so it knows when friction starts
        err += (read - expect - err) * DT / 0.003
        steady = moving & (u > 0.9 * v)
        w = steady & ~weighed & (z < WEIGH)
        offset[w] += (err[w] - offset[w]) / (count[w] + 1)
        count[w] += 1
        fresh = ~weighed & (z >= WEIGH)
        if check is not None:
            seen[fresh & (np.abs(offset) > check)] = np.minimum(seen, t)[fresh & (np.abs(offset) > check)]
        weighed |= fresh
        if learn == "always":
            offset[weighed] += (err[weighed] - offset[weighed]) * DT / 1.0
        # before the weighing is done only a coarse check is possible
        coarse = ~weighed & steady & (err < -max(check or 0, 25.0))
        hit = (weighed & (t > 0.02) & (err - offset < -trip)) | coarse
        seen = np.where(hit & (z < 0.49), np.minimum(seen, t), seen)
        want = np.where(t > seen + LATE, -0.1, np.where(z < 0.5, v, 0))
        new = u + np.clip(want - u, -10 * DT, 2.0 * DT)
        new = np.where((push > 80) & (new > 0), 0, new)
        a = (new - u) / DT * 0.0 + np.clip(want - u, -10 * DT, 2.0 * DT) / DT
        u = new
        z += u * DT
        hist.append(push)
        total += push
        if len(hist) > 100:
            total -= hist[-101]
        mean, peak = np.maximum(mean, total / 100), np.maximum(peak, push)
    return np.isfinite(seen), mean, peak


def row(job):
    name, kw = job
    n = 2000
    calm = moves(n, **{**kw, "cat": None})[0]
    stop, mean, peak = moves(n, **{"cat": "later", **kw})
    return (f"{name:60} false alarms {100 * calm.mean():5.1f}%   cat: over 20 N {100 * ((mean > 20) | (peak > 40)).mean():5.1f}%, hardest {mean.max():3.0f} N, usually {np.median(mean):3.0f} N")


def tune(job):
    """The lowest trip that gives at most 1 false alarm in 1000 moves, and what the cat then feels."""
    v, s = job
    trip = next((t for t in range(3, 41) if moves(2000, v, t, s)[0].mean() <= 0.001), 41)
    return row((f"{v} m/s, scatter {s} N: trip at {trip} N", dict(v=v, trip=trip, scatter=s)))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(v, s) for v in (0.1, 0.16, 0.2, 0.25) for s in (1, 2, 3, 5)]
    b = dict(v=0.16, trip=8, scatter=1)
    more = [("0.16 m/s, scatter 1 N, trip at 8 N", b), ("  friction drifts by 10 N since the map was made", {**b, "drift": 10}),
            ("  the arm is stretched differently: 10 N more or less", {**b, "pose": 10}), ("  noise of 3 N instead of 1", {**b, "noise": 3}),
            ("  one place has 15 N of new friction (should stop)", {**b, "bump": 15}),
            ("  cat already touching at the start", {**b, "cat": "already"}),
            ("  the same, but weighed on the way down", {**b, "cat": "already", "weigh": "down"}),
            ("  the same, and checked against what it should hold, 10 N", {**b, "cat": "already", "weigh": "down", "check": 10})]
    with ProcessPoolExecutor(3) as ex:
        for x in ex.map(tune, jobs):
            print(x, flush=True)
        for x in ex.map(row, more):
            print(x, flush=True)
