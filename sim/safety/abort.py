"""How often can the robot put down what it holds, with a cat and people about? A flat map, no arms.

    python sim/safety/abort.py

The robot stands in a 4.6 x 4.0 m room and has to stop, holding something. Every 0.1 s homebot/safe_state.py picks what to do.
The cat and the people walk about, stop, and often come to the robot; nobody makes room for it or heeds the alarm, which is the hard case.
How they move is made up. 200 tries a row, about a minute.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homebot import safe_state as s  # noqa: E402

ROOM = np.array([2.3, 2.0])
DT = 0.1
SPOTS = [s.Spot("ahead", (0.9, 0.0), 8.0), s.Spot("behind", (-0.9, 0.0), 14.0), s.Spot("to the left", (0.0, 1.0), 11.0)]


class Walker:
    def __init__(self, rng, cat, stay):
        self.rng, self.stay = rng, stay
        self.p = rng.uniform(-ROOM, ROOM)
        self.v = np.zeros(2)
        self.until, self.goal = 0.0, self.p
        self.speed = 0.8 if cat else 1.0

    def step(self, t):
        if t > self.until:
            r = self.rng
            if r.random() < 0.5:  # comes to where the robot works
                self.goal = r.normal(0, 0.9, 2)
            else:
                self.goal = r.uniform(-ROOM, ROOM)
            self.goal = np.clip(self.goal, -ROOM, ROOM)
            n = np.hypot(*self.goal)
            if n < 0.5:
                self.goal = self.goal * 0.5 / max(n, 1e-6)
            self.until = t + r.exponential(self.stay)
        e = self.goal - self.p
        n = np.hypot(*e)
        self.v = e / n * min(self.speed, n / DT) if n > 0.02 else np.zeros(2)
        self.p = self.p + self.v * DT


def one(seed, kind, n_spots, people, stay):
    """Returns (seconds until it is down or None, nearest anybody came to the hand while it moved)."""
    rng = np.random.default_rng(seed)
    who = [Walker(rng, True, stay)] + [Walker(rng, False, stay) for _ in range(people)]
    plan = s.AbortPlan(kind, 0.3, SPOTS[:n_spots], hand=(0.5, 0.0))
    wh, t, at, done, nearest = s.RESERVE_WH / s.MARGIN, 0.0, None, 0.0, 9.0
    while True:
        for w in who:
            w.step(t)
        beings = [s.Being(tuple(w.p), tuple(w.v)) for w in who]
        act = s.next_action(plan, beings, wh)
        if act.what == "lower":
            return None, nearest
        if act.what == "put_down":
            if at is not act.spot and done > 0 and act.spot is not None:  # changed its mind: back to the middle first
                done = -done / 2
            at = act.spot
            done += DT
            h = np.array(plan.hand)
            nearest = min([nearest] + [float(np.hypot(*(w.p - h))) for w in who])
            if done >= act.spot.seconds:
                return t, nearest
        wh -= (s.MOVE_W if act.what == "put_down" else s.HOLD_W) * DT / 3600
        t += DT


def row(a):
    r = [one(i, *a) for i in range(200)]
    t = np.array([np.inf if x[0] is None else x[0] for x in r])
    return a, [100 * np.mean(t < lim) for lim in (30, 60, 300, np.inf)], min(x[1] for x in r)


if __name__ == "__main__":
    print(f"battery kept back: {s.RESERVE_WH:.0f} Wh, of which {s.RESERVE_WH / s.MARGIN:.0f} used here")
    rows = [(k, n, p, stay) for k in ("glass", "sharp") for p in (0, 2) for stay in (20.0, 120.0) for n in (1, 3)]
    print("a cat and ... people, each staying ... s on average where they are")
    print(f"{'holding':9}{'places':>7}{'people':>7}{'stay':>6}   down within 30 s, 1 min, 5 min, before the battery's last resort")
    with ProcessPoolExecutor() as ex:
        for (k, n, p, stay), pc, _ in ex.map(row, rows):
            print(f"{k:9}{n:7}{p:7}{stay:6.0f}   " + "".join(f"{x:7.1f}%" for x in pc), flush=True)
