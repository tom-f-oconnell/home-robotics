"""Rough time to get a load of laundry from the bag into the drawers, by different routes.

    python sim/clothes_storage/compare_routes.py --pieces 20

Step times are medians from the simulations, except the ones marked "guess". Getting a piece out of the heap and
spreading it out (`SPREAD`) has never been simulated with clothes of this size; it is the same in every
route, so it changes the totals but not their order.
"""

from __future__ import annotations

import argparse

import numpy as np

# s, per design: put_away.py homes 20-23 (12 trials each), and docs/runs/types_1229 (33 small garments each)
ROBOTS = {
    "tall_onepost": dict(open=20.4, close=22.6, pick=27.4, place=42.4),
    "pitch_onepost": dict(open=19.1, close=30.2, pick=27.8, place=44.2),
}
PULL = {"shelf": 59.0, "pull": 72.0, "none": 0.0}  # getting an edge of the fold to stick out, put_away.py --shelf (in and out) or --from-fold
FOLD = 30.0  # 16 (shorts) to 39 (short tops)
SPREAD = 60.0  # guess
SET_ASIDE = 35.0  # guess: setting a folded piece down in a bag or on a tray, like the simplest placings in a drawer
MOVE_BAG = 60.0  # guess: taking the bag by its handles, a few metres, setting it down
BAG_ROW = 10  # folded pieces standing in one row, 55 cm, about 5.5 cm each


def openings(n, drawers, visible, rng, runs=4000):
    """Mean number of times a drawer is opened when the robot takes, among the `visible` pieces on top of
    the heap, one for the drawer that is open if there is one."""
    total = 0
    for _ in range(runs):
        heap = list(rng.integers(0, drawers, n))
        now = None
        while heap:
            top = heap[-visible:]
            if now in top:
                k = len(heap) - 1 - top[::-1].index(now)
            else:
                k, total = len(heap) - 1, total + 1
                if visible > 1:  # open the drawer that most of the visible pieces go to
                    best = max(set(top), key=top.count)
                    k = len(heap) - 1 - top[::-1].index(best)
                now = heap[k]
            heap.pop(k)
    return total / runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pieces", type=int, default=20)
    ap.add_argument("--drawers", type=int, default=4)
    ap.add_argument("--edge", choices=list(PULL), default="shelf", help="how an edge of the fold comes to stick out: a table with a pull-out shelf, pulling the fold, or it does already")
    a = ap.parse_args()
    n, rng = a.pieces, np.random.default_rng(0)
    trips = int(np.ceil(n / BAG_ROW))
    for name, t in ROBOTS.items():
        drawer, away = t["open"] + t["close"], t["pick"] + t["place"]
        each = SPREAD + FOLD + PULL[a.edge] + away
        print(f"\n{name}: {n} pieces, {a.drawers} drawers; one more handling of a folded piece {t['pick'] + SET_ASIDE:.0f} s, opening and closing a drawer {drawer:.0f} s")
        rows = [(f"fold at the dresser, {txt}", 1, o, n * each + o * drawer + MOVE_BAG)
                for txt, o in (("in the order they come", openings(n, a.drawers, 1, rng)),
                               ("choosing among 3 pieces on top", openings(n, a.drawers, 3, rng)),
                               ("choosing among 5 pieces on top", openings(n, a.drawers, 5, rng)),
                               ("sorted perfectly", a.drawers))]
        rows.append(("fold elsewhere, carry folded in the bag", trips, a.drawers * trips, n * (each + t["pick"] + SET_ASIDE) + a.drawers * trips * drawer + trips * MOVE_BAG))
        rows.append(("the same, on a tray that holds them all", 1, a.drawers, n * (each + t["pick"] + SET_ASIDE) + a.drawers * drawer + MOVE_BAG))
        for txt, tr, o, s in rows:
            print(f"  {txt:52s} {tr} trip{'s' if tr > 1 else ' '} {o:5.1f} drawer openings  {s / 60:5.0f} min")


if __name__ == "__main__":
    main()
