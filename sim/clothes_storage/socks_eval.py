"""Score sock pairing (socks.py) on simulated socks (sock_scene.py), and fit its weights.

    MUJOCO_GL=egl python sim/clothes_storage/socks_eval.py --scenes 40
    MUJOCO_GL=egl python sim/clothes_storage/socks_eval.py --fit 60      # prints new WEIGHTS

Piles:
  mixed    4 pairs of any design, 1 pair of dark plain socks, 2 singles
  similar  2 designs, each with a near copy (one thing changed: size, leg length, accent
           colour or stripe width), as pairs; 2 pairs of any design
  dark     6 pairs of plain black, charcoal and navy socks differing only in shade and size

Counts, per pile: pairs confirmed correctly, confirmed wrongly, left for a person ("unsure"),
and missed. Two pairs of exactly the same design would count as interchangeable; that
doesn't happen here. Fitting uses seeds from 10000 up, scoring seeds from 0.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sock_scene as ss  # noqa: E402
import socks  # noqa: E402

PILES = ("mixed", "similar", "dark")


def near_copy(d, rng):
    what = rng.choice(["size", "leg", "accent", "period"] if d.kind != "plain" else ["size", "leg"])
    if what == "size":
        return dataclasses.replace(d, foot=d.foot * 1.12, width=d.width * 1.06)
    if what == "leg":
        return dataclasses.replace(d, leg=d.leg + (0.02 if d.leg < 0.09 else -0.04))
    if what == "accent":
        names = [c for c in ss.COLORS.values() if np.abs(np.subtract(c, d.accent)).max() > 0.2 and c != d.base]
        return dataclasses.replace(d, accent=names[rng.integers(len(names))])
    return dataclasses.replace(d, period=d.period * (1.5 if d.period < 0.024 else 0.67))


def pile(kind, seed):
    """(designs, one number per sock: the same number = a pair)."""
    rng = np.random.default_rng([PILES.index(kind), seed])
    if kind == "mixed":
        ds = [ss.random_design(rng) for _ in range(4)] + [ss.random_design(rng, True)]
        ds, ids = ds + ds + [ss.random_design(rng) for _ in range(2)], [*range(5), *range(5), 5, 6]
    elif kind == "similar":
        a = [ss.random_design(rng) for _ in range(2)]
        ds = a + [near_copy(d, rng) for d in a] + [ss.random_design(rng) for _ in range(2)]
        ds, ids = ds + ds, [*range(6)] * 2
    else:
        ds = [ss.random_design(rng, True) for _ in range(6)]
        ds, ids = ds + ds, [*range(6)] * 2
    return ds, ids, rng


def scene(args):
    kind, seed, wear, *robot = args
    ds, ids, rng = pile(kind, seed)
    img, masks = ss.render(ds, rng, wear=wear, robot=robot[0] if robot else None, seed=seed)
    found = socks.find_socks(img)
    truth = []
    for s in found:  # which true sock each blob is
        o = [np.logical_and(s.mask, m).sum() / np.logical_or(s.mask, m).sum() for m in masks]
        truth.append(ids[int(np.argmax(o))] if max(o) > 0.6 else -1)
    F = {(i, j): socks.compare(found[i], found[j]) for i in range(len(found)) for j in range(i + 1, len(found))}
    return kind, seed, truth, F, len(ds), sum(ids.count(i) == 2 for i in set(ids))


def judge(truth, F, w=None, **kw):
    n = len(truth)
    S = np.zeros((n, n))
    for (i, j), f in F.items():
        S[i, j] = S[j, i] = socks.score(f, w)
    r = socks.pair_up(S, **kw)
    good = sum(truth[i] == truth[j] >= 0 for i, j, _ in r.pairs)
    return good, len(r.pairs) - good, len(r.unsure), r


def fit(rows):
    from scipy.optimize import minimize

    X = np.array([f for r in rows for f in r[3].values()])
    y = np.array([r[2][i] == r[2][j] >= 0 for r in rows for i, j in r[3]], float)
    X1 = np.c_[np.ones(len(X)), X]
    s = np.r_[1.0, X.std(0)]
    wt = np.where(y > 0, (1 - y.mean()) / y.mean(), 1.0) ** 0.5

    def loss(w):
        z = X1 / s @ w
        return np.sum(wt * (np.logaddexp(0, z) - y * z)) + 0.5 * np.sum(w[1:] ** 2) * 0.05

    # every difference can only count against a match
    w = minimize(loss, np.zeros(X1.shape[1]), bounds=[(None, None)] + [(None, 0)] * X.shape[1]).x / s
    print(f"fitted on {len(y)} sock pairs, {int(y.sum())} of them true matches")
    print("WEIGHTS = np.array([" + ", ".join(f"{v:.3g}" for v in w) + "])")
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=20, help="piles of each kind")
    ap.add_argument("--wear", type=float, default=0.5, help="0 = like new, 1 = well worn, each sock differently")
    ap.add_argument("--fit", type=int, default=0, metavar="N", help="refit the weights on N piles of each kind first")
    ap.add_argument("--robot", help="seen by this robot's own head camera from beside the table, not by a perfect one straight above")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        w = None
        if a.fit:
            w = fit(list(ex.map(scene, [(k, 10000 + s, (0.2, 0.5, 1.0)[s % 3]) for k in PILES for s in range(a.fit)])))
        rows = list(ex.map(scene, [(k, s, a.wear, a.robot) for k in PILES for s in range(a.scenes)]))
    print(f"{'pile':8} {'pairs':>5} {'right':>6} {'wrong':>6} {'unsure':>6} {'missed':>6}   socks found")
    for k in PILES:
        t = dict(pairs=0, right=0, wrong=0, unsure=0, found=0, socks=0)
        bad = []
        for kind, seed, truth, F, n, np_ in rows:
            if kind != k:
                continue
            g, b, u, _ = judge(truth, F, w)
            t["pairs"] += np_
            t["right"] += g
            t["wrong"] += b
            t["unsure"] += u
            t["found"] += len(set(range(len(truth)))) if -1 not in truth else sum(x >= 0 for x in truth)
            t["socks"] += n
            if b:
                bad.append(seed)
        print(f"{k:8} {t['pairs']:5} {t['right']:6} {t['wrong']:6} {t['unsure']:6} {t['pairs'] - t['right'] - t['unsure']:6}   "
              f"{t['found']} of {t['socks']}" + (f"   wrong in seeds {bad}" if bad else ""))


if __name__ == "__main__":
    main()
