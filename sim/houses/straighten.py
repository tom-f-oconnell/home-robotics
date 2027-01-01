"""Straightens the finished map of a house (robot/mapping/tighten.py) and scores it again. map_house.py does this at its end.

    python sim/houses/straighten.py outputs/houses/57_tall_onepost_0

Changes map.npz, floor.pkl, map.png and run.json in place; run.json keeps the scores from before under "as_driven".
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping")) if p not in sys.path]
import house as hs  # noqa: E402
from find_things import load  # noqa: E402
from floor_map import FloorMap  # noqa: E402
from map_house import picture, score  # noqa: E402
from slam import compose, inverse  # noqa: E402
from tighten import tighten  # noqa: E402

SCORES = ("reachable_seen", "reachable_wrongly_taken", "pose_error_cm", "heading_error_deg", "pose_error_turned_to_fit_cm", "junk")


def lay_on(poses, true):
    """Where the map's origin is in the house if the whole map is laid on it as well as it goes, and the place errors left, in m."""
    ids = sorted(set(poses) & set(true))
    A, B = np.array([poses[k][:2] for k in ids]), np.array([true[k][:2] for k in ids])
    a, b = A - A.mean(0), B - B.mean(0)
    U, _, V = np.linalg.svd(a.T @ b)
    R = (U @ np.diag([1, np.sign(np.linalg.det(U @ V))]) @ V).T
    t = B.mean(0) - R @ A.mean(0)
    return np.array([*t, np.arctan2(R[1, 0], R[0, 0])]), np.hypot(*(A @ R.T + t - B).T)


def turned_to_fit(poses, true):
    e = 100 * lay_on(poses, true)[1]
    return [round(float(np.median(e)), 1), round(float(e.max()), 1)]


def straighten(folder, h):
    t0 = time.time()
    z, old, shots = load(folder)
    z = dict(z)
    new, n = tighten(shots, old)
    true = {int(i): t for i, t in zip(z["ids"], z["true"])}
    run = json.loads((folder / "run.json").read_text())
    run["pose_error_turned_to_fit_cm"] = turned_to_fit(old, true)
    run["straightened"] = dict(pairs=n, seconds=round(time.time() - t0))
    if not n:
        (folder / "run.json").write_text(json.dumps(run, indent=1))
        return run
    f = pickle.loads((folder / "floor.pkl").read_bytes())
    # The first pictures may have been turned too, so "where it started" no longer says how the map lies in the house. For scoring only.
    z["start"] = lay_on(new, true)[0]
    m = FloorMap()
    m.views, m.clear, m.bold = f["views"], f["clear"], f.get("bold", True)
    ids = sorted(new)
    for x, y, when in f["felt"]:  # where it bumped into something moves along with the picture of that time
        k = ids[min(int(when), len(ids)) - 1]
        m.felt.append((*compose(new[k], compose(inverse(old[k]), (x, y, 0.0)))[:2], when))
    st = m.draw(new)
    e = SimpleNamespace(map=m, poses=new, true_at=true, start=z["start"])
    res, got = score(h, e, st, true[ids[0]], z["body"])
    res["pose_error_turned_to_fit_cm"] = turned_to_fit(new, true)
    run.setdefault("as_driven", {k: run[k] for k in SCORES})
    run |= res
    z["poses"], z["state"] = np.array([new.get(int(k), np.full(3, np.nan)) for k in z["ids"]]), st
    np.savez_compressed(folder / "map.npz", **z)
    (folder / "floor.pkl").write_bytes(pickle.dumps(f | dict(felt=m.felt, poses=new)))
    (folder / "run.json").write_text(json.dumps(run, indent=1))
    picture(h, e, got, folder / "map.png")
    return run


def main():
    for folder in map(Path, sys.argv[1:]):
        run = json.loads((folder / "run.json").read_text())
        r = straighten(folder, hs.make_house(run["house"], run["robot"], run["seed"], run["junk_n"]))
        on = lambda q: sum((j["on_map"] or 0) >= 0.3 for j in q["junk"].values())  # noqa: E731
        for name, q in (("as driven", r.get("as_driven", r)), ("now", r)):
            print(folder.name, name, {k: q[k] for k in SCORES[:-1]}, f"junk on the map {on(q)} of {len(q['junk'])}", flush=True)
        print(r["straightened"], flush=True)


if __name__ == "__main__":
    main()
