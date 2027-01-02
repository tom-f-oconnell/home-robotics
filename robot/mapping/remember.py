"""What the camera found in a mapped home, put into the register of things (homebot/home_objects.py).

    python robot/mapping/remember.py MAPPED_FOLDER HOME_FOLDER      # a folder that find_things.py has searched
    python robot/mapping/remember.py MAPPED_FOLDER HOME_FOLDER --floor      # also which floor is soft (rugs.py), a few minutes more

Every thing with a sure name goes in, not only those that a chore looks for: a chore or a person may want to point at any of them. The
next search of the same map finds the same things again and keeps their ids. A new map has its own origin, so it needs its own folder,
or the robot must first find its place on the old one (places.py).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])) if p not in sys.path]
import things as th

from homebot.home_objects import Home, Thing, apart

NOT_THINGS = ("robot arm", "door", "window", "painting")  # the robot itself, and what is part of the walls
LEAST = 0.2  # a score below this is too unsure a name to put before a person
CARRIES = ("kitchen counter", "dresser", "folding table", "wooden table", "dining table", "round table", "side table", "desk", "shelf", "bed")


def found_things(hits) -> list:
    """The best name for each thing seen, whatever it is."""
    words = th.WANTED | th.OTHERS
    best = {}
    for f in th.gather(hits, words, list(words), words):
        if f.thing not in best or f.score > best[f.thing].score:
            best[f.thing] = f
    # A litter box looks most like a box, and a hamper like a bin. Where the chores' own search settles on such a thing, its name counts
    chores = th.gather(hits, words, list(words), th.WANTED)
    for name in th.WANTED:
        f = th.where(chores, name)
        if f is not None and f.score >= th.SURE and f.score >= 0.4 * best[f.thing].score:
            f.score = max(f.score, LEAST)
            best[f.thing] = f
    out = []
    for f in sorted(best.values(), key=lambda f: -f.score):
        t = Thing("", f.name, list(f.pos), list(2 * f.half))
        if f.score >= LEAST and f.name not in NOT_THINGS and not any(f.name == o.name and apart(t, o) is not None for _, o in out):
            out.append((f, t))  # else a second sighting of a part of it
    return [f for f, _ in out]


def remember(home: Home, found, shots) -> list:
    """Puts them in, large ones first so that a small one can be said to stand on a large one. Returns what stands for each."""
    out = []
    for f in sorted(found, key=lambda f: -np.prod(f.half[:2])):
        bottom = f.pos[2] - f.half[2]
        on = [t for t in out if t.name in CARRIES and abs(f.pos[0] - t.pos[0]) < t.size[0] / 2 and abs(f.pos[1] - t.pos[1]) < t.size[1] / 2
              and abs(bottom - (t.pos[2] + t.size[2] / 2)) < 0.15 and bottom > 0.25]
        out.append(home.see(f.name, f.pos, 2 * np.maximum(f.half, 0.005), on=on[-1].id if on else None, picture=_crop(shots, f), score=round(float(f.score), 2)))
    return out


def _crop(shots, f):
    _, k, b = f.seen[0]
    im = shots[k].rgb
    x0, y0, x1, y1 = b
    m = 0.15 * max(x1 - x0, y1 - y0, 40)
    x0, y0, x1, y1 = max(int(x0 - m), 0), max(int(y0 - m), 0), min(int(x1 + m), im.shape[1]), min(int(y1 + m), im.shape[0])
    return np.ascontiguousarray(im[y0:y1, x0:x1])


def plan(home: Home, state, x0, cell=0.05, margin=0.4):
    """The floor map as a quiet picture: floor light, what stands on it grey. `state` as floor_map.py draws it, [y, x]."""
    ij = np.argwhere(state > 0)
    a, b = np.maximum(ij.min(0) - int(margin / cell), 0), np.minimum(ij.max(0) + int(margin / cell) + 1, state.shape)
    s = state[a[0]:b[0], a[1]:b[1]]
    im = np.full((*s.shape, 3), 226, np.uint8)
    im[s == 1] = (252, 252, 250)
    im[s == 2] = (150, 156, 153)
    im = cv2.resize(np.ascontiguousarray(im[::-1]), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    home.set_plan(im, x0 + a[1] * cell, x0 + a[0] * cell, cell / 4)


def main():
    mapped, folder = Path(sys.argv[1]), sys.argv[2]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/houses"))
    from find_things import load

    searched = (mapped / "sightings.pkl").stat().st_mtime
    if max(f.stat().st_mtime for f in (mapped / "shots").iterdir()) > searched:
        sys.exit(f"{mapped}: the pictures are newer than the search, so its boxes may lie in other pictures. Run find_things.py again.")
    z, poses, shots = load(mapped)
    home = Home.open(folder)
    got = remember(home, found_things(pickle.loads((mapped / "sightings.pkl").read_bytes())), shots)
    plan(home, z["state"], float(z["x0"]))
    if "--floor" in sys.argv[3:]:
        import rugs

        layer = rugs.soft_floor(shots, poses, z["state"], float(z["x0"]), z["top"], print)
        np.save(mapped / "soft_floor.npy", layer)
        got += [home.see("rug", (*mid, 0.0), (*size, 0.01)) for mid, size in rugs.rugs(layer, float(z["x0"]))]
    print(f"{len(got)} things, {len(home)} in the home: {', '.join(sorted(t.id for t in got))}")


if __name__ == "__main__":
    main()
