"""Names for what stands in a mapped home: the robot's pictures are searched for the things its chores need, and every find
is put on the map by its depth.

    found = find(shots, poses, WANTED)            # [Found], likeliest first
    where(found, "dishwasher")                    # the best one

The detector (OWLv2, robot/vision/detector.py) is asked by name and has never been trained on these houses. One picture's
opinion isn't worth much, so finds in the same place are added up, and a thing is called what most of them say.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path[:0] = [p for p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])) if p not in sys.path]
from floor_map import level, points  # noqa: E402

# What to look for, in the detector's words, and about how big it is across (m): (names, smallest, largest)
WANTED = {
    "dishwasher": (("a dishwasher", "a stainless steel dishwasher"), 0.35, 1.0),
    "knife block": (("a knife block", "a knife block with knives"), 0.05, 0.40),
    "litter box": (("a cat litter box", "an enclosed litter box"), 0.25, 0.75),
    "cat bowls": (("pet food bowls", "cat bowls on a mat"), 0.10, 0.65),
    "laundry basket": (("a laundry basket", "a plastic laundry basket"), 0.25, 0.90),
    "folding table": (("a white plastic folding table with metal legs",), 0.50, 1.6),
    "dresser": (("a dresser", "a chest of drawers"), 0.35, 1.8),
    "bed": (("a bed",), 0.8, 3.6),
    "sink": (("a sink", "a bathroom sink"), 0.2, 1.0),
    "toilet": (("a toilet",), 0.3, 1.0),
    "fridge": (("a refrigerator",), 0.4, 1.2),
    "trash can": (("a trash can", "a waste bin"), 0.15, 0.42),
    "sofa": (("a sofa", "a couch"), 0.8, 3.0),
}
# Where it may stand: its middle between these heights (m)
HEIGHT = {"litter box": (0.0, 0.4), "cat bowls": (0.0, 0.2), "knife block": (0.5, 1.6), "laundry basket": (0.0, 0.7), "toilet": (0.1, 0.8),
          "dishwasher": (0.1, 0.9), "folding table": (0.2, 0.9), "dresser": (0.1, 1.0), "bed": (0.1, 0.9), "sink": (0.3, 1.2)}
# How high its top is (m). A dishwasher is made to fit under a worktop, so its top is at 0.82 to 0.88 m; by its looks alone the
# detector calls a plain grey one a trash can or a fridge. The household's litter box is a covered one, 0.42 m high: by looks it is
# a "box", and a low laundry basket is the better "litter box". For another litter box, put its own height here.
TOP = {"dishwasher": (0.72, 0.95), "fridge": (1.1, 2.3), "trash can": (0.15, 0.8), "litter box": (0.32, 0.52), "folding table": (0.62, 0.85)}
# A thing with its top there and this long a side on the floor plan (m; the longer one, turned by up to 45 degrees) is likelier to be one
FITS = {"dishwasher": (0.5, 0.95), "litter box": (0.38, 0.75)}
LIKE = 1.6

# Asked as well, so that a cupboard isn't the best dishwasher in sight
OTHERS = {k: ((f"a {k}",), 0.0, 9.0) for k in (
    "chair", "kitchen counter", "wooden table", "toaster", "dining table", "round table", "television", "door", "window", "house plant", "painting", "box", "garbage bag",
    "side table", "desk", "shelf", "rug", "towel", "pillow", "sock", "shoe", "toy", "can", "fork", "plunger", "armchair", "lamp", "robot arm")}

SURE = 0.12  # a lower score is a guess: better to say that it wasn't found


@dataclass
class Found:
    name: str
    pos: np.ndarray  # middle of what was seen of it, on the map (z: height above the floor)
    half: np.ndarray
    score: float  # 0..1, the clearest looks together
    seen: list = field(default_factory=list)  # (score, picture, box) best first
    also: dict = field(default_factory=dict)  # what else it might be
    thing: int = -1  # the same number: another name for the same thing
    alone: float = 0.0  # its score before being marked down for a better name

    def entry(self, n: int) -> dict:
        """As an entry of the house tool list (homebot/data/house_tools.yaml)."""
        return {"id": f"{self.name.replace(' ', '_')}_{n}", "name": self.name, "kind": "furniture", "uses": [self.name],
                "location": {"frame": "map", "pos": [round(float(v), 3) for v in self.pos], "known": self.score >= SURE},  # else a guess
                "size_m": [round(float(2 * v), 2) for v in self.half], "seen": {"score": round(self.score, 2), "pictures": len(self.seen)}}


def choose(shots, poses, most=70, step=0.5):
    """Pictures that between them show everything from as many sides as `most` allows: by turns the one that adds the most."""
    seen = {}
    sets = {}
    for k, s in shots.items():
        if k not in poses:
            continue
        p, z = points(s.depth / 1000.0, s.f, s.cam, step=24, far=4.5)
        q = poses[k]
        c, n = math.cos(q[2]), math.sin(q[2])
        x, y = q[0] + c * p[:, 0] - n * p[:, 1], q[1] + n * p[:, 0] + c * p[:, 1]
        side = np.round(np.arctan2(y - q[1], x - q[0]) / (math.pi / 3)).astype(int) % 6
        tall = np.where(p[:, 2] > 0.08, 1, 0)
        near = (z < 2.2).astype(int)
        a, n_ = np.unique(np.c_[np.round(x / step), np.round(y / step), side, tall, near].astype(int), axis=0, return_counts=True)
        # close up, and not the bare floor
        sets[k] = {tuple(r): (3.0 if r[4] else 1.0) * (1.0 if r[3] else 0.1) for r, m in zip(a, n_) if m >= 2}
    out = []
    while sets and len(out) < most:
        k = max(sets, key=lambda k: sum(w * 0.35 ** seen.get(c, 0) for c, w in sets[k].items()))
        if sum(w * 0.35 ** seen.get(c, 0) for c, w in sets[k].items()) < 4:
            break
        for c in sets.pop(k):
            seen[c] = seen.get(c, 0) + 1
        out.append(k)
    return out


def place(shot, box):
    """(points of the thing in the box in the robot's frame with z from the floor, part of the box cut off) or None."""
    h, w = shot.depth.shape
    x0, y0, x1, y1 = box
    step = max(1, int(min(x1 - x0, y1 - y0) // 40))
    d = shot.depth / 1000.0
    allp, allz = points(d, shot.f, shot.cam, step=8)
    sub = np.zeros_like(d)
    a, b, c, e = int(max(y0, 0)), int(min(y1, h)), int(max(x0, 0)), int(min(x1, w))
    sub[a:b, c:e] = d[a:b, c:e]
    p, z = points(sub, shot.f, shot.cam, step=step, far=5.5)
    if len(p) < 15:
        return None
    a, b, c = level(np.vstack([allp, p]), np.r_[allz, z])
    p = np.c_[p[:, :2], p[:, 2] - a - b * p[:, 0] - c * p[:, 1]]
    up = p[:, 2] > max(0.02, 0.012 * float(np.median(z)) ** 2)
    if up.mean() > 0.15 and up.sum() > 12:  # the floor round it isn't part of it
        p, z = p[up], z[up]
    # in the box there may be something behind it, or in front: keep the biggest lump along the view
    r = np.hypot(p[:, 0] - shot.cam[0][0], p[:, 1] - shot.cam[0][1])
    o = np.sort(r)
    cut = np.flatnonzero(np.diff(o) > 0.25)
    if len(cut):
        ends = np.r_[0, cut + 1, len(o)]
        i = np.diff(ends).argmax()
        keep = (r >= o[ends[i]]) & (r <= o[ends[i + 1] - 1])
        p = p[keep]
    edge = (x0 < 4) or (y0 < 4) or (x1 > w - 4) or (y1 > h - 4)
    return p, edge


def find(shots, poses, wanted=WANTED, others=OTHERS, pictures=70, least=0.08, log=None) -> list:
    from vision import detector

    words = wanted | others
    names, hits = list(words), []
    for n, k in enumerate(choose(shots, poses, pictures)):
        hits += _search(detector, shots[k], poses[k], k, words, least)
        if log and n % 10 == 9:
            log(f"  {n + 1} pictures searched, {len(hits)} sightings")
    return gather(hits, words, names, wanted)


def look_closer(b, pose, pos, name) -> Found | None:
    """The robot stands before what may be a `name`, at `pos` on the map, and isn't sure. None if it isn't one, or still unsure."""
    got = where(from_close_by(b, pose, pos), name)
    return got if got and got.score >= SURE else None


def from_close_by(b, pose, pos) -> list:
    """What stands within reach of `pos`, named by a few pictures taken from here alone: the vague sightings from afar that left the robot
    unsure don't count any more."""
    from types import SimpleNamespace

    from vision import detector

    words, hits = WANTED | OTHERS, []
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = pos[0] - pose[0], pos[1] - pose[1]
    pan = -math.atan2(-s * dx + c * dy, c * dx + s * dy)
    _, _, _, (at, R) = b.look(0.0, 0.0)
    down = math.atan2(at[2] - pos[2], math.hypot(dx, dy)) + math.asin(np.clip(R[2, 2], -1, 1))  # further than where the head points now
    for n, (aside, up) in enumerate(((0.0, 0.0), (0.12, -0.08), (-0.12, 0.08))):  # the detector's mind changes with small things
        rgb, depth, f, cam = b.look(float(np.clip(pan + aside, -1.5, 1.5)), float(np.clip(down + up, -0.7, 0.35)))
        hits += _search(detector, SimpleNamespace(rgb=rgb, depth=depth * 1000.0, f=f, cam=cam), pose, n, words, 0.08)
    return [f for f in gather(hits, words, list(words), WANTED) if np.hypot(*(f.pos[:2] - np.asarray(pos[:2]))) < 0.8]


def _search(detector, s, q, k, words, least) -> list:
    """What one picture shows."""
    b, p = detector.boxes(s.rgb, {n: v[0] for n, v in words.items()})
    top = p.max(1)
    kept, hits = [], []
    for i in np.argsort(-top):
        if top[i] < least:
            break
        if kept and detector._iou(b[i], b[kept]).max() > 0.6:
            continue
        kept.append(i)
        got = place(s, b[i])
        if got is None:
            continue
        v, edge = got
        c, sn = math.cos(q[2]), math.sin(q[2])
        m = np.c_[q[0] + c * v[:, 0] - sn * v[:, 1], q[1] + sn * v[:, 0] + c * v[:, 1], v[:, 2]]
        lo, hi = np.percentile(m, 4, 0), np.percentile(m, 96, 0)
        hits.append(dict(k=k, box=b[i], p=p[i], lo=lo, hi=hi, edge=edge, far=float(np.hypot(*((lo + hi) / 2 - [q[0], q[1], 0])[:2]))))
    return hits


def _same(a, b, slack=0.12):
    """Whether two boxes on the floor plan are the same thing: their overlap is most of the smaller one."""
    lo, hi = np.maximum(a["lo"], b["lo"]) - slack / 2, np.minimum(a["hi"], b["hi"]) + slack / 2
    if (hi <= lo).any():
        return 0.0
    va, vb = (np.prod(x["hi"] - x["lo"] + slack) for x in (a, b))
    return float(np.prod(hi - lo) / min(va, vb) * (min(va, vb) / max(va, vb)) ** 0.33)


def _places(hits) -> list:
    """Sightings of the same place put together."""
    groups = []
    for h in sorted(hits, key=lambda h: -h["p"].max() * (0.6 if h["edge"] else 1)):
        best = max(groups, key=lambda g: _same(g, h), default=None)
        if best is not None and _same(best, h) > 0.35:
            best["hits"].append(h)
            whole = [x for x in best["hits"] if not x["edge"]] or best["hits"]
            whole = sorted(whole, key=lambda x: x.get("far", 0.0))[:4]  # depth gets worse with distance
            best["lo"], best["hi"] = np.median([x["lo"] for x in whole], 0), np.median([x["hi"] for x in whole], 0)
        else:
            groups.append(dict(lo=h["lo"], hi=h["hi"], hits=[h]))
    return groups


def gather(hits, words, names, wanted) -> list:
    """What stands where, strongest first."""
    out, scores = [], []
    for g in _places(hits):
        size = float(np.max((g["hi"] - g["lo"])[:2]))
        # the four clearest looks, and how much they say for each name on average. Adding up the best looks for each name on its own
        # made a hamper seen fifty times a certain litter box, a certain bin and a certain hamper at once
        clear = lambda x: x["p"].max() * (0.6 if x["edge"] else 1) * (1 if x.get("far", 0.0) < 2.5 else 0.7)  # noqa: E731
        looks = {}
        for x in sorted(g["hits"], key=clear)[::-1]:
            looks.setdefault(x["k"], []).append(x["p"] * (0.7 if x["edge"] else 1))
        # one look from each picture, and for each name the best box in it: a handle or a corner is no second look at the whole, and the
        # plunger behind a litter box doesn't take its name away
        P = np.array([np.max(v, 0) for v in list(looks.values())[:4]])
        s = P.sum(0) / max(len(P), 2)
        for i, nm in enumerate(names):
            lo, hi = words[nm][1:]
            if size < 0.6 * lo or size > 1.5 * hi:
                s[i] *= 0.3
            a, b = HEIGHT.get(nm, (-1, 9))
            if not a <= (g["lo"][2] + g["hi"][2]) / 2 <= b:
                s[i] *= 0.2
            a, b = TOP.get(nm, (-1, 9))
            if not a <= g["hi"][2] <= b:
                s[i] *= 0.4
            elif nm in FITS and FITS[nm][0] <= size <= FITS[nm][1]:
                s[i] *= LIKE
        o = np.argsort(-s)
        scores.append(s)
        for i in [i for i in o if names[i] in wanted][:4]:  # it may be listed under a second name, marked down for the better one
            if names[i] not in wanted or s[i] < 0.03:
                continue
            sc = float(s[i] * (1 if i == o[0] else 0.5 * s[i] / s[o[0]]))
            seen = sorted(((float(x["p"][i]), x["k"], x["box"]) for x in g["hits"]), key=lambda t: -t[0])
            out.append(Found(names[i], (g["lo"] + g["hi"]) / 2, (g["hi"] - g["lo"]) / 2, sc, seen, {names[j]: round(float(s[j]), 2) for j in o[:4]}, len(scores) - 1, float(s[i])))
    return _one_name_each(out)


def _one_name_each(found) -> list:
    """Likeliest first, but so that the first answers for two names aren't the same thing: a hamper may look more like a litter box
    than the litter box does."""
    from scipy.optimize import linear_sum_assignment

    if not found:
        return []
    names, things = sorted({f.name for f in found}), sorted({f.thing for f in found})
    S = np.zeros((len(names), len(things)))
    for f in found:
        S[names.index(f.name), things.index(f.thing)] = f.alone
    first = {(names[i], things[j]) for i, j in zip(*linear_sum_assignment(-S)) if S[i, j] > 0}
    for f in found:
        if (f.name, f.thing) in first:
            f.score = f.alone
    return sorted(found, key=lambda f: (f.score < SURE, (f.name, f.thing) not in first, -f.score))  # a guess never before a sure one


def where(found, name):
    return next((f for f in found if f.name == name), None)
