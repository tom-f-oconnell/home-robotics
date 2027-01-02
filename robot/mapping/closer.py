"""The robot goes and looks from close by at whatever it isn't sure of.

    better = look_again(explorer, found, ["dishwasher", "litter box"])     # found: things.find's answer; better: {name: Found}

A name is unsure if its best answer scores under CLEAR, or if it has none. Then the likeliest few candidates for it are visited, best first,
until one of them is clearly it. An answer that was sure enough stands unless another place turns out to be it.
"""

from __future__ import annotations

import math

import numpy as np
from arrive import before
from floor_map import TAKEN
from things import SURE, from_close_by, where

CLEAR = 0.30  # a better score than this isn't checked
NEAR = (0.40, 2.4)  # m from the thing
GOOD = (0.8, 1.5)  # m, for a small and for a large one: from a hand's width off, a dishwasher is a grey slab seen from above


def candidates(found, name, most=3) -> list:
    """Different places, likeliest first."""
    out = []
    for f in sorted((f for f in found if f.name == name and max(f.score, f.alone) > 0.04), key=lambda f: -max(f.score, f.alone)):
        if all(np.hypot(*(f.pos[:2] - g.pos[:2])) > 0.6 for g in out):
            out.append(f)
    return out[:most]


def look_again(e, found, names, log=print, most=3) -> dict:
    """e: an Explorer that knows where it is. The answers that it has changed or confirmed."""
    out, seen = {}, []  # seen: (where, what was there from close by), which may settle the next name without a drive
    for name in names:
        first = where(found, name)
        if first is not None and first.score >= CLEAR:
            continue
        best, unseen = None, False
        for c in candidates(found, name, most):
            there = next((got for at, got in seen if math.hypot(*(at - c.pos[:2])) < 0.3), None)
            if there is None:
                if not e.carefully(lambda c=c: e.go(lambda r: _view(e, r, c), f"perhaps {name}", most=60)):
                    log(f"  {name}? can't get near {np.round(c.pos[:2], 1)}: {e.last}")
                    unseen |= c.thing == first.thing
                    continue
                there = from_close_by(e.b, e.pose, c.pos)
                seen.append((np.array(c.pos[:2]), there))
            got = where(there, name)
            log(f"  {name}? at {np.round(c.pos[:2], 1)} {c.score:.2f} from afar, {got.score if got else 0:.2f} from close by" + (f", else {got.also}" if got else ""))
            # a round table that is a bit of a folding table too isn't one
            if got and got.score >= SURE and next(iter(got.also)) == name and (best is None or got.score > best.score):
                best = got
            if best and best.score >= CLEAR:
                break
        # what it couldn't get near for a look only gives way to something that looks better
        if best and not (unseen and first.score >= SURE and best.score < first.score):
            out[name] = best
    return out


def _view(e, r, c):
    half = np.minimum(c.half, 0.6)
    tall = r.f.cut(e.map.top) > 1.1
    return before(r, c.pos, half, NEAR, off_by=GOOD[int(half[:2].max() > 0.2)], tall=tall & (r.state == TAKEN))
