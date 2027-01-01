"""When to wash the robot's hands: only between chores, and only where what is on them matters for what comes next.

    python -m homebot.hygiene serve_wet_food clean_litter_box unload_dishwasher

The rules are data/hygiene.yaml. Two of them:
- after food, waste or a chemical, wash before anything else is touched, unless the next chore leaves the same dirt and doesn't need clean hands;
- before a chore that needs clean hands, wash if they have done anything else. Sanitizer only after waste, when food comes next."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache
def rules() -> dict:
    return yaml.safe_load((Path(__file__).parent / "data" / "hygiene.yaml").read_text())


def plan(chores, start: str = "used") -> list[dict]:
    """The chores in order with the washes in between: [{"do": name} or {"wash": [hands], "sanitize": bool, "why": str, "seconds": s}].
    `start` is what is on both hands now: clean, used, food, waste or chemical. An unknown chore counts as needing clean hands and leaving waste."""
    r = rules()
    s, known = r["seconds"], r["chores"]
    spec = [known.get(c) or dict(needs="clean", leaves="waste", hands=["right", "left"], food=True) for c in chores]
    on, out = dict.fromkeys(("right", "left"), start), []
    germs = {h for h in on if start in r["sanitized_after"]}  # washed but not sanitized since waste

    def wash(hands, sanitize, why):
        hands = sorted(hands, reverse=True)  # right first
        out.append(dict(wash=hands, sanitize=sanitize, why=why, seconds=s["trip"] + len(hands) * (s["wash_one_hand"] + s["sanitize_one_hand"] * sanitize)))
        for h in hands:
            on[h] = "clean"
            if sanitize:
                germs.discard(h)

    for i, (c, x) in enumerate(zip(chores, spec)):
        if x["needs"] == "clean":
            need = {h for h in x["hands"] if on[h] != "clean" or (x.get("food") and h in germs)}
            if need:
                wash(need, bool(x.get("food") and need & germs), f"before {c}")
        out.append(dict(do=c))
        if x["leaves"] != "same":
            for h in x["hands"]:
                on[h] = x["leaves"]
                if x["leaves"] in r["sanitized_after"]:
                    germs.add(h)
        after = spec[i + 1] if i + 1 < len(spec) else None
        dirty = {h for h in on if on[h] in r["washed_after"]}
        if dirty and not (after and after["needs"] != "clean" and after["leaves"] == x["leaves"]):
            food_next = bool(after and after["needs"] == "clean" and after.get("food"))
            wash(dirty, food_next and bool(dirty & germs), f"after {c}")
    return out


def total(steps) -> float:
    return sum(x.get("seconds", 0) for x in steps)


if __name__ == "__main__":
    steps = plan(sys.argv[1:])
    for x in steps:
        print(x.get("do") or f"    wash {' and '.join(x['wash'])}{', then sanitizer' if x['sanitize'] else ''} ({x['why']}, about {x['seconds']} s)")
    print(f"washing in all: {total(steps) / 60:.1f} min, {sum('wash' in x for x in steps)} times")
