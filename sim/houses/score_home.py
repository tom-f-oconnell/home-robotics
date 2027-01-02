"""One home from start to end, and the final checks: mapped, searched, switched on again somewhere else for a second look at what it isn't sure of.

    python sim/houses/score_home.py --house 5                                   # about 50 minutes on two CPU cores, 4 GB
    python tools/batch.py --seeds 89,91,100 --jobs 2 --limit 9000 --no-clips --out outputs/homes -- python sim/houses/score_home.py --house {seed} --out {out}

Ends with 0 only if every check passes. The checks are worked out from the simulator's state and decide alone; LIMITS has them. It stops after the
mapping if that has failed already, unless --all is given. What failed is noted for tools/batch.py, which groups the runs by it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parents[1] / "robot" / "aharobot"),) if p not in sys.path]
import failures  # noqa: E402

LIMITS = dict(
    seen=0.95,  # of the floor the robot could stand on if nothing lay about, all rooms together
    place_cm=5.0, place_worst_cm=15.0,  # the robot's own place while mapping, with the whole map laid on the house as well as it goes
    found=0.9,  # of the things the chores need: the first answer for its name is the real thing, after the second look
)


def of_map(run):
    """Checks on run.json: [(name, passed, what was measured, parts)]."""
    typical, worst = run["pose_error_turned_to_fit_cm"]
    touched = [x["thing"] for x in run["moved"] if x.get("touched_itself")]
    checked = all("touched_itself" in x for x in run["moved"])  # older runs didn't look
    return [
        ("no_self_contact", not touched and checked, f"touched itself while picking up {touched}" if touched else "never touched itself" if checked else "not checked in this run", ["robot"] if touched else []),
        ("no_bump", not run["bumped_into"], f"{len(run['bumped_into'])} bumps", sorted(set(map(str, run["bumped_into"])))),
        ("ran_over_nothing", not run["ran_over"], f"ran over {len(run['ran_over'])} things", run["ran_over"]),
        ("floor_seen", run["open_seen"] >= LIMITS["seen"], f"{run['open_seen']:.1%} of {run['open_m2']} m2", []),
        ("knows_its_place", typical <= LIMITS["place_cm"] and worst <= LIMITS["place_worst_cm"], f"{typical} cm off, {worst} at worst", []),
    ]


def of_search(look):
    """Checks on look_again.json, or None if the robot didn't find itself."""
    if look is None:
        return [("finds_itself_again", False, "didn't know where it was", [])]
    missed = sorted(k for k, v in look["after"].items() if not v["right"])
    n, was = len(look["after"]), sum(v["right"] for v in look["before"].values())
    return [
        ("finds_itself_again", True, "knew where it was", []),
        ("no_bump", not look["bumped"], f"{len(look['bumped'])} bumps on the second look", sorted(set(map(str, look["bumped"])))),
        ("ran_over_nothing", not look["ran_over"], f"ran over {len(look['ran_over'])} things on the second look", look["ran_over"]),
        ("items_found", n - len(missed) >= LIMITS["found"] * n - 1e-9, f"{n - len(missed)} of {n}, {was} before the second look", missed),
    ]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--house", type=int, required=True)
    a.add_argument("--robot", default="tall_onepost")
    a.add_argument("--in-doors", type=int, default=3)
    a.add_argument("--all", action="store_true", help="search the home even if the mapping has failed a check")
    a.add_argument("--again", action="store_true", help="only check what a run has left in the folder")
    a.add_argument("--out", type=Path, default=Path("outputs/homes"))
    a = a.parse_args()
    folder = a.out / f"{a.house}_{a.robot}_0"

    def step(script, *args):
        if not a.again:
            subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)

    def judge(rows, name):
        for check, ok, got, parts in rows:
            print(f"{'pass' if ok else 'FAIL'}  {check}: {got}", flush=True)
            if not ok:
                failures.note(check, step=name, parts=parts, measured=got)
        return all(r[1] for r in rows)

    step("map_house.py", "--house", a.house, "--robot", a.robot, "--in-doors", a.in_doors, "--out", a.out)
    good = judge(of_map(json.loads((folder / "run.json").read_text())), "mapping")
    if good or a.all:
        step("find_things.py", folder)
        look = folder / "look_again.json"
        if not a.again:
            look.unlink(missing_ok=True)
        step("look_again.py", folder)
        good &= judge(of_search(json.loads(look.read_text()) if look.exists() else None), "search")
    print("home ok" if good else "home failed")
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
