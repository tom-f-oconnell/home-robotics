"""Check whether a candidate skill has earned a place in the library, and move it there.

    python -m homebot.promote press_harder runs/a runs/b runs/c            # report only
    python -m homebot.promote press_harder runs/a runs/b runs/c --apply    # move to skills/learned/

Rule (deliberately simple, edit MIN_* to taste): the skill ran in at least MIN_RUNS runs
covering at least MIN_SEEDS different layouts, every one of its steps passed its measured
checks, those runs' tasks succeeded, and no stored judgement flagged one of its steps as a
problem. Promotion is a person's decision: this script is never called by the LLM tools.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MIN_RUNS, MIN_SEEDS = 3, 3
SK = Path(__file__).resolve().parent / "skills"


def evidence(skill: str, run_dirs) -> dict:
    uses, seeds, problems = 0, set(), []
    for rd in map(Path, run_dirs):
        if not (rd / "report.json").exists():
            problems.append(f"{rd.name}: no report")
            continue
        r = json.loads((rd / "report.json").read_text())
        mine = [s for s in r["steps"] if s["skill"] == skill]
        if not mine:
            continue
        uses += 1
        seeds.add(r["seed"])
        last = {s["id"]: s for s in mine}
        for s in last.values():
            if not s["ok"]:
                problems.append(f"{rd.name}: step {s['id']} failed ({s['failure']})")
        if not r["success"]:
            problems.append(f"{rd.name}: the task as a whole did not succeed")
        for jf in (rd / "judgements").glob("*.json") if (rd / "judgements").exists() else []:
            j = json.loads(jf.read_text())
            for s in j["steps"]:
                if s["id"] in last and s["assessment"] == "problem":
                    problems.append(f"{rd.name}: judge {jf.stem} flagged step {s['id']}: {s['evidence']}")
    if uses < MIN_RUNS:
        problems.append(f"used in {uses} runs, need {MIN_RUNS}")
    if len(seeds) < MIN_SEEDS:
        problems.append(f"{len(seeds)} different layouts, need {MIN_SEEDS}")
    return {"skill": skill, "runs_using_it": uses, "seeds": sorted(seeds), "problems": problems, "eligible": not problems}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skill")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    ev = evidence(a.skill, a.runs)
    print(json.dumps(ev, indent=2))
    if a.apply:
        src = SK / "candidates" / f"{a.skill}.py"
        if not ev["eligible"] or not src.exists():
            raise SystemExit("not promoted: " + ("; ".join(ev["problems"]) or f"{src} not found"))
        code = re.sub(r'status\s*=\s*"candidate"', 'status="tested"', src.read_text())
        (SK / "learned" / src.name).write_text(code)
        src.unlink()
        print(f"promoted: homebot/skills/learned/{src.name} (commit it)")


if __name__ == "__main__":
    main()
