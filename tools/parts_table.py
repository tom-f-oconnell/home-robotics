#!/usr/bin/env python3
"""Bring the list of skills in docs/new_tasks/reusable_parts.md up to date from the code: name, what it does, its file, and which tasks use it.

    python tools/parts_table.py            # rewrites the part between the two markers
    python tools/parts_table.py --check    # only says whether it is out of date (exit 1)

What a skill does is the first sentence of its description in the code, so a new skill is listed by itself. The tables above the marker are
written by hand.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/new_tasks/reusable_parts.md"
BEGIN, END = "<!-- skills: made by tools/parts_table.py -->", "<!-- end of skills -->"


def first_sentence(text, most=160):
    text = " ".join((text or "").split()).replace("|", "/")
    s = re.split(r"(?<!e\.g)(?<!i\.e)\. (?=[A-Z\d])", text)[0].strip().rstrip(".")
    return s if len(s) <= most else s[:most].rsplit(" ", 1)[0] + " ..."


def used_in():
    use = defaultdict(set)

    def walk(x, task):
        if isinstance(x, dict):
            if "skill" in x:
                use[x["skill"]].add(task)
            for v in x.values():
                walk(v, task)
        elif isinstance(x, list):
            for v in x:
                walk(v, task)

    for f in (ROOT / "homebot/tasks").glob("*.json"):
        walk(json.loads(f.read_text()), f.stem)
    return use


def table():
    sys.path.insert(0, str(ROOT))
    from homebot import skills
    from homebot.core import SKILLS

    library = set(SKILLS)
    skills.load_candidates()
    use, rows = used_in(), []
    for name, s in sorted(SKILLS.items(), key=lambda x: (x[0] not in library, x[1].fn.__module__, x[0])):
        f = s.fn.__module__.split("homebot.skills.")[-1].replace(".", "/") + ".py"
        tasks = sorted(use[name])
        rows.append(f"| `{name}` | {first_sentence(getattr(s, 'description', '') or s.fn.__doc__)} | {f} | {'library' if name in library else 'candidate'} | {', '.join(tasks) if len(tasks) < 4 else f'{len(tasks)} tasks'} |")
    return "\n".join(["| Skill | What it does | File in `homebot/skills/` | State | Tasks that call it |", "| --- | --- | --- | --- | --- |", *rows])


def main():
    page = PAGE.read_text()
    a, b = page.index(BEGIN) + len(BEGIN), page.index(END)
    new = page[:a] + "\n" + table() + "\n" + page[b:]
    if "--check" in sys.argv:
        sys.exit(0 if new == page else "docs/new_tasks/reusable_parts.md is out of date: run python tools/parts_table.py")
    PAGE.write_text(new)


if __name__ == "__main__":
    main()
