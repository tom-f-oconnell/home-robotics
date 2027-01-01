"""Find kg and N (newton) figures in the docs that don't have lb or lbf after them.

    python tools/us_units.py            # list them; exit code 1 if there are any
    python tools/us_units.py --fix      # add them: "9 kg (20 lb)", or "(9 kg / 20 lb)" inside parentheses
    python tools/us_units.py --fix README.md docs/safety.md

Left alone: code, link targets and link texts (often product names), torques (N·m, kg·cm), N/m, and servo names such as
"12 V 30 kg". Put <!-- units-ok --> on a line to leave that line alone.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"
SEP = r" ± | to | and | or |, |/| / |-|–"
FIGURE = re.compile(rf"(?<![\w.,·^$-])(?P<nums>(?:{NUM})(?:(?:{SEP})(?:{NUM}))*)(?P<gap>\s*)(?P<unit>kg|kN|N)\b"
                    r"(?!\s?[·*/]\s?[a-z]|\s(?:cm|mm|m)\b|-)")
PER = {"kg": ("lb", 2.204623), "N": ("lbf", 0.2248089), "kN": ("lbf", 224.8089)}
DONE = re.compile(r"\*{0,2}\s*(?:\(|/ |= )(?:about |~)?[\d.,]+(?:[^()|]{0,40}?[\d.,]+)?\s*(?:lb|lbf)\b")


def convert(num, unit):
    value = float(num.replace(",", ""))
    out = value * PER[unit][1]
    if out == 0:
        return "0"
    digits = len(num.replace(",", "").replace(".", "").strip("0"))
    sig = 3 if out >= 100 or (unit == "kg" and "." in num and digits >= 3) else 2
    text = f"{float(f'{out:.{sig}g}'):.10f}".rstrip("0").rstrip(".")
    return f"{int(text):,}" if text.isdigit() else text


def blank(text):
    """The same length, with everything that isn't prose replaced by a letter that can't match."""
    def out(m):
        return re.sub(r"[^\n]", "\x00", m[0])
    for pattern in (r"^```.*?^```", r"(`+)(?!`).+?(?<!`)\1(?!`)", r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\([^()\s]*(?:\([^()]*\)[^()\s]*)*\)",
                    r"<[^<>]+>", r"https?://\S+", r"^.*units-ok.*$"):
        text = re.sub(pattern, out, text, flags=re.S | re.M if "```" in pattern else re.M)
    return re.sub(r"(?:STS?|ST)\d{4}[^|\n]{0,20}\d+ V,? \d+ kg", out, text)


def depth(text, at):
    """How many parentheses are open at this place, in this paragraph or table cell."""
    start = max(text.rfind("\n\n", 0, at), text.rfind("\n- ", 0, at), text.rfind("|", 0, at), 0)
    part = text[start:at]
    return max(part.count("(") - part.count(")"), 0)


def figures(text):
    """(where to insert, match, what to insert) for each figure without its second unit."""
    prose = blank(text)
    for m in FIGURE.finditer(prose):
        after = prose[m.end():m.end() + 70]
        before = prose[max(0, m.start() - 12):m.start()]
        if DONE.match(after) or re.search(r"lbf? (?:\(|/ |= )(?:about )?$", before):
            continue
        unit = m["unit"]
        nums = re.sub(NUM, lambda n: convert(n[0], unit), m["nums"])
        nums = re.sub(r"\b([\d.,]+)(?: to |-|–)\1$", r"\1", nums)
        add = f"{nums} {PER[unit][0]}"
        own = re.match(r"\s?\((?!\()", after)  # its own parentheses follow: "3 kg (est.)" becomes "3 kg (6.6 lb, est.)"
        if own:
            yield m.end() + own.end(), m, f"{add}, "
        else:
            yield m.end(), m, f" / {add}" if depth(prose, m.start()) else f" ({add})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--fix", action="store_true")
    args = ap.parse_args()
    files = args.files or [ROOT / f for f in subprocess.check_output(["git", "ls-files", "*.md"], cwd=ROOT, text=True).split()]
    count = 0
    for f in files:
        text = f.read_text()
        found = list(figures(text))
        count += len(found)
        for at, m, add in found:
            line = text.count("\n", 0, m.start()) + 1
            print(f"{f}:{line}: {text[max(0, m.start() - 30):at]}{add}{text[at:at + 20]}".replace("\n", " "))
        if args.fix and found:
            for at, m, add in reversed(found):
                text = text[:at] + add + text[at:]
            f.write_text(text)
    print(f"{count} {'fixed' if args.fix else 'without a second unit'}")
    return bool(count) and not args.fix


if __name__ == "__main__":
    sys.exit(main())
