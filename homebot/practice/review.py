"""From saved attempts to better grasps. The whole procedure is in README.md; the steps:

    python -m homebot.practice.review report DATA                 # what works, what fails and how
    python -m homebot.practice.review sheet DATA --problems       # one picture per problem, to look through
    python -m homebot.practice.review label DATA ID slipped --why "caught the bag's seam"
    python -m homebot.practice.review learn DATA laundry_v2 --task laundry
    python -m homebot.practice.review retest DATA laundry_v2      # against every saved problem, on paper
    python -m homebot.practice.review compare DATA random laundry_v2     # after a session with both
    python -m homebot.practice.review rebuild DATA ID             # a dish problem, again in the simulator
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import choose
from .record import GOOD, attempts, is_problem, label_of, write_json

HELD = (GOOD, "misplaced", "stuck_to_hand")  # the grasp itself did its job
NOT_A_GRASP = ("out_of_reach", "crashed")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, w = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - w) / d, (c + w) / d


def share(k, n):
    lo, hi = wilson(k, n)
    return f"{k} of {n}" + (f" (likely {lo:.0%} to {hi:.0%})" if n else "")


def what(a):
    """Attempts that may be compared: same task and dish."""
    return a["task"] + (f"/{a['item']}" if a.get("item") else "")


def unsure(a):
    """The robot couldn't tell how it went, and nobody has said since. Not used as evidence."""
    return "doubtful" in a["flags"] and "label" not in a


def rows_for_learning(root, task, robot=None):
    """[(session, features, held)] of every attempt in which a grasp was really made."""
    out = []
    for _, a in attempts(root):
        if what(a) != task or (robot and a["robot"] != robot) or a.get("chosen") is None or label_of(a) in NOT_A_GRASP or unsure(a):
            continue
        out.append((a["id"].split("/")[0], a["considered"][a["chosen"]]["features"], label_of(a) in HELD))
    return out


def report(root) -> str:
    groups = defaultdict(list)
    for d, a in attempts(root):
        groups[what(a), a["robot"], a["strategy"]].append(a)
    lines = []
    for (task, robot, strategy), aa in sorted(groups.items()):
        good = [a for a in aa if label_of(a) == GOOD]
        lines += [f"## {task}, {robot}, strategy {strategy}", "", f"Moved: {share(len(good), len(aa))}", ""]
        for o, n in Counter(label_of(a) for a in aa).most_common():
            if o != GOOD:
                lines.append(f"- {o}: {n}, e.g. {', '.join(a['id'] for a in aa if label_of(a) == o)[:120]}")
        q = [a for a in aa if unsure(a)]
        if q:
            lines.append(f"- {len(q)} marked doubtful: look at the pictures and label them, they aren't learned from until then: {', '.join(a['id'] for a in q)[:120]}")
        flags = Counter(f for a in good for f in a["flags"])
        if flags:
            lines.append("- near misses among the good ones: " + ", ".join(f"{f} {n}" for f, n in flags.most_common()))
        t = [a for a in aa if "truth" in a or "label" in a]
        if t:
            right = sum((a["outcome"] == GOOD) == (label_of(a) == GOOD if "label" in a else a["truth"]["worked"]) for a in t)
            lines.append(f"- the robot's own verdict was right for {share(right, len(t))}"
                         + (" (checked against the simulator)" if any("truth" in a for a in t) else " (checked against a person's labels)"))
        rows = [(f, h) for a in aa if a.get("chosen") is not None and label_of(a) not in NOT_A_GRASP
                for f, h in [(a["considered"][a["chosen"]]["features"], label_of(a) in HELD)]]
        ok, no = [f for f, h in rows if h], [f for f, h in rows if not h]
        if len(ok) >= 4 and len(no) >= 4:
            diff = []
            for k in ok[0]:
                x, y = np.array([f[k] for f in ok]), np.array([f[k] for f in no])
                s = np.sqrt((x.var() + y.var()) / 2)
                if s > 1e-9:
                    diff.append((abs(x.mean() - y.mean()) / s, k, x.mean(), y.mean()))
            lines.append("- grasps that held differ most in: " + "; ".join(
                f"{k} {x:.3g} against {y:.3g}" for _, k, x, y in sorted(diff, reverse=True)[:3]) + " (a hint, not a proof)")
        lines.append("")
    return "\n".join(lines) or "no attempts saved yet"


def sheet(folder, a, out=None):
    """The attempt in one picture: every still in order, with what the checks said."""
    from PIL import Image, ImageDraw

    names = a["stills"]
    ims = [Image.open(Path(folder) / "stills" / f"{n}.png").convert("RGB") for n in names]
    w, h, cols = 320, 180, 4
    rows = -(-len(ims) // cols)
    pic = Image.new("RGB", (w * cols, (h + 16) * rows + 92), "white")
    dr = ImageDraw.Draw(pic)
    ev = {k: v for k, v in a["evidence"].items() if not k.startswith("effort")}
    head = [f"{a['id']}   {label_of(a).upper()}   {', '.join(a['flags'])}", json.dumps(a["move"])[:200]]
    text = json.dumps(ev)
    head += [text[i:i + 200] for i in range(0, min(len(text), 600), 200)]
    for i, line in enumerate(head):
        dr.text((6, 4 + 16 * i), line, fill="black")
    for i, (n, im) in enumerate(zip(names, ims)):
        x, y = w * (i % cols), 92 + (h + 16) * (i // cols)
        dr.text((x + 4, y + 2), n, fill="black")
        pic.paste(im.resize((w, h)), (x, y + 16))
    out = Path(out or folder) / ("sheet.png" if out is None else a["id"].replace("/", "_") + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    pic.save(out)
    return out


def label(folder, outcome, why="", by="person"):
    f = Path(folder) / "attempt.json"
    a = json.loads(f.read_text())
    a["label"] = dict(outcome=outcome, why=why, by=by)
    write_json(f, a)


def learn(root, name, task, robot=None, save=True):
    """Fit a chooser. It is judged on sessions it wasn't fitted on (each left out in turn;
    with a single session, on its later third), then fitted on everything and saved."""
    rows = rows_for_learning(root, task, robot)
    sessions = sorted({s for s, _, _ in rows})
    left_out = []
    if len(sessions) > 1:
        splits = [([r for r in rows if r[0] != s], [r for r in rows if r[0] == s]) for s in sessions]
    else:
        k = len(rows) * 2 // 3
        splits = [(rows[:k], rows[k:])]
    y, p = [], []
    for a, b in splits:
        try:
            st = choose.fit("x", [(f, h) for _, f, h in a])
        except ValueError:
            continue
        p += list(st.chances([f for _, f, _ in b]))
        y += [h for _, _, h in b]
    y, p = np.array(y, bool), np.array(p)
    if len(y) and y.any() and not y.all():
        d = p[y][:, None] - p[~y][None]
        left_out = dict(n=len(y), auc=round(float(((d > 0) + 0.5 * (d == 0)).mean()), 3))
    st = choose.fit(name, [(f, h) for _, f, h in rows], note=f"{task}, {robot or 'all robots'}, {len(sessions)} sessions")
    st.data["left_out"] = left_out or "too little data to judge"
    st.data["task"] = task
    path = st.save() if save else None
    return st, path


def retest(root, name):
    """What the strategy would do in every saved problem: the grasps that were considered then
    are ranked again. This is a prediction; only a session shows whether it is right."""
    st = choose.Strategy.load(name)
    out = []
    for d, a in attempts(root):
        if st.data.get("task") not in (None, what(a)) or a.get("chosen") is None or label_of(a) in HELD:
            continue
        ch = st.chances([c["features"] for c in a["considered"]])
        best = int(np.argmax(ch))
        out.append(dict(id=a["id"], outcome=label_of(a), chance_of_what_failed=round(float(ch[a["chosen"]]), 2),
                        best_chance=round(float(ch[best]), 2), rank_of_what_failed=int((ch > ch[a["chosen"]]).sum()) + 1, of=len(ch)))
    return out


def compare(root, old, new, task=None):
    """Two strategies that took turns in the same sessions."""
    n = {old: [0, 0], new: [0, 0]}
    both = {s.parent for s in Path(root).glob("*/session.json") if {old, new} <= set(json.loads(s.read_text())["strategies"])}
    for d, a in attempts(root):
        if d.parent in both and a["strategy"] in n and (task is None or what(a) == task) and label_of(a) not in NOT_A_GRASP and not unsure(a):
            n[a["strategy"]][0] += label_of(a) in HELD
            n[a["strategy"]][1] += 1
    (k0, n0), (k1, n1) = n[old], n[new]
    if not n0 or not n1:
        return dict(verdict="no session in which both took turns yet")
    # chance that the new one is really better, from the two counts alone
    rng = np.random.default_rng(0)
    p = float((rng.beta(k1 + 1, n1 - k1 + 1, 40000) > rng.beta(k0 + 1, n0 - k0 + 1, 40000)).mean())
    verdict = ("use the new one" if p > 0.95 else "keep the old one" if p < 0.05 else
               f"not clear yet; {'keep taking turns' if n0 + n1 < 200 else 'no difference that matters'}")
    return {old: share(k0, n0), new: share(k1, n1), "chance_new_is_better": round(p, 3), "verdict": verdict}


def rebuild(root, attempt_id, robot=None, times=4, seed=0, out=None):
    """The same dish in the same place, grasped the same way in the simulator, first exactly
    and then with the start moved by up to 5 mm. If the simulator fails in the same way, a fix
    can be tried there; if it doesn't, the cause is something it lacks (friction, a wet dish,
    a wrong map), and that is worth knowing before trusting it for this."""
    from . import dishes, standin
    from .record import Settings
    from .robot_api import OnlySensors
    from .session import Grasp, Limits, Session
    from .stations import Home

    a = json.loads((Path(root) / attempt_id / "attempt.json").read_text())
    if a["task"] != "dishes" or a.get("chosen") is None or a["move"]["src"] != "counter":
        raise SystemExit("only dish attempts that started on the counter can be rebuilt (crumpled cloth can't be copied from pictures)")
    home = Home.load(Path(__file__).parent / "homes" / f"{a['home']}.yaml")
    c = a["considered"][a["chosen"]]
    pose = lambda q: (np.array(q[0], float), np.array(q[1], float))  # noqa: E731
    move = dishes.Move(a["move"]["src"], a["move"]["dst"], pose(a["move"]["start"]), pose(a["move"]["goal"]))
    rng, res = np.random.default_rng(seed), []

    class Same(dishes.Dishes):
        def next_move(self, rng):
            return move

        def grasps(self, frame, mv, rng):
            return [Grasp(c["hand"], [pose(p) for p in c["pick"]], pose(c["lift"]), [pose(p) for p in c["place"]], c["opening"],
                          c["features"], dict(rel=pose(c["info"]["rel"]), goal=pose(c["info"]["goal"])))]

    for k in range(times):
        off = np.zeros(3) if k == 0 else np.r_[rng.uniform(-0.005, 0.005, 2), 0]
        real = standin.dish_stand_in(home, a["item"], robot or a["robot"], seed, (move.start[0] + off + [0, 0, 0.001], move.start[1]))
        r = OnlySensors(real)
        referee = standin.DishReferee(real, a["item"], home)
        st = Settings()
        st.video_hz = st.depth_hz = 0
        s = Session(r, Same(home, r, a["item"], dishes.Finder(home.stations["counter"], real.empty_counter)), Path(out or root) / "rebuilt", [choose.Strategy()], Limits(1), st, name=f"{attempt_id.replace('/', '_')}_{k}")
        s.run()
        res.append(dict(moved_mm=(1000 * off[:2]).round(1).tolist(), outcome=s.results[0]["outcome"], truth=referee(s.results[0])["worked"]))
    return dict(original=label_of(a), again=res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("do", choices=("report", "sheet", "label", "learn", "retest", "compare", "rebuild"))
    ap.add_argument("data", type=Path)
    ap.add_argument("what", nargs="*")
    ap.add_argument("--problems", action="store_true")
    ap.add_argument("--task", default=None, help="laundry, or dishes/<item>")
    ap.add_argument("--robot", default=None)
    ap.add_argument("--why", default="")
    ap.add_argument("--by", default="person")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.do == "report":
        print(report(a.data))
    elif a.do == "sheet":
        for d, x in attempts(a.data):
            if x["id"] in a.what or (a.problems and is_problem(x)):
                print(sheet(d, x, a.out))
    elif a.do == "label":
        label(a.data / a.what[0], a.what[1], a.why, a.by)
    elif a.do == "learn":
        try:
            st, path = learn(a.data, a.what[0], a.task or ap.error("learn needs --task"), a.robot)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        print(f"{path}\nfitted on {st.data['attempts']} grasps, {st.data['worked']} of which held; on sessions left out: {st.data['left_out']}"
              "\nIt is not used until a session is run with --strategy.")
    elif a.do == "retest":
        for r in retest(a.data, a.what[0]):
            print(json.dumps(r))
    elif a.do == "compare":
        print(json.dumps(compare(a.data, *a.what[:2], a.task), indent=1))
    else:
        print(json.dumps(rebuild(a.data, a.what[0], a.robot, out=a.out), indent=1))


if __name__ == "__main__":
    main()
