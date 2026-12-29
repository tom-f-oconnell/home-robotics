"""Sum up a batch of garment runs on one page: every run's result and what each fold did.

    python sim/laundry_folding/summarise_batch.py fold_runs/batch_1229_0930

Give it the folder run_garment_batch.sh made (or the unpacked .tar.gz, or any folder of
fold_garment.py runs). It reads the <garment>_<seed>_trace.json files, so it needs
neither the recordings nor the simulator. Runs of the same garment and seed are listed
together, so the different ways of running it (main, old_release, two_stage, no_unhook,
retry, old_grab, old_all) can be compared line by line.

Per run: pass or fail, each of LeHome's distances (x = outside the rule), the three checks
on the robot (closest the arms came, lowest the fingertips went, fastest joint), and the
neatness measures. Per fold and hand: how many cloth vertices the hand closed on, how
many were still at the fingers once lifted and at the drop, how many came up with the
open hand at most and at the last step of letting go, and how far from its target the held
cloth lay, before the hand left and once it had gone.
"""
import json
import sys
from pathlib import Path

GARMENTS = ["top_long", "top_short", "pant_long", "pant_short"]
GROUPS = ["main", "old_release", "two_stage", "no_unhook", "retry", "old_grab", "old_all", "release_high",
          "old_grab_low"]
HAND = {"r": "right", "l": "left"}


def order(seq, x):
    return seq.index(x) if x in seq else len(seq)


def run_line(group, t):
    r = t["result"]
    end = next((e for e in t["events"] if e["event"] == "end"), {})
    rules = "  ".join(f"{n} {d['cm']}{'' if d['passed'] else ' x'}" for n, d in end.get("details", {}).items())
    verdict = "PASS" if str(r["success"]) == "True" else "fail"
    if verdict == "fail" and str(r.get("rule_pass")) == "True":
        verdict = "fail (the fold passes LeHome's rule; a check on the robot fails)"
    line = (f"{group:13s} {verdict}  {rules}\n"
            f"{'':13s} arms {r.get('arm_gap_mm', '?')} mm apart at closest, fingertips {r.get('table_gap_mm', '?')} mm"
            f" above the table at lowest, fastest joint {r.get('max_joint_speed', '?')} rad/s,"
            f" reach within {r.get('worst_ik_mm', '?')} mm\n"
            f"{'':13s} fills {r.get('rect_fill', '?')} of its rectangle, level share {r.get('level_share', '?')}"
            f" (flat {r.get('level_share_flat', '?')}), pile {r.get('pile_cm', '?')} cm, footprint"
            f" {r.get('footprint_ratio', '?')}; release {r.get('release', '?')} with the fingertips"
            f" {r.get('drop_clear_mm', '?')} mm above the cloth lying there, went back to free cloth"
            f" {r.get('shake_offs', '?')}x (allowed {r.get('unhooks_allowed', '?')} per release), folds that"
            f" didn't stay {r.get('fold_misses', '?')}, retries {r.get('retries', '?')};"
            f" {r.get('sim_seconds', '?')} s simulated in {r.get('wall_seconds', '?')} s")
    if r.get("error"):
        line += f"\n{'':13s} error: {r['error']}"
    return line


def fold_lines(t):
    stages = {}
    for e in t["events"]:
        if e["stage"].startswith("fold"):
            stages.setdefault(e["stage"], []).append(e)
    out = []
    for stage, evs in stages.items():
        def first(name):
            return next((e for e in evs if e["event"] == name), {})

        closed, lifted, drop, result = first("closed"), first("lifted"), first("at drop"), first("fold result")
        letting_go = [e for e in evs if "cloth_up_with_hand" in e]
        sides = list(closed.get("held", {})) or list(result.get("off_mm", {}))
        if not sides:
            out.append(f"{'':15s}{stage}: " + ", ".join(dict.fromkeys(e["event"] for e in evs)))
            continue
        for s in sides:
            bits = [f"closed on {closed.get('held', {}).get(s, '?')}",
                    f"{lifted.get('near_fingers', {}).get(s, '?')} at the fingers once lifted",
                    f"{drop.get('near_fingers', {}).get(s, '?')} at the drop"]
            if letting_go:
                up = [e["cloth_up_with_hand"].get(s, 0) for e in letting_go]
                bits.append(f"up with the open hand {max(up)} at most, {up[-1]} at the last step")
            n = sum(e["event"] == "unhook" and s in e.get("sides", []) for e in evs)
            if n:
                bits.append(f"went back down {n}x to free cloth")
            if any(e["event"] == "left hooked" and s in e.get("sides", []) for e in evs):
                bits.append("left with cloth still up")
            miss = [e["mm"] for e in evs if e["event"] == "reach miss" and e.get("side") == s]
            if miss:
                bits.append(f"hand missed its target by up to {max(miss)} mm")
            if s in result.get("off_mm", {}):
                before = result.get("off_before_hand_left_mm", {}).get(s)
                bits.append(f"cloth {result['off_mm'][s]} mm from its target"
                            + (f" ({before} mm before the hand left)" if before is not None else "")
                            + (", counted as not stayed" if s in result.get("missed", []) else ""))
            elif s in result.get("nothing_held", []):
                bits.append("too little cloth held to say where it ended")
            out.append(f"{'':15s}{stage}, {HAND[s]} hand: " + "; ".join(bits))
    return out


def main(folders):
    for folder in map(Path, folders):
        print(f"=== {folder}")
        for name in ("commit.txt", "extra_runs.txt"):
            if (folder / name).exists():
                print(f"{name}: " + " | ".join((folder / name).read_text().split("\n")).strip(" |"))
        runs = []
        for path in sorted(folder.rglob("*_trace.json")):
            t = json.loads(path.read_text())
            group = path.parent.name if path.parent != folder else "."
            runs.append((order(GARMENTS, t["garment"]), t["asset"], t["seed"], order(GROUPS, group), group, t))
        runs.sort(key=lambda x: x[:5])
        if not runs:
            print("no trace files here")
            continue
        print("\npassed / runs (LeHome's rule alone, and neat):")
        tally = {}
        for *_, group, t in runs:
            r = t["result"]
            a = tally.setdefault((group, t["garment"]), [0, 0, 0, 0])
            a[0] += 1
            a[1] += str(r["success"]) == "True"
            a[2] += str(r.get("rule_pass")) == "True"
            a[3] += str(r["success"]) == "True" and str(r.get("neat")) == "True"
        for (group, garment), (n, ok, rule, neat) in sorted(tally.items(), key=lambda x: (order(GROUPS, x[0][0]),
                                                                                         order(GARMENTS, x[0][1]))):
            print(f"  {group:13s} {garment:11s} {ok}/{n}  (rule alone {rule}/{n}, passed and neat {neat}/{n})")
        last = None
        for _, asset, seed, _, group, t in runs:
            if (t["garment"], asset, seed) != last:
                last = (t["garment"], asset, seed)
                print(f"\n--- {t['garment']} {asset} seed {seed} ({t['vertices']} vertices)")
            print(run_line(group, t))
            print("\n".join(fold_lines(t)))
        for name in ("earlier_recordings.txt", "recordings_check.txt"):
            if (folder / name).exists():
                print(f"\n--- {name}\n{(folder / name).read_text().rstrip()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
