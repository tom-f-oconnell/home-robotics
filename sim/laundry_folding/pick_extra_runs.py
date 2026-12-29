"""Which comparison runs a batch's main results call for (used by run_garment_batch.sh).

    python sim/laundry_folding/pick_extra_runs.py fold_runs/batch_1229_0930/main/fold_results.csv

Prints one "<name> <garment> <seeds>" line per run. For each garment with a failed main
run, its lowest failed seed again with one part of the method changed:
  old_release  letting go as up to eb73eff: fingertips inside the top layer, loosen to
               4 cm, lift 3 cm, open wide (--drop-clear=-0.003 --release two_stage)
  two_stage    tops: loosen, lift 3 cm, open wide, but from the new height
  no_unhook    tops: a run in which a hand went back to free cloth, with that switched off
  retry        tops: allowed one more go at a fold that didn't stay
  old_grab     trousers: the old grab height (fingertips inside the table)
Nothing is printed for a garment that passed every main run, or if the table is missing.
"""
import csv
import sys


def main(path):
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        rows = []
    for garment in ("top_long", "top_short", "pant_long", "pant_short"):
        mine = [r for r in rows if r.get("garment") == garment]
        failed = sorted(int(r["seed"]) for r in mine if r.get("success") != "True")
        if not failed:
            continue
        seed = failed[0]
        print("old_release", garment, f"{seed}-{seed}")
        if garment.startswith("top"):
            print("two_stage", garment, f"{seed}-{seed}")
            hooked = sorted(int(r["seed"]) for r in mine if float(r.get("shake_offs") or 0) > 0)
            if hooked:
                again = next((s for s in hooked if s in failed), hooked[0])
                print("no_unhook", garment, f"{again}-{again}")
            print("retry", garment, f"{seed}-{seed}")
        else:
            print("old_grab", garment, f"{seed}-{seed}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
