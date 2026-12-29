#!/bin/bash
# Run the garment comparison and pack the results into one file to send back.
#
#   sim/laundry_folding/run_garment_batch.sh [device]        (default cuda:0)
#
# 0. earlier recordings in fold_runs/ are checked for arm jumps, arm overlap and fingers
#    in the table (check_recording.py, a few seconds)
# 1. main: all four garments with the current defaults, seeds 0 to 2
# 2. for each top that failed a main run, to tell why:
#      release_high   seeds 0 and 1 with the other way of letting go
#      no_unhook      one run in which a hand went back to free cloth, with that switched off
#      retry          one failed run again, allowed one more go at a fold that didn't stay
# 3. old_grab: the old grab height (fingertips inside the table, as in every run before
#    2026-12-29) on the long trousers and the long top; old_grab_low: the long top with
#    the old grab height and the old release, so only the arm motion differs from 80e6424
#
# On an RTX 3090 shared with another job: about 70 minutes for step 1, and up to two and
# three quarter hours in all if both tops fail. Steps run in that order, and if the
# script is interrupted (Ctrl-C) whatever finished is still packed.
#
# Recordings (.npz) stay on this machine. The packed file holds the results tables, the
# per-run trace files, the logs, a one-page summary (summary.txt, from summarise_batch.py)
# and four videos.
#
# For a quick check of the script itself on a machine without a GPU (not a fold test):
#   SEEDS=0-0 ALT_SEEDS=0-0 EXTRA="--vertices 500 --stop-after 1" sim/laundry_folding/run_garment_batch.sh cpu
set -u
dev=${1:-cuda:0}
py=${PYTHON:-python}
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-fold_runs/batch_$(date +%m%d_%H%M)}
seeds=${SEEDS:-0-2}
alt=${ALT_SEEDS:-0-1}
mkdir -p "$out"
git -C "$here" rev-parse --short HEAD > "$out/commit.txt" 2>/dev/null

pack() {
  # one page on every run and fold, from the trace files; its tally is shown here
  "$py" "$here/summarise_batch.py" "$out" < /dev/null > "$out/summary.txt" 2>&1
  echo
  sed -n '/^passed/,/^$/p' "$out/summary.txt"
  tar czf "$out.tar.gz" --exclude='*.npz' -C "$(dirname "$out")" "$(basename "$out")"
  echo
  echo "Please send back: $out.tar.gz"
}
trap 'pack; exit 1' INT TERM

run() {
  name=$1
  shift
  echo "== $name: $*"
  # shellcheck disable=SC2086
  "$py" "$here/fold_garment.py" --device "$dev" --out "$out/$name" "$@" ${EXTRA:-} < /dev/null 2>&1 | tee -a "$out/$name.log"
}

if ls fold_runs/*.npz > /dev/null 2>&1; then
  echo "== earlier recordings under today's checks"
  "$py" "$here/check_recording.py" fold_runs/*.npz < /dev/null 2>&1 | tee "$out/earlier_recordings.txt"
fi

for garment in top_long top_short pant_long pant_short; do
  run main --garment $garment --seeds "$seeds"
done

# Which extra runs the main results call for: "<name> <garment> <seeds>" per line.
"$py" - "$out/main/fold_results.csv" "$alt" > "$out/extra_runs.txt" <<'EOF'
import csv
import sys

try:
    rows = list(csv.DictReader(open(sys.argv[1])))
except OSError:
    rows = []
for garment in ("top_long", "top_short"):
    mine = [r for r in rows if r.get("garment") == garment]
    failed = sorted(int(r["seed"]) for r in mine if r.get("success") != "True")
    hooked = sorted(int(r["seed"]) for r in mine if float(r.get("shake_offs") or 0) > 0)
    if not failed:
        continue
    print("release_high", garment, sys.argv[2])
    if hooked:
        seed = next((s for s in hooked if s in failed), hooked[0])
        print("no_unhook", garment, f"{seed}-{seed}")
    print("retry", garment, f"{failed[0]}-{failed[0]}")
EOF
for want in release_high no_unhook retry; do
  while read -r name garment sds; do
    [ "$name" = "$want" ] || continue
    case $name in
      release_high) run release_high --garment "$garment" --seeds "$sds" --release high ;;
      no_unhook) run no_unhook --garment "$garment" --seeds "$sds" --unhooks 0 ;;
      retry) run retry --garment "$garment" --seeds "$sds" --retries 1 ;;
    esac
  done < "$out/extra_runs.txt"
done

run old_grab --garment pant_long --seeds "$alt" --grab-height 0.004
run old_grab --garment top_long --seed 0 --grab-height 0.004
run old_grab_low --garment top_long --seed 0 --grab-height 0.004 --release low

"$py" "$here/check_recording.py" "$out"/*/*.npz < /dev/null > "$out/recordings_check.txt" 2>&1

for f in main/top_long_0 main/top_short_0 main/pant_long_0 main/pant_short_0; do
  MUJOCO_GL=egl "$py" "$here/render_npz.py" "$out/$f.npz" --mp4 "$out/$f.mp4" < /dev/null || echo "could not render $f"
done
pack
