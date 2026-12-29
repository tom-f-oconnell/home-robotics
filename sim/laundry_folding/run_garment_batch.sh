#!/bin/bash
# Run the garment comparison and pack the results into one file to send back.
#
#   sim/laundry_folding/run_garment_batch.sh [device]        (default cuda:0)
#
# 0. earlier recordings in fold_runs/ are checked for arm jumps, arm overlap and fingers
#    in the table (check_recording.py, a few seconds)
# 1. main: all four garments with the current defaults, seeds 0 to 2
# 2. for each garment that failed a main run, to tell why, its lowest failed seed again:
#      old_release  letting go as up to eb73eff: fingertips inside the top layer, loosen
#                   to 4 cm, lift 3 cm, then open wide
#      two_stage    (tops) loosen, lift 3 cm, then open wide, from the new height
#      no_unhook    (tops) a run in which a hand went back to free cloth, with that off
#      retry        (tops) allowed one more go at a fold that didn't stay
#      old_grab     (trousers) the old grab height, fingertips inside the table
# 3. old_all: the long top, seed 0, with the grab height and the height for letting go
#    as they were in 80e6424, so that the arm motion is the main difference from it
#
# On an RTX 3090 shared with another job: about 70 minutes for step 1, 8 for step 3, and
# up to 80 more for step 2 if both tops and both trousers fail. Steps run in the order
# 1, 2, 3, and if the script is interrupted (Ctrl-C) whatever finished is still packed.
#
# Recordings (.npz) stay on this machine. The packed file holds the results tables, the
# per-run trace files, the logs, a one-page summary (summary.txt, from summarise_batch.py)
# and four videos.
#
# For a quick check of the script itself on a machine without a GPU (not a fold test):
#   SEEDS=0-0 EXTRA="--vertices 500 --stop-after 1" sim/laundry_folding/run_garment_batch.sh cpu
set -u
dev=${1:-cuda:0}
py=${PYTHON:-python}
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-fold_runs/batch_$(date +%m%d_%H%M)}
seeds=${SEEDS:-0-2}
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
"$py" "$here/pick_extra_runs.py" "$out/main/fold_results.csv" < /dev/null > "$out/extra_runs.txt"
for want in old_release two_stage no_unhook retry old_grab; do
  while read -r name garment sds; do
    [ "$name" = "$want" ] || continue
    case $name in
      old_release) run old_release --garment "$garment" --seeds "$sds" --drop-clear=-0.003 --release two_stage ;;
      two_stage) run two_stage --garment "$garment" --seeds "$sds" --release two_stage ;;
      no_unhook) run no_unhook --garment "$garment" --seeds "$sds" --unhooks 0 ;;
      retry) run retry --garment "$garment" --seeds "$sds" --retries 1 ;;
      old_grab) run old_grab --garment "$garment" --seeds "$sds" --grab-height 0.004 ;;
    esac
  done < "$out/extra_runs.txt"
done

run old_all --garment top_long --seed 0 --grab-height 0.004 --drop-clear=-0.003

"$py" "$here/check_recording.py" "$out"/*/*.npz < /dev/null > "$out/recordings_check.txt" 2>&1

for f in main/top_long_0 main/top_short_0 main/pant_long_0 main/pant_short_0; do
  MUJOCO_GL=egl "$py" "$here/render_npz.py" "$out/$f.npz" --mp4 "$out/$f.mp4" < /dev/null || echo "could not render $f"
done
pack
