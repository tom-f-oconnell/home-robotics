#!/bin/bash
# Short top: does carrying the hem with two hands (one at each corner) fix the last fold?
#
#   sim/laundry_folding/run_short_top_hem.sh <batch folder> [device]     (default cuda:0)
#
# hem_only: the last fold alone, started from the batch's recordings of seeds 0 to 2 (they
#           stay on the machine that ran run_garment_batch.sh), about 90 s each on a 3090
# full:     the whole fold with the current defaults, seeds 0 to 2, about 4 minutes each
# Packs tables, traces, logs, a summary and videos into one file to send back.
set -u
batch=${1:?give the batch folder, e.g. fold_runs/batch_1229_0443}
dev=${2:-cuda:0}
py=${PYTHON:-python}
at=${AT:-24.3}            # when the last fold starts in those recordings, s
path=${SIDE_PATH:-over}   # the side folds' path in those recordings (needed to replay them)
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-fold_runs/short_top_$(date +%m%d_%H%M)}
mkdir -p "$out"
git -C "$here" rev-parse --short HEAD > "$out/commit.txt" 2>/dev/null
for s in ${SEEDS:-0 1 2}; do
  # shellcheck disable=SC2086
  "$py" "$here/fold_garment.py" --garment top_short --seed "$s" --device "$dev" --out "$out/hem_only" \
    --resume "$batch/main/top_short_$s.npz" --at "$at" --side-path "$path" ${EXTRA:-} 2>&1 | tee -a "$out/hem_only.log"
done
for s in ${SEEDS:-0 1 2}; do
  # shellcheck disable=SC2086
  "$py" "$here/fold_garment.py" --garment top_short --seed "$s" --device "$dev" --out "$out/full" ${EXTRA:-} 2>&1 | tee -a "$out/full.log"
done
for f in "$out"/*/*.npz; do
  MUJOCO_GL=egl "$py" "$here/render_npz.py" "$f" --mp4 "${f%.npz}.mp4" || echo "could not render $f"
done
"$py" "$here/summarise_batch.py" "$out" > "$out/summary.txt" 2>&1
grep "^==" "$out"/*.log | cut -c1-400
tar czf "$out.tar.gz" --exclude='*.npz' -C "$(dirname "$out")" "$(basename "$out")"
echo
echo "Please send back: $out.tar.gz"
