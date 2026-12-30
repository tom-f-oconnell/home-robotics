#!/bin/bash
# Do the folding routines carry over to garments they weren't tuned on, on both designs?
#
#   sim/laundry_folding/run_garment_types.sh [device]        (default cuda:0)
#
# Every distinct garment LeHome released (garments.ASSETS: 11 long tops, 5 short tops, 12
# long and 5 short trousers), one starting position each, first with the taller-lift robot,
# then with the pitch-arm one (both with the left arm on a 45 cm post). The first garment of each kind is the one everything was
# tuned on. Estimated at about 2 hours per design on a shared RTX 3090. If it is interrupted
# (Ctrl-C) whatever finished is still packed.
#
# ROBOTS="tall_onepost pitch_onepost" SEED=0 KINDS="..." ASSETS=all EXTRA="..." change what is run.
# SCRIPT=adult_fold.py KINDS="top_short pant_long pant_short" for clothes of a grown person's size.
set -u
dev=${1:-cuda:0}
py=${PYTHON:-python}
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-fold_runs/types_$(date +%m%d_%H%M)}
mkdir -p "$out"
git -C "$here" rev-parse --short HEAD > "$out/commit.txt" 2>/dev/null

pack() {
  for r in ${ROBOTS:-tall_onepost pitch_onepost}; do
    for k in ${KINDS:-top_long pant_long pant_short top_short}; do
      f=$(ls "$out/$r/$k"_*_"${SEED:-0}.npz" 2>/dev/null | tail -1)   # one garment it wasn't tuned on
      [ -n "$f" ] && { MUJOCO_GL=egl "$py" "$here/render_npz.py" "$f" --robot "$r" --mp4 "${f%.npz}.mp4" < /dev/null || echo "could not render $f"; }
    done
  done
  "$py" "$here/summarise_batch.py" "$out" < /dev/null > "$out/summary.txt" 2>&1
  sed -n '/^passed/,/^$/p' "$out/summary.txt"
  tar czf "$out.tar.gz" --exclude='*.npz' -C "$(dirname "$out")" "$(basename "$out")"
  echo "Please send back: $out.tar.gz"
}
trap 'pack; exit 1' INT TERM

for r in ${ROBOTS:-tall_onepost pitch_onepost}; do
  for k in ${KINDS:-top_long pant_long pant_short top_short}; do
    # shellcheck disable=SC2086
    "$py" "$here/${SCRIPT:-fold_garment.py}" --robot "$r" --garment "$k" --assets "${ASSETS:-all}" --seed "${SEED:-0}" \
      --device "$dev" --out "$out/$r" ${EXTRA:-} < /dev/null 2>&1 | tee -a "$out/$r.log"
  done
done
pack
