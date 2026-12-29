#!/bin/bash
# Which way should the fingers open: along the cloth's edge (0, what every fold does now), at
# 45 degrees, or across it (90)? The grasp bench preferred 45 and 90 on a 1 cm mesh
# but not on a 5 mm one (README); this folds whole garments each way.
#
#   sim/laundry_folding/run_grasp_angles.sh [device]        (default cuda:0)
#
# Two long tops and two short trousers, three angles, both robot designs: 24 runs. Estimated
# at an hour and a quarter on a shared RTX 3090. Ctrl-C still packs whatever finished.
#
# ROBOTS="tall_onepost pitch_onepost" ANGLES="0 45 90" KINDS="top_long pant_short"
# ASSETS=Seen_0,Unseen_0 EXTRA="..." change what is run.
set -u
dev=${1:-cuda:0}
py=${PYTHON:-python}
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-fold_runs/angles_$(date +%m%d_%H%M)}
mkdir -p "$out"
git -C "$here" rev-parse --short HEAD > "$out/commit.txt" 2>/dev/null

pack() {
  for f in "$out"/*/*_Seen_0_0.npz; do   # videos of the garments everything was tuned on
    r=$(basename "$(dirname "$f")"); r=${r%_open*}
    [ -f "$f" ] && { MUJOCO_GL=egl "$py" "$here/render_npz.py" "$f" --robot "$r" --mp4 "${f%.npz}.mp4" < /dev/null || echo "could not render $f"; }
  done
  "$py" "$here/summarise_batch.py" "$out" < /dev/null > "$out/summary.txt" 2>&1
  sed -n '/^passed/,/^$/p' "$out/summary.txt"
  tar czf "$out.tar.gz" --exclude='*.npz' -C "$(dirname "$out")" "$(basename "$out")"
  echo "Please send back: $out.tar.gz"
}
trap 'pack; exit 1' INT TERM

for r in ${ROBOTS:-tall_onepost pitch_onepost}; do
  for k in ${KINDS:-top_long pant_short}; do
    for a in ${ANGLES:-0 45 90}; do
      # shellcheck disable=SC2086
      "$py" "$here/fold_garment.py" --robot "$r" --garment "$k" --assets "${ASSETS:-Seen_0,Unseen_0}" \
        --opening "$a" --device "$dev" --out "$out/${r}_open$a" ${EXTRA:-} < /dev/null 2>&1 | tee -a "$out/$r.log"
    done
  done
done
pack
