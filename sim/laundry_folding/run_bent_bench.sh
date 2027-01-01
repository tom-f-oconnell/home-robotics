#!/bin/sh
# Ends of a folded strip for a hand that can't tip sideways (pitch arms): other fingertips on an upright hand.
#   bent    both fingers bent by 30 degrees in the plane they open in, so that the lower one slides in under the edge
# usage: run_bent_bench.sh FILES_DIR OUT [DEVICE]   FILES_DIR holds adult19_legs4_pitch_cut.npz and adult21_top_pitch_cut.npz
set -u
F=$1; OUT=$2; DEV=${3:-cuda:0}; HERE=$(dirname "$0")
mkdir -p "$OUT"
for g in "bent --lean 30 --bent" "tipped --lean 30"; do
    while read -r name cut garment fold end y; do
        echo "$HERE/edge_bench.py $F/$cut --robot pitch_onepost --garment $garment --fold $fold --end $end --y $y --hard 4 --force 10 --size 0.16 0.10 ${g#* } --device $DEV --out $OUT/${name}_${g%% *} --friction 0.25 0.61 1.0 0.61"
    done <<X
waist adult19_legs4_pitch_cut.npz pant_long 6 right 0.43
hems adult19_legs4_pitch_cut.npz pant_long 5 left 0.29
shirt adult21_top_pitch_cut.npz top_short 3 right 0.47
X
done | xargs -P "${JOBS:-2}" -d '\n' -I{} sh -c '${PYTHON:-python} {} 2>&1 | grep "^{\|^ridge\|rror"' | tee -a "$OUT/results.txt"
