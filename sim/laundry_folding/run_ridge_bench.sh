#!/bin/sh
# Ends of a folded strip for a hand that can't tip sideways (pitch arms): push the edge into a ridge first, or go straight down.
# usage: run_ridge_bench.sh FILES_DIR OUT [DEVICE]   FILES_DIR holds adult19_legs4_pitch_cut.npz and adult21_top_pitch_cut.npz
set -u
F=$1; OUT=$2; DEV=${3:-cuda:0}; HERE=$(dirname "$0")
mkdir -p "$OUT"
i=0
while read -r name cut garment fold end y; do
    for g in "0.04 0 0.07" "0.06 0 0.07" "0.08 0 0.07" "0 0.025 0.04" "0 0.025 0.07"; do
        set -- $g; i=$((i + 1))
        echo "$HERE/edge_bench.py $F/$cut --robot pitch_onepost --garment $garment --fold $fold --end $end --y $y --lean 0 --force 10 --size 0.16 0.10 --shove $1 --inset $2 --opening $3 --device $DEV --out $OUT/${name}_s$1_o$3 --friction 0.25 0.61 1.0 0.61"
    done
done <<X | xargs -P "${JOBS:-2}" -d '\n' -I{} sh -c '${PYTHON:-python} {} 2>&1 | grep "^{\|^ridge\|rror"' | tee -a "$OUT/results.txt"
waist adult19_legs4_pitch_cut.npz pant_long 6 right 0.43
hems adult19_legs4_pitch_cut.npz pant_long 5 left 0.29
shirt adult21_top_pitch_cut.npz top_short 3 right 0.47
X
