#!/bin/bash
# Do the fingers keep the T-shirt's sleeve now that they wait for the cloth to settle (fold_garment.STEADY, press_on)? 6 cases of edge_bench.py.
#
#   sim/laundry_folding/run_sleeve_check.sh TOP_CUT.npz OUT [device]     (adult13_top_tall_cut.npz; about 2 minutes a case)
top=$1 out=$2 dev=${3:-cuda:0}
py=${PYTHON:-python} here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for y in 0.264 0.284 0.304; do
  for force in 5 2; do
    "$py" "$here/edge_bench.py" "$top" --garment top_short --y $y --friction 0.25 0.61 1.0 0.61 --lean 30 --hard 4 --force $force --device "$dev" --out "$out/f$force" | grep '^{' | tee -a "$out/results.jsonl"
  done
done
