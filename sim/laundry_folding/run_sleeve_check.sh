#!/bin/bash
# Do the fingers take and keep a loose edge with 5 N, or better with 10? 10 cases of edge_bench.py: the T-shirt's sleeve in three places,
# hand tipped, and the trousers' edge in two, hand straight down.
#
#   sim/laundry_folding/run_sleeve_check.sh TOP_CUT.npz LEG_CUT.npz OUT [device]     (adult13_top_tall_cut.npz, adult13_leg_tall_cut.npz)
top=$1 leg=$2 out=$3 dev=${4:-cuda:0}
py=${PYTHON:-python} here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for force in 10 5; do
  for y in 0.264 0.284 0.304; do
    "$py" "$here/edge_bench.py" "$top" --garment top_short --y $y --friction 0.25 0.61 1.0 0.61 --lean 30 --hard 4 --force $force --device "$dev" --out "$out" | grep '^{' | tee -a "$out/results.jsonl"
  done
  for y in 0.276 -0.276; do
    "$py" "$here/edge_bench.py" "$leg" --y $y --friction 0.25 0.61 1.0 0.61 --lean 0 --hard 4 --force $force --device "$dev" --out "$out" | grep '^{' | tee -a "$out/results.jsonl"
  done
done
