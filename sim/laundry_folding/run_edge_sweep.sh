#!/bin/bash
# Which grab takes the loose edge of a settled garment, now that the fingers stop when the cloth pushes back? 24 cases of edge_bench.py.
#
#   sim/laundry_folding/run_edge_sweep.sh CUT.npz OUT [device]     (CUT.npz: adult13_leg_tall_cut.npz, trousers Seen_8)
cut=$1 out=$2 dev=${3:-cuda:0}
py=${PYTHON:-python} here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for y in 0.276 -0.276; do
  for mu in 0.5 0.25; do
    for how in "--lean 30 --force 2" "--lean 30 --force 5" "--lean 0 --force 2" "--lean 0 --force 5" "--lean 0 --force 5 --inset 0.015" "--lean 0 --force 5 --press 3"; do
      "$py" "$here/edge_bench.py" "$cut" --y $y --friction $mu 0.4 1.0 0.4 $how --device "$dev" --out "$out/mu$mu${how// /_}" | grep '^{' | tee -a "$out/results.jsonl"
    done
  done
done
