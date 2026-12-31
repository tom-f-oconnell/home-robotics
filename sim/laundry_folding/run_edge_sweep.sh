#!/bin/bash
# Which grab takes the loose edge of a settled garment, now that the fingers press on while they carry? 32 cases of edge_bench.py.
#
#   sim/laundry_folding/run_edge_sweep.sh LEG_CUT.npz TOP_CUT.npz OUT [device]     (adult13_leg_tall_cut.npz, adult13_top_tall_cut.npz)
#
# Two places on the trousers' edge and the T-shirt's sleeve at 0.25 between layers, one of the trousers' again at 0.5.
leg=$1 top=$2 out=$3 dev=${4:-cuda:0}
py=${PYTHON:-python} here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for where in "$leg --y 0.276" "$leg --y -0.276" "$top --garment top_short --y 0.284" "$leg --y -0.276 --friction 0.5 0.4 1.0 0.4"; do
  for hand in "--lean 30" "--lean 0"; do
    for how in "--force 2 --hard 1" "--force 5 --hard 1" "--force 2 --hard 4" "--force 5 --hard 4"; do
      n=$((n + 1))
      "$py" "$here/edge_bench.py" ${where%% *} --friction 0.25 0.61 1.0 0.61 ${where#* } $hand $how --device "$dev" --out "$out/$n" | grep '^{' | tee -a "$out/results.jsonl"
    done
  done
done
