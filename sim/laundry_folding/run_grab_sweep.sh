#!/bin/bash
# Which grab folds the edge of two layers of cloth over, once the fingers can't go through the cloth?
#
#   sim/laundry_folding/run_grab_sweep.sh down|lean|lean_slippery OUT [device] [robot]
#
# grasp_bench.py with --faces, one floating hand. "down": hand straight down, 24 cases. "lean": hand tipped so that one finger goes in
# under the edge, 48 cases; "lean_slippery": the same with friction 0.25 between layers. Results: OUT/bench.csv
which=$1 out=$2 dev=${3:-cuda:0} robot=${4:-tall_onepost}
py=${PYTHON:-python} here=$(cd "$(dirname "$0")" && pwd)
bench() { "$py" "$here/grasp_bench.py" --robot "$robot" --device "$dev" --faces --out "$out" "$@"; }
case $which in
  down)
    for r in 0.1 0.3; do
      bench --friction 0.5,0.4,1.0,0.4 --radius $r --yaw 0,90 --inset 0.012 --grab-height 0.001,0.002 --closed 0.0025,0.004,0.006
    done ;;
  lean|lean_slippery)
    mu=0.5; [ "$which" = lean_slippery ] && mu=0.25
    for over in -45 0; do
      bench --friction $mu,0.4,1.0,0.4 --radius 0.1 --yaw 90 --lean 30,45,60 --lean-drop $over --inset 0.015,0.025 \
        --closed 0.0025,0.0035 --drop-clear 0.004,0.012
    done ;;
  *) echo "down, lean or lean_slippery"; exit 1 ;;
esac
