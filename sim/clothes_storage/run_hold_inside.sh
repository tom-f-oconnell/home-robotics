#!/usr/bin/env bash
# Slick tray (0.2) and the fingertips holding the fold: does it also work when they hold nearer the middle of the fold, where the
# robots reach better? 3 to 13 cm from the tray's far end, three sizes, slippery layers; then the T-shirt with ordinary layers. Three streams.
#   sim/clothes_storage/run_hold_inside.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/hold_inside_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
run() { # pile, friction, distances
  python sim/clothes_storage/tray_bench.py pile --pile "$1" --slope --hold --faces --device "$dev" --out "$out" --friction "$2" --inside "$3" 2>&1 | tee -a "$out/log_$1.txt" | grep -E --line-buffered '^recording|Error'
}
(run 0.28,0.25 0.25,0.61,0.2,0.6 0.06,0.09,0.13; run 0.28,0.25 0.5,0.4,0.2,0.6 0.06,0.13) &
run 0.28,0.29 0.25,0.61,0.2,0.6 0.03,0.06,0.09,0.13 &
run 0.30,0.28 0.25,0.61,0.2,0.6 0.06,0.09,0.13 &
wait
python sim/clothes_storage/tray_stab_check.py "$out" | tee "$out/stab.txt"
echo "done: $(pwd)/$out (tray_bench.csv, stab.txt)"
