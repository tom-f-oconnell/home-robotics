#!/usr/bin/env bash
# Does it help if the fingertips hold the fold on the tray from before it tilts? Neat piles the size of a large T-shirt,
# trousers and a sweater, two streams at a time: with --hold at two frictions, and without at 0.25 and 0.35.
#   sim/clothes_storage/run_hold.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/hold_$(date +%m%d_%H%M)
mkdir -p "$out/with" "$out/without"
git rev-parse HEAD > "$out/commit.txt"
run() { # folder, then the bench's options
  for pile in 0.28,0.25 0.28,0.29 0.30,0.28; do
    python sim/clothes_storage/tray_bench.py pile --pile $pile --slope --device "$dev" --out "$out/$1" "${@:2}" 2>&1 | tee -a "$out/$1/log.txt" | grep -E --line-buffered '^recording|Error'
  done
}
run with --hold --friction 0.25,0.61,0.6 0.5,0.4,0.6 &
run without --friction 0.25,0.61,0.6 0.35,0.5,0.6 &
wait
echo "done: $(pwd)/$out (with/tray_bench.csv, without/tray_bench.csv)"
