#!/usr/bin/env bash
# The tray with the cloth's faces kept out of the fingertips and the tray (without that they cut into the cloth and hold it too
# well). The fingertips hold the fold from before the tray tilts. How slick should the tray be? Neat piles the size of a large T-shirt
# (trays 0.2, 0.4 and 0.6, layers 0.25 and 0.5), then trousers and a sweater on the slickest, and the T-shirt without the hold.
#   sim/clothes_storage/run_hold_faces.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/hold_faces_$(date +%m%d_%H%M)
mkdir -p "$out/with" "$out/without"
git rev-parse HEAD > "$out/commit.txt"
run() { # folder, pile, then the bench's options
  python sim/clothes_storage/tray_bench.py pile --pile "$2" --slope --faces --device "$dev" --out "$out/$1" "${@:3}" 2>&1 | tee -a "$out/$1/log.txt" | grep -E --line-buffered '^recording|Error'
}
(run with 0.28,0.25 --hold --friction 0.25,0.61,0.2,0.6 0.25,0.61,0.4,0.6 0.25,0.61,0.6,0.6
 run without 0.28,0.25 --friction 0.25,0.61,0.6,0.6 0.5,0.4,0.6,0.6) &
(run with 0.28,0.25 --hold --friction 0.5,0.4,0.2,0.6 0.5,0.4,0.4,0.6 0.5,0.4,0.6,0.6
 for pile in 0.28,0.29 0.30,0.28; do run with $pile --hold --friction 0.25,0.61,0.2,0.6; done) &
wait
python sim/clothes_storage/tray_stab_check.py "$out/with" "$out/without" | tee "$out/stab.txt"
echo "done: $(pwd)/$out (with/tray_bench.csv, without/tray_bench.csv, stab.txt)"
