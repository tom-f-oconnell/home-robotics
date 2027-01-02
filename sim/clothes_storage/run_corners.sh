#!/usr/bin/env bash
# Does a fold of a large man's clothes stay neat when two hands hold it near two corners of one side?
# Against one hand and two hands 14 cm apart. The cloth's faces are kept out of the fingers (--faces).
# Stock fingers, no arms. The fingers start round the edge (--ready), so this says nothing about getting hold of it.
#
#     sim/clothes_storage/run_corners.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/corners_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell "${cell:-0.007}" --robot tall_onepost --pick front \
  --closed 0.006 --over 0.04 --tilt 0 --low 0.02 --faces --ready --pad-backing 0 --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
# The stiffer cloth (carry_bench.py's defaults since 2027-01-01) takes about twice as long. `CASES=main`: only the cases that decide whether two hands are needed
if [ "${CASES:-all}" = main ]; then
  run --width 0.28 --length 0.25 --grip spine --apart 0,0.24
  run --width 0.28 --length 0.25 --grip open --apart 0.24
  run --width 0.30 --length 0.28 --grip spine --apart 0.26
  run --width 0.28 --length 0.29 --grip spine --apart 0.24
  echo "done: $(pwd)/$out (carry.csv, log.txt)"
  exit
fi
# T-shirt by either side, then sweater and trousers sizes (width x length)
run --width 0.28 --length 0.25 --grip spine,open --apart 0,0.14,0.24
run --width 0.30 --length 0.28 --grip spine,open --apart 0.26
run --width 0.28 --length 0.29 --grip spine,open --apart 0.24
# grippier cloth
run --width 0.28 --length 0.25 --grip spine,open --apart 0.24 --friction 0.5,0.4,0.61
echo "done: $(pwd)/$out (carry.csv, log.txt)"
