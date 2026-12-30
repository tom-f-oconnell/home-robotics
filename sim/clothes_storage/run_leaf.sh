#!/usr/bin/env bash
# Does a finished fold stay neat, with an edge sticking out, when the table's front leaf swings down under it, or when
# a slippery plate is drawn out from under it? Finer cloth than the CPU runs in README.md. 7 cases.
#
#     sim/clothes_storage/run_leaf.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
top=carry_runs/leaf_$(date +%m%d_%H%M)
mkdir -p "$top"
git rev-parse HEAD > "$top/commit.txt"
run() { python sim/clothes_storage/plate_bench.py --device "$dev" --cell "${cell:-0.005}" --over 0.04 --tilt 0 --out "$top" "$@" 2>&1 | tee -a "$top/log.txt" | grep -E --line-buffered '^size_cm|Error'; }
for size in "0.20 0.22" "0.25 0.25"; do
  set -- $size
  run --leaf 0.26 --width "$1" --length "$2" --friction 0.25,0.61,0.61 0.5,0.4,0.6
done
run --leaf 0.26 --width 0.12 --length 0.12 --friction 0.5,0.4,0.6
run --press 0.03 --friction 0.25,0.61,0.2 0.5,0.4,0.4
echo "done: $(pwd)/$top (log.txt, plate_over.csv)"
