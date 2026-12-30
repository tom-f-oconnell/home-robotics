#!/usr/bin/env bash
# Does the fold of a whole garment survive when the shelf it lies on is pushed in under the table top, until 3.5 cm of its
# edge stick out (less if it lies askew)? Starts from the last cloth frame of recordings of fold_garment.py; choose folds that passed.
#
#     sim/clothes_storage/run_shelf.sh cuda:0 RUN_DIR/tall_onepost/*.npz RUN_DIR/pitch_onepost/*.npz
#
# Long trousers have their folded edge on the right, long tops and short trousers in front; short tops are skipped.
# Each at three frictions, the edge starting 7 cm in front of the table top.
set -u
cd "$(dirname "$0")/../.."
dev=$1; shift
top=carry_runs/shelf_$(date +%m%d_%H%M)
mkdir -p "$top"
git rev-parse HEAD > "$top/commit.txt"
for f in "$@"; do
  case "$(basename "$f")" in *pant_long*) edge=right ;; *top_short*) continue ;; *) edge=near ;; esac
  python sim/clothes_storage/shelf_bench.py "$f" --edge $edge --shelf 0.035 --over 0.07 --friction 0.25,0.61,0.3 0.5,0.4,0.3 0.5,0.4,0.4 \
    --device "$dev" --out "$top" 2>&1 | tee -a "$top/log.txt" | grep -E --line-buffered '^recording|Error'
done
echo "done: $(pwd)/$top (shelf_bench.csv, log.txt)"
