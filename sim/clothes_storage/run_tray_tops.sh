#!/usr/bin/env bash
# Long tops with grippy cloth folded under at the part that hangs past the tray (docs/runs/tray_1230). It doesn't help to draw
# that part flat while setting the tray down, but letting less of it hang over does (docs/runs/tray_tops_1230).
#
#     sim/clothes_storage/run_tray_tops.sh cuda:0 RUN_DIR/*/top_long*.npz
set -u
cd "$(dirname "$0")/../.."
dev=$1; shift
top=carry_runs/tray_tops_$(date +%m%d_%H%M)
mkdir -p "$top"
git rev-parse HEAD > "$top/commit.txt"
for f in "$@"; do
  for how in "--beyond 0.035,0.015 --sweep" "--beyond 0.015"; do
    python sim/clothes_storage/tray_bench.py "$f" --edge near --slope --friction 0.5,0.4,0.6 $how \
      --device "$dev" --out "$top" 2>&1 | tee -a "$top/log.txt" | grep -E --line-buffered '^recording|Error'
  done
done
echo "done: $(pwd)/$top (tray_bench.csv, log.txt)"
