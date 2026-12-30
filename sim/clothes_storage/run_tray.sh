#!/usr/bin/env bash
# Does the fold of a whole garment arrive neat when it's carried on a thin tray and the tray is drawn out from under it
# in the drawer? Starts from the last cloth frame of recordings of fold_garment.py.
#
#     sim/clothes_storage/run_tray.sh cuda:0 RUN_DIR/tall_onepost/*.npz RUN_DIR/pitch_onepost/*.npz
#
# Long trousers have their folded edge on the right, long tops and short trousers in front; short tops are skipped.
set -u
cd "$(dirname "$0")/../.."
dev=$1; shift
top=carry_runs/tray_$(date +%m%d_%H%M)
mkdir -p "$top"
git rev-parse HEAD > "$top/commit.txt"
for f in "$@"; do
  case "$(basename "$f")" in *pant_long*) edge=right ;; *top_short*) continue ;; *) edge=near ;; esac
  python sim/clothes_storage/tray_bench.py "$f" --edge $edge --slope --friction 0.25,0.61,0.6 0.5,0.4,0.6 \
    --device "$dev" --out "$top" 2>&1 | tee -a "$top/log.txt" | grep -E --line-buffered '^recording|Error'
done
echo "done: $(pwd)/$top (tray_bench.csv, log.txt)"
