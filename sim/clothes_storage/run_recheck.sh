#!/usr/bin/env bash
# Short recheck of the tray and of one hand with the corrected cloth setting (layers of a fold touch each other), on a
# neat pile the size of a folded large T-shirt. Four cases, two at a time.
#   sim/clothes_storage/run_recheck.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/recheck_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
keep() { tee "$out/log_$1.txt" | grep -E --line-buffered '^recording|^robot|Error'; }
python sim/clothes_storage/tray_bench.py pile --pile 0.28,0.25 --slope --friction 0.25,0.61,0.6 0.5,0.4,0.6 --device "$dev" --out "$out" 2>&1 | keep tray &
python sim/clothes_storage/carry_bench.py --device "$dev" --cell 0.005 --pick front --grip spine --over 0.04 --closed 0.006 --tilt 0 --low 0.02 \
  --robot tall_onepost+clothes_jaws,tall_onepost --width 0.28 --length 0.25 --out "$out" 2>&1 | keep hand &
wait
python sim/clothes_storage/carry_check.py "$out" 2>&1 | tee "$out/check.txt" | grep -E '^robot|Error'
echo "done: $(pwd)/$out (tray_bench.csv, carry.csv, stabbed.csv, log_*.txt)"
