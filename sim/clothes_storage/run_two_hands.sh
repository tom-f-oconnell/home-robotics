#!/usr/bin/env bash
# Does a folded garment land flatter when two hands side by side hold it than when one does?
# Stock fingers, which "tall_onepost" and "pitch_onepost" share (there is no arm here).
#
#     sim/clothes_storage/run_two_hands.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/two_hands_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell "${cell:-0.005}" --robot tall_onepost --pick front --grip spine \
  --closed 0.006 --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
run --apart 0,0.10,0.14 --over 0.035,0.04 --tilt 0 --low 0.02
run --apart 0,0.10,0.14 --over 0.04 --tilt 45 --low 0.005
run --apart 0,0.14 --over 0.04 --tilt 0 --low 0.02 --width 0.25 --length 0.25
python sim/clothes_storage/carry_check.py "$out" 2>&1 | tee "$out/check.txt" | grep -E '^robot|Error'
echo "done: $(pwd)/$out (carry.csv, stabbed.csv, log.txt)"
