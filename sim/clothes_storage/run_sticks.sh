#!/usr/bin/env bash
# Does cloth come along when the hand lets go of it? Wide flat pads ("tall") against the stock
# fingers ("tall_onepost"; "pitch_onepost" has the same hand, and there is no arm here).
#
#     sim/clothes_storage/run_sticks.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/sticks_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
python sim/clothes_storage/carry_bench.py --sticks --device "$dev" --cell "${2:-0.005}" --out "$out" \
  --robot tall,tall_onepost --closed 0.006,0.009,0.012 --opened 0.015,0.03 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'
echo "done: $(pwd)/$out (sticks.csv, log.txt)"
