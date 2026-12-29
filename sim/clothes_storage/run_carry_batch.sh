#!/usr/bin/env bash
# Can one hand pick up, carry and lay down a finished fold? The whole comparison on a GPU:
#
#     sim/clothes_storage/run_carry_batch.sh cuda:0
#
# Fingers of both robot designs, ways of taking hold, and which edge. Writes one file to send
# back: carry_runs/carry_<date>.tar.gz (results table, log, recordings). Uses the same Python
# environment as sim/laundry_folding.
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
cell=${2:-0.005}
name=carry_$(date +%m%d_%H%M)
out=carry_runs/$name
mkdir -p "$out"
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell "$cell" --tilt 0 --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
git rev-parse HEAD > "$out/commit.txt"
run --robot tall,pitch --pick 30 --inset 0.02,0.03,0.035 --closed 0.008,0.012 --grip spine
run --robot tall,pitch --pick 0 --inset 0.03 --closed 0.008 --grip spine,open
run --robot tall --pick 30 --inset 0.03 --closed 0.008 --grip open
run --robot tall,pitch --pick front --over 0.03,0.04 --closed 0.012 --grip spine
tar -czf "carry_runs/$name.tar.gz" -C carry_runs "$name"
echo "send back: $(pwd)/carry_runs/$name.tar.gz"
