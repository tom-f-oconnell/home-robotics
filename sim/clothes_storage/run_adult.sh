#!/usr/bin/env bash
# Folds the size of a grown man's clothes (dresser.TYPES), as neat four-layer piles: do they stay neat when drawn off the tray, and
# when one hand grips the folded edge, with the 12 cm jaws and with the stock fingers? "tall_onepost" and "pitch_onepost" share the hand; no arm here.
#
#     sim/clothes_storage/run_adult.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/adult_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
for pile in 0.28,0.25 0.28,0.29 0.30,0.28; do  # T-shirt, trousers, sweater
  python sim/clothes_storage/tray_bench.py pile --pile $pile --slope --friction 0.25,0.61,0.6 0.5,0.4,0.6 \
    --device "$dev" --out "$out" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^recording|Error'
done
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell 0.005 --pick front --grip spine --over 0.04 --closed 0.006 --tilt 0 --low 0.02 \
  --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
jaws=tall_onepost+clothes_jaws
run --robot $jaws,tall_onepost --width 0.28 --length 0.25
run --robot $jaws,tall_onepost --width 0.28 --length 0.125  # a T-shirt folded once more, to stand on its edge
run --robot $jaws --width 0.30 --length 0.14
run --robot $jaws --width 0.30 --length 0.28
python sim/clothes_storage/carry_check.py "$out" 2>&1 | tee "$out/check.txt" | grep -E '^robot|Error'
echo "done: $(pwd)/$out (tray_bench.csv, carry.csv, stabbed.csv, log.txt)"
