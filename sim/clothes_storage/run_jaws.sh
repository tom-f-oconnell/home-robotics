#!/usr/bin/env bash
# One hand with 12 cm wide jaws (gripper "clothes_jaws", hypothetical) against one stock hand: does the
# garment land flat, does the larger one hold? "tall_onepost" and "pitch_onepost" share the hand; there is no arm here.
#
#     sim/clothes_storage/run_jaws.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/jaws_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
jaws=tall_onepost+clothes_jaws
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell "${cell:-0.005}" --pick front --grip spine \
  --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
run --robot $jaws --over 0.035,0.04 --closed 0.006,0.009 --tilt 0 --low 0.02
run --robot $jaws --over 0.04 --closed 0.006 --tilt 45 --low 0.005
run --robot $jaws --over 0.04 --closed 0.006 --tilt 0 --low 0.02 --width 0.25 --length 0.25
run --robot $jaws,tall_onepost --over 0.04 --closed 0.006 --tilt 0 --low 0.02 --width 0.12 --length 0.12
python sim/clothes_storage/carry_check.py "$out" 2>&1 | tee "$out/check.txt" | grep -E '^robot|Error'
echo "done: $(pwd)/$out (carry.csv, stabbed.csv, log.txt)"
