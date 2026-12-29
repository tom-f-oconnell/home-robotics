#!/usr/bin/env bash
# Can one hand pick up a folded garment, carry it, lay it down and let go? Level grip on the folded
# edge, which sticks out over the table; the fingertips stay in front of the table. Stock fingers
# ("tall_onepost"; "pitch_onepost" has the same hand, there is no arm here) and wide flat pads ("tall").
#
#     sim/clothes_storage/run_release.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/release_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell "${cell:-0.005}" --robot tall_onepost,tall --pick front --grip spine \
  --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
run --over "${over:-0.035,0.04,0.045}" --closed "${closed:-0.006,0.009,0.012}" --tilt 0 --low 0.02
run --over 0.04 --closed 0.006 --tilt 45 --low 0.005,0.02 --no-sway
run --over 0.04 --closed 0.006 --tilt 0 --low 0.02 --opened 0.015 --no-sway
python sim/clothes_storage/carry_check.py "$out" 2>&1 | tee "$out/check.txt" | grep -E '^robot|Error'
echo "done: $(pwd)/$out (carry.csv, stabbed.csv, log.txt)"
