#!/usr/bin/env bash
# Is the one grip that kept a fold together repeatable? A level hand on the folded edge, varying
# how far it sticks out, how far the fingers close and the speed, with the wide flat pads ("tall")
# and the stock gripper ("tall_onepost"; "pitch_onepost" has the same one, and there is no arm here).
#
#     sim/clothes_storage/run_carry_front.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
cell=${2:-0.005}
out=carry_runs/front_$(date +%m%d_%H%M)
mkdir -p "$out"
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell "$cell" --tilt 0 --pick front --grip spine --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
git rev-parse HEAD > "$out/commit.txt"
run --robot tall,tall_onepost --over 0.025,0.03,0.035 --closed 0.006,0.009,0.012
run --robot tall,tall_onepost --over 0.025,0.03,0.035 --closed 0.012 --speed 0.5
echo "done: $(pwd)/$out (carry.csv, log.txt)"
