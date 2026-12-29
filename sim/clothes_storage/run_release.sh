#!/usr/bin/env bash
# Does a folded garment stay put when the hand lets go of it? It is picked up level at the folded
# edge (the grip that works), laid down with the hand tilted, let go, and the hand leaves along its
# own axis. Stock fingers ("tall_onepost"; "pitch_onepost" has the same hand, there is no arm here)
# and wide flat pads ("tall").
#
#     sim/clothes_storage/run_release.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/release_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
run() { python sim/clothes_storage/carry_bench.py --device "$dev" --cell "${cell:-0.005}" --robot tall_onepost,tall --pick front --grip spine \
  --over 0.03 --no-sway --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error'; }
run --closed 0.006 --tilt 0 --low 0.02,0.03 --opened 0.015,0.03
run --closed 0.006 --tilt 45 --low 0.005,0.02 --opened 0.015,0.03
run --closed 0.009,0.012 --tilt 0 --low 0.02 --opened 0.03
echo "done: $(pwd)/$out (carry.csv, log.txt)"
