#!/usr/bin/env bash
# Does the carried garment stay in the hand when layers of cloth grip each other more (0.5 instead of 0.25)?
# With fingers as slippery as before (0.61) and like silicone (1.0); stock fingers and 12 cm jaws. 16 cases.
# The results so far (release_1229, jaws_1229) are the third setting, 0.25,0.61,0.61.
#
#     sim/clothes_storage/run_carry_friction.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
top=carry_runs/friction_$(date +%m%d_%H%M)
mkdir -p "$top"
git rev-parse HEAD > "$top/commit.txt"
for mu in 0.5,0.4,0.61 0.5,0.4,1.0; do
  out=$top/$mu
  mkdir -p "$out"
  echo "friction (cloth, table, fingers) $mu" | tee -a "$top/log.txt"
  python sim/clothes_storage/carry_bench.py --device "$dev" --cell "${cell:-0.005}" --pick front --grip spine --friction "$mu" \
    --robot tall_onepost,tall_onepost+clothes_jaws --over 0.035,0.04 --closed 0.004,0.006 --tilt 0 --low 0.02 --out "$out" 2>&1 \
    | tee -a "$out/log.txt" | grep -E --line-buffered '^robot|Error' | tee -a "$top/log.txt"
  python sim/clothes_storage/carry_check.py "$out" 2>&1 | tee "$out/check.txt" | grep -E '^robot|Error' | tee -a "$top/log.txt"
done
echo "done: $(pwd)/$top (log.txt; carry.csv and stabbed.csv in each folder)"
