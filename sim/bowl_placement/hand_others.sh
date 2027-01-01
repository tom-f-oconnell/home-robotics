#!/bin/bash
# Do the other dishes still work with a hand? A whole load in, and another out with its cutlery, realistic dishwasher, exact positions.
# usage: hand_others.sh OUT [JOBS] [SEEDS] [HANDS]    one thread and about 1 GB a run, no GPU
set -u
out=$1; jobs=${2:-4}; seeds=${3:-"22 23 24 25 26 27"}; hands=${4:-"stock wide_250"}
cd "$(dirname "$0")/../.." && mkdir -p "$out"
export OMP_NUM_THREADS=1 MUJOCO_GL=egl
for s in $seeds; do for h in $hands; do echo "load sim/dishwasher_loading/scripts/full_load.py $h $s $out"; echo "unload sim/design_study/unload_full.py $h $s $out"; done; done |
xargs -P "$jobs" -L 1 sh -c 'a=""; [ "$0" = unload ] && a=--cutlery; timeout 7200 python3 "$1" --robot tall_onepost --dishwasher real --hand "$2" --seeds "$3" $a > "$4/$0_$2_$3.txt" 2>&1'
for f in "$out"/*load_*.txt; do echo "$(basename "$f") $(grep '^{' "$f" | tail -1)"; done > "$out/last_lines.txt"
