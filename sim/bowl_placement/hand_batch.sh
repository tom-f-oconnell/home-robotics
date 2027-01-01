#!/bin/bash
# Which hand for bowls: counter, lower rack, 1.55 m shelf with each hand, on the same starts, with ordinary and slippery fingers.
# usage: hand_batch.sh OUT [JOBS] [SEEDS] [WAYS]    one process a run, one thread and 0.6 GB each, no GPU needed
set -u
out=$1; jobs=${2:-4}; seeds=${3:-"1 2 3 4 5"}
ways=${4:-"stock:edge flat_pads:edge wide_250:down far_tips:down"}  # hand:placement; also stock:stand, a printed stand in the rack
cd "$(dirname "$0")/../.." && mkdir -p "$out"
export OMP_NUM_THREADS=1 MUJOCO_GL=egl
for s in $seeds; do for mu in 1.5 0.8 0.5; do for h in $ways; do
for b in simple bowl_white bowl_patterned bowl_turquoise; do echo "$mu ${h/:/ } $b $s $out"; done; done; done; done |
xargs -P "$jobs" -L 1 sh -c 'HOMEBOT_GRIP_MU=$0 timeout 2400 python3 sim/bowl_placement/robot_bowls.py --robot tall_onepost --hand $1 --place $2 --bowl $3 --seeds $4 --load > "$5/$1_$2_$3_mu$0_$4.txt" 2>&1'
cat "$out"/*.txt | grep '^{"robot"' > "$out/all.jsonl"
