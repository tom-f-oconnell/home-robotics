#!/usr/bin/env bash
# Replay one recorded LeHome folding demo in several render configurations and log peak
# GPU memory for each. Run from the root of a lehome-challenge checkout with its venv
# active (see sim/laundry_folding/lehome/README.md).
#
#   bash /path/to/home-robotics/sim/laundry_folding/lehome/benchmark.sh [dataset_dir]
#
# Results: gpu_mem_results.csv in the current directory. Send that file back.
set -u
HR=$(cd "$(dirname "$0")/../../.." && pwd)
RUN="$HR/tools/gpu_mem_run.sh"
DATA=${1:-Datasets/example/top_long_merged}
COMMON=(--dataset_root "$DATA" --num_replays 1 --start_episode 0 --end_episode 1
        --disable_depth --device cpu --headless)
SAVE_MEM='--/rtx-transient/resourcemanager/texturestreaming/memoryBudget=0.25 --/rtx/post/dlss/execMode=0'

# 1. physics only: no camera rendering at all
"$RUN" replay_nocam -- python -m scripts.dataset_sim replay "${COMMON[@]}"
# 2. the challenge default: three 640x480 RGB cameras
"$RUN" replay_cam -- python -m scripts.dataset_sim replay "${COMMON[@]}" --enable_cameras
# 3. cameras + memory savers (performance rendering, small texture budget, DLSS performance)
"$RUN" replay_cam_lowmem -- python -m scripts.dataset_sim replay "${COMMON[@]}" --enable_cameras \
    --rendering_mode performance --kit_args "$SAVE_MEM"
cat gpu_mem_results.csv
