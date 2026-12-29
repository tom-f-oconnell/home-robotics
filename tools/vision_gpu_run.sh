#!/usr/bin/env bash
# Vision checks on a machine with an NVIDIA GPU: how fast and how big the detector is there,
# then many more starts than a laptop-size CPU can do. Uses its own Python environment and
# writes only to outputs/vision_gpu/ and .venv-vision/ in this repository. Safe to stop and
# rerun. Needs about 5 GB of disk.
#   bash tools/vision_gpu_run.sh            # everything
#   SEEDS=3 bash tools/vision_gpu_run.sh    # a short trial of it
set -euo pipefail
cd "$(dirname "$0")/.."
N=${SEEDS:-12}
OUT=outputs/vision_gpu
mkdir -p "$OUT"
rm -f "$OUT/crashed.txt"
[ -d .venv-vision ] || python3 -m venv .venv-vision
. .venv-vision/bin/activate
pip install -q "onnxruntime-gpu[cuda,cudnn]" mujoco numpy scipy pillow gymnasium opencv-python-headless \
    tokenizers huggingface_hub ompl imageio fast-simplification trimesh
export MUJOCO_GL=egl OMP_NUM_THREADS=2 HOMEBOT_VISION_THREADS=2
python robot/vision/detector.py | tee "$OUT/speed.txt"
seeds=$(seq 0 $((N - 1)))
check=sim/dishwasher_loading/scripts/vision_check.py
trials=sim/dishwasher_loading/scripts/aharobot_trials.py
python $check --seeds $seeds --out "$OUT/check" > "$OUT/check_simple.log" 2>&1
python $check --scanned --seeds $seeds --out "$OUT/check" > "$OUT/check_scanned.log" 2>&1
types="fork table_knife spoon teaspoon chef_knife dinner_plate side_plate mug glass"
pids=() logs=()
for robot in tall_stock_gripper pitch; do
    args="--planner --robot $robot --types $types --seeds $seeds --item-jitter 0.06"
    python $trials $args --out "$OUT/exact_$robot" > "$OUT/exact_$robot.log" 2>&1 &
    pids+=($!) logs+=("$OUT/exact_$robot.log")
    python $trials $args --vision --out "$OUT/camera_$robot" > "$OUT/camera_$robot.log" 2>&1 &
    pids+=($!) logs+=("$OUT/camera_$robot.log")
done
failed=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { failed=1; echo "CRASHED: ${logs[$i]}" | tee -a "$OUT/crashed.txt"; tail -n 5 "${logs[$i]}"; }
done
tail -qn 2 "$OUT"/check_*.log
tail -n 1 "$OUT"/exact_*.log "$OUT"/camera_*.log
tar czf outputs/vision_gpu.tar.gz -C outputs vision_gpu
echo "send back outputs/vision_gpu.tar.gz"
exit $failed
