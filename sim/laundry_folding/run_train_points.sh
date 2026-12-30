#!/usr/bin/env bash
# Train the garment point network on a GPU: downloads 1,200 FoldNet garments (about 1.6 GB, CC BY 4.0), makes outlines, trains.
#   sim/laundry_folding/run_train_points.sh cuda:0 [minutes]
# Needs, in the active environment: torch, onnx, opencv-python-headless, scipy, numpy, usd-core.
set -euo pipefail
cd "$(dirname "$0")/../.."
python sim/laundry_folding/train_points.py fetch --n 400
python sim/laundry_folding/train_points.py bake --n 400 --variants "${VARIANTS:-60}"
python sim/laundry_folding/train_points.py train --minutes "${2:-25}" --device "${1:-cuda:0}" --batch 256 --workers "${WORKERS:-6}"
ls -l robot/vision/garment_points.onnx
