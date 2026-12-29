#!/usr/bin/env bash
# Fold three FoldNet short-sleeved tops with simulated cloth, on both robot designs, with
# the routine from paper_fold.fold_top_foldnet. Six runs. Packs the traces and results into
# one .tar.gz (recordings stay in the folder).
#   sim/laundry_folding/run_foldnet_tops.sh cuda:0
#   sim/laundry_folding/run_foldnet_tops.sh cuda:0 --sleeve-drag 0.03 --seed 1    # more options for fold_foldnet.py
set -u
cd "$(dirname "$0")/../.."
dev="${1:-cuda:0}"
extra=("${@:2}")
out="fold_runs/foldnet_$(date +%m%d_%H%M)"
mkdir -p "$out"
for g in "tshirt_sp 0" "tshirt_sp 2" "hooded_close 0"; do
  set -- $g
  for robot in tall_onepost pitch_onepost; do
    echo "== $1 $2 on $robot"
    python sim/laundry_folding/fold_foldnet.py --category "$1" --index "$2" --robot "$robot" --fine \
      --device "$dev" --out "$out" "${extra[@]}" 2>&1 | tee "$out/$1_$2_$robot.log" | grep -E "simulated|==|fold result" || true
  done
done
find "$out" \( -name '*.json' -o -name '*.csv' -o -name '*.log' \) -print0 | tar czf "$out.tar.gz" --null -T -
echo "send back $out.tar.gz"
