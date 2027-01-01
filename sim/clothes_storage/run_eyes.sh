#!/bin/bash
# Clothes put away by the robot's own camera against the same told by the simulator, both one-post robots.
# Mostly CPU (planning); the GPU only draws pictures. WORKERS=8 by default, each about 1.5 GB of RAM.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore
n=${WORKERS:-8}; py=${PYTHON:-python}; r=tall_onepost,pitch_onepost
out=${1:-carry_runs/eyes_$(date +%m%d_%H%M)}; mkdir -p "$out"; git rev-parse --short HEAD > "$out/commit.txt"
$py sim/clothes_storage/storage_map.py --eyes --first 32 --homes 20 --robots $r -v --workers "$n" > "$out/map.txt" 2> "$out/map.err"
for robot in tall_onepost pitch_onepost; do
  echo "$robot"; $py sim/clothes_storage/socks_eval.py --scenes 20 --robot $robot --workers "$n"
done > "$out/socks.txt" 2> "$out/socks.err"
$py sim/clothes_storage/put_away.py --tray --eyes --robot $r --homes 60-71 --workers "$n" --out "$out/eyes.jsonl" > "$out/eyes.txt" 2> "$out/eyes.err"
$py sim/clothes_storage/put_away.py --tray --robot $r --homes 60-71 --workers "$n" --out "$out/told.jsonl" > "$out/told.txt" 2> "$out/told.err"
grep -h "onepost" "$out/map.txt"; cat "$out/socks.txt"
$py - "$out" <<'P'
import json, sys
for robot in ("tall_onepost", "pitch_onepost"):
    row = {}
    for how in ("eyes", "told"):
        t = [json.loads(x) for x in open(f"{sys.argv[1]}/{how}.jsonl")]
        row[how] = {(x["home"], x["type"]): x for x in t if x["robot"] == robot}
    flat = [k for k, x in row["told"].items() if "stands on its edge" not in " ".join(x["notes"])]
    print(robot, "garments that lie flat:", len(flat), " ".join(f"{h} {sum(bool(row[h].get(k, {}).get('success')) for k in flat)}" for h in row))
    for k in sorted(flat):
        e = row["eyes"].get(k, {})
        if not e.get("success"):
            print("   missed by camera", k, "told:", row["told"][k]["success"], e.get("stage"), [str(v)[:160] for v in e.get("notes", [])],
                  {v: e.get(v) for v in ("off_cm", "turn_deg", "tray_mm", "own_place_mm", "drawer_mm", "tray_back_off_cm")})
P
echo "wrote $out"
