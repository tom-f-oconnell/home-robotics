#!/bin/bash
# A strip's end that was turned over once is 4 to 5 cm thick and didn't stay in the hands (hal, adult49_roll_tall fold 11). On a piece of it,
# beside the left hand (y 0.097) and the right one (-0.08): wider open hands, a lower way over, laid down nearer.
#   sim/laundry_folding/run_thick_bench.sh CUT.npz OUT cuda:0 [jobs at a time]
cut=$1 out=$2 dev=${3:-cuda:0} jobs=${4:-3}
mkdir -p "$out"
for y in 0.097 -0.08; do
  for c in "asis 0.04 0.5 0" "wide 0.07 0.5 0" "low 0.04 0.35 0.03" "widelow 0.07 0.35 0.03" "widelower 0.07 0.25 0.05"; do echo "$y $c"; done
done | xargs -P "$jobs" -L1 sh -c 'python "$(dirname "$0")/edge_bench.py" '"'$cut'"' --garment top_short --asset Seen_8 --fold 11 --y $1 --size 0.30 0.08 --line 0.15 --seconds 4.7 \
  --opening $3 --peak $4 --short $5 --force 25 --friction 0.25 0.61 1.0 0.61 --hard 4 --device '"$dev"' --out '"'$out'"'/$2_$1 > '"'$out'"'/$2_$1.log 2>&1' "$0"
grep -h "^{" "$out"/*.log | tee "$out"/results.txt
