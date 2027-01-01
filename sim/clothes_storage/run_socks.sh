#!/usr/bin/env bash
# Can two grippers join a pair of ankle socks by pushing the toe of one into the other's stretched cuff? See sock_join.py.
# On a fine mesh; the first try (1.2 cm mesh) worked, but with cloth passing through cloth.
#
#     sim/clothes_storage/run_socks.sh cuda:0
set -u
cd "$(dirname "$0")/../.."
dev=${1:-cuda:0}
out=carry_runs/socks_$(date +%m%d_%H%M)
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
run() { python sim/clothes_storage/sock_join.py --device "$dev" --cell "${cell:-0.005}" --out "$out" "$@" 2>&1 | tee -a "$out/log.txt" | grep -E --line-buffered '^RESULT|Error'; }
run --open 0.05,0.06,0.07                          # how far the cuff is stretched
run --lead 0.02                                    # more of the toe ahead of the fingers
run --bend 3                                       # a softer cuff
run --friction 0.25,0.5,0.61                       # slippery socks
echo "done: $(pwd)/$out (sock_join.jsonl, log.txt)"
