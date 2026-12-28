#!/usr/bin/env bash
# Run a command while sampling GPU memory with nvidia-smi; report peak and wall time.
#
#   tools/gpu_mem_run.sh LABEL -- python -m scripts.dataset_sim replay ...
#
# Appends one line to gpu_mem_results.csv (label, peak MiB, baseline MiB, seconds, exit code)
# and keeps the full sample log in gpu_mem_LABEL.csv. GPU index: $GPU (default 0).
# Note the baseline: memory already in use by your desktop etc. is included in "peak".
set -u
label=$1; shift
[ "${1:-}" = "--" ] && shift
gpu=${GPU:-0}
log="gpu_mem_${label}.csv"
base=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > "$log" &
smi=$!
start=$(date +%s)
"$@"
rc=$?
end=$(date +%s)
kill $smi 2>/dev/null; wait $smi 2>/dev/null
peak=$(awk -F', ' 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$log")
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
[ -f gpu_mem_results.csv ] || echo "label,gpu,peak_mib,baseline_mib,seconds,exit_code" > gpu_mem_results.csv
echo "$label,$name,$peak,$base,$((end-start)),$rc" >> gpu_mem_results.csv
echo "== $label on $name: peak $peak MiB (baseline $base MiB), $((end-start)) s, exit $rc"
