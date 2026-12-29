#!/usr/bin/env bash
# Run a command while sampling GPU memory with nvidia-smi; report peak and wall time.
#
#   tools/gpu_mem_run.sh LABEL -- python -m scripts.dataset_sim replay ...
#
# Appends one line to gpu_mem_results.csv and keeps the sample logs:
#   gpu_mem_LABEL.csv        total memory used on the GPU, every 0.5 s
#   gpu_mem_LABEL_procs.csv  memory per process, every 0.5 s
# GPU index: $GPU (default 0).
#
# Other people's jobs may be using the GPU. Nothing here touches them. Results columns:
#   peak_mib                total GPU memory at its highest during the run
#   baseline_mib            total in use just before the run
#   peak_minus_baseline_mib the run's own share, if the other jobs stayed steady
#   own_peak_mib            highest total of the benchmark's own processes (the command
#                           and its children), whatever anyone else starts meanwhile
#   others_min/max_mib      range of everyone else's processes during the run: if min and
#                           max differ a lot, other jobs changed and peak_minus_baseline is off
# The per-process log has a "mine" column (1 = the benchmark or one of its children).
set -u
label=$1; shift
[ "${1:-}" = "--" ] && shift
gpu=${GPU:-0}
log="gpu_mem_${label}.csv"
plog="gpu_mem_${label}_procs.csv"
q() { nvidia-smi -i "$gpu" "$@"; }
base=$(q --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
q --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > "$log" &
smi=$!
"$@" &
cmd=$!
start=$(date +%s)
# pids of the command and all its descendants, space separated
tree() { ps -e -o pid=,ppid= | awk -v root="$cmd" '
  { kids[$2] = kids[$2] " " $1 }
  END { n = 1; q[1] = root; out = " " root " "
        for (i = 1; i <= n; i++) { split(kids[q[i]], c, " ")
          for (k in c) { q[++n] = c[k]; out = out c[k] " " } }
        print out }'; }
(
  echo "t,pid,process_name,used_mib,mine"
  while kill -0 "$cmd" 2>/dev/null; do
    t=$(date +%s.%N)
    mine=$(tree)
    q --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits |
      awk -F', ' -v t="$t" -v mine="$mine" '{ print t ", " $1 ", " $2 ", " $3 ", " (index(mine, " " $1 " ") ? 1 : 0) }'
    sleep 0.5
  done
) > "$plog" &
sampler=$!
wait "$cmd"
rc=$?
end=$(date +%s)
kill $smi $sampler 2>/dev/null; wait $smi $sampler 2>/dev/null
peak=$(awk -F', ' 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$log")
read -r own omin omax < <(awk -F', ' '
  NR == 1 {next}
  { if ($5 == 1) own[$1] += $4; else oth[$1] += $4; seen[$1] = 1 }
  END { o = 0; mn = -1; mx = 0
        for (t in seen) { if (own[t] > o) o = own[t]
                          v = oth[t] + 0; if (mn < 0 || v < mn) mn = v; if (v > mx) mx = v }
        if (mn < 0) mn = 0
        print o, mn, mx }' "$plog")
name=$(q --query-gpu=name --format=csv,noheader)
header="label,gpu,peak_mib,baseline_mib,peak_minus_baseline_mib,own_peak_mib,others_min_mib,others_max_mib,seconds,exit_code"
if [ -f gpu_mem_results.csv ] && [ "$(head -1 gpu_mem_results.csv)" != "$header" ]; then
  mv gpu_mem_results.csv gpu_mem_results.old.csv
fi
[ -f gpu_mem_results.csv ] || echo "$header" > gpu_mem_results.csv
echo "$label,$name,$peak,$base,$((peak-base)),$own,$omin,$omax,$((end-start)),$rc" >> gpu_mem_results.csv
echo "== $label on $name: +$((peak-base)) MiB over baseline $base (peak $peak); own processes peaked at $own MiB; other jobs ${omin}-${omax} MiB; $((end-start)) s, exit $rc"
