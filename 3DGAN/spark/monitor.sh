#!/usr/bin/env bash
# Usage log for runs on the DGX Spark, the Spark version of hpc/gpu_monitor.sh.
# On GB10, nvidia-smi reports GPU memory as "Not Supported" (CPU and GPU share
# one 128 GB pool), so this logs system memory from /proc/meminfo plus the
# resident memory of each training process, next to GPU utilization/power.
#
#   source spark/monitor.sh
#   spark_monitor_start <name> [train_log]   # background sampling every MON_INTERVAL s
#   ...training...
#   spark_monitor_stop [exit_code]           # also run on EXIT
#
# Output: spark_runs/<name>_<YYYYmmdd_HHMMSS>/
#   usage.csv     time, GPU util %, power W, temp C, mem used/available GiB
#   procs.csv     time, pid, RSS GiB, command (python train.py processes)
#   summary.txt   start/end, elapsed, exit code, peak memory used, mean GPU util,
#                 epochs done and mean time per epoch (from the training log)

MON_INTERVAL=${MON_INTERVAL:-60}
SPARK_RUNS_DIR=${SPARK_RUNS_DIR:-./spark_runs}

_spark_sample() {
  local dir=$1 t gpu mem
  echo "time,gpu_util_pct,power_w,temp_c,mem_used_gib,mem_avail_gib" > "${dir}/usage.csv"
  echo "time,pid,rss_gib,cmd" > "${dir}/procs.csv"
  while true; do
    t=$(date -Iseconds)
    gpu=$(nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    mem=$(awk '/^MemTotal/ {t=$2} /^MemAvailable/ {a=$2} END {printf "%.1f,%.1f", (t-a)/1048576, a/1048576}' /proc/meminfo)
    echo "${t},${gpu:-NA,NA,NA},${mem}" >> "${dir}/usage.csv"
    ps -eo pid=,rss=,args= | awk -v t="$t" '/python[^ ]* -u train.py/ && !/awk/ {printf "%s,%s,%.2f,\"%s\"\n", t, $1, $2/1048576, substr($0, index($0,$3), 120)}' >> "${dir}/procs.csv"
    sleep "${MON_INTERVAL}"
  done
}

spark_monitor_start() {
  local name=${1:-run}
  SPARK_RUN_DIR="${SPARK_RUNS_DIR}/${name}_$(hostname -s)_$(date +%Y%m%d_%H%M%S)"
  SPARK_TRAIN_LOG=${2:-}
  SPARK_START=$(date +%s)
  mkdir -p "${SPARK_RUN_DIR}"
  {
    echo "name: ${name}"
    echo "host: $(hostname)"
    echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "start: $(date -Iseconds)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /'
    awk '/^MemTotal/ {printf "mem_total_gib: %.1f\n", $2/1048576}' /proc/meminfo
  } > "${SPARK_RUN_DIR}/summary.txt"
  _spark_sample "${SPARK_RUN_DIR}" &
  SPARK_MON_PID=$!
  trap 'spark_monitor_stop $?' EXIT
  trap 'exit 143' TERM INT
  echo "usage log: ${SPARK_RUN_DIR}"
}

spark_monitor_stop() {
  local rc=${1:-$?}
  [ -n "${SPARK_MON_PID:-}" ] || return 0
  kill "${SPARK_MON_PID}" 2>/dev/null || true; wait "${SPARK_MON_PID}" 2>/dev/null || true
  SPARK_MON_PID=
  local end; end=$(date +%s)
  {
    echo "end: $(date -Iseconds)"
    echo "exit_code: ${rc}"
    echo "elapsed_h: $(awk -v s=$((end - SPARK_START)) 'BEGIN {printf "%.2f", s/3600}')"
    awk -F, 'NR>1 && $5!="" {if ($5>m) m=$5; if ($2 ~ /^[0-9.]+$/) {u+=$2; n++}} END {printf "peak_mem_used_gib: %.1f (whole machine)\nmean_gpu_util_pct: %.0f\n", m, (n? u/n : 0)}' "${SPARK_RUN_DIR}/usage.csv"
    awk -F, 'NR>1 {if ($3>m[$2]) m[$2]=$3} END {for (p in m) printf "peak_rss_gib_pid_%s: %.2f\n", p, m[p]}' "${SPARK_RUN_DIR}/procs.csv"
    if [ -n "${SPARK_TRAIN_LOG}" ] && [ -f "${SPARK_TRAIN_LOG}" ]; then
      grep -c "End of epoch" "${SPARK_TRAIN_LOG}" | sed 's/^/epochs_logged: /' || true
      grep -oE "Time Taken: [0-9.]+" "${SPARK_TRAIN_LOG}" | awk '{s+=$3; n++} END {if (n) printf "mean_epoch_min: %.1f\n", s/n/60}'
      gzip -c "${SPARK_TRAIN_LOG}" > "${SPARK_RUN_DIR}/train.log.gz"
    fi
  } >> "${SPARK_RUN_DIR}/summary.txt"
  cat "${SPARK_RUN_DIR}/summary.txt"
}
