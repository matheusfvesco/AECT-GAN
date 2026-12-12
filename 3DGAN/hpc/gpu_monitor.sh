#!/bin/bash
# GPU usage log for SLURM jobs. Sourced by hpc/train_array.slurm and
# hpc/smoke_test.slurm; it does not change training.
#
#   source hpc/gpu_monitor.sh
#   gpu_monitor_start <name> [train_log]  # background nvidia-smi every GPU_LOG_INTERVAL s
#   ...training...
# On exit (normal, error or scancel) it stops nvidia-smi and writes summary.txt.
#
# Output, one folder per job (two jobs on the same GPU never share files):
#   hpc_runs/<name>_job<jobid>/
#     gpu.csv        timestamp, GPU, memory used/total (MiB), GPU and memory
#                    utilization (%), power (W), temperature (C)
#     processes.csv  memory per process on the GPU(s); with 2 runs on one GPU
#                    this tells them apart (memory.used in gpu.csv is the sum)
#     summary.txt    start/end, elapsed, exit code, peak VRAM, mean utilization,
#                    epochs done and mean time per epoch
#     train.log.gz   copy of the training log, if given
# hpc_runs/ is not ignored by git: after the run, `git add 3DGAN/hpc_runs` and push.

GPU_LOG_INTERVAL=${GPU_LOG_INTERVAL:-60}
GPU_RUNS_DIR=${GPU_RUNS_DIR:-./hpc_runs}

gpu_monitor_start() {
  local name=${1:-job}
  GPU_RUN_DIR="${GPU_RUNS_DIR}/${name}_job${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
  [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && GPU_RUN_DIR="${GPU_RUN_DIR}_${SLURM_ARRAY_TASK_ID}"
  mkdir -p "${GPU_RUN_DIR}"
  GPU_START_EPOCH=$(date +%s)
  GPU_TRAIN_LOG=${2:-}
  {
    echo "name: ${name}"
    echo "host: $(hostname)"
    echo "slurm_job_id: ${SLURM_JOB_ID:-none}"
    echo "slurm_array: ${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none}"
    echo "cuda_visible_devices: ${CUDA_VISIBLE_DEVICES:-unset}"
    echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "start: $(date -Iseconds)"
    nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv 2>/dev/null \
      | sed 's/^/gpu: /'
  } > "${GPU_RUN_DIR}/summary.txt"

  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu \
      --format=csv,nounits -l "${GPU_LOG_INTERVAL}" > "${GPU_RUN_DIR}/gpu.csv" 2>/dev/null &
    GPU_MON_PID=$!
    nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,process_name,used_memory \
      --format=csv,nounits -l "${GPU_LOG_INTERVAL}" > "${GPU_RUN_DIR}/processes.csv" 2>/dev/null &
    GPU_APPS_PID=$!
  else
    echo "nvidia-smi: not found" >> "${GPU_RUN_DIR}/summary.txt"
  fi
  trap 'gpu_monitor_stop' EXIT
  trap 'exit 143' TERM   # scancel / time limit: still write the summary
  echo "GPU log: ${GPU_RUN_DIR}"
}

gpu_monitor_stop() {
  local rc=$?
  [ -z "${GPU_RUN_DIR:-}" ] && return 0
  kill "${GPU_MON_PID:-}" "${GPU_APPS_PID:-}" 2>/dev/null || true
  wait "${GPU_MON_PID:-}" "${GPU_APPS_PID:-}" 2>/dev/null || true

  local end elapsed
  end=$(date +%s); elapsed=$(( end - GPU_START_EPOCH ))
  {
    echo "end: $(date -Iseconds)"
    echo "exit_code: ${rc}"
    printf "elapsed: %d s (%dd %02dh %02dm)\n" "${elapsed}" $((elapsed/86400)) $((elapsed%86400/3600)) $((elapsed%3600/60))
    echo "sample_interval_s: ${GPU_LOG_INTERVAL}"
    if [ -s "${GPU_RUN_DIR}/gpu.csv" ]; then
      # per GPU: peak and mean memory.used, mean utilization (skip header)
      awk -F', *' 'NR>1 && $4 ~ /^[0-9]/ {
          g=$2; n[g]++; m=$4+0; s[g]+=m; if (m>pk[g]) pk[g]=m; tot[g]=$5; u[g]+=$6; um[g]+=$7 }
        END { for (g in n) printf "gpu%s: samples=%d peak_mem_used=%d MiB of %s MiB, mean_mem_used=%.0f MiB, mean_util_gpu=%.0f%%, mean_util_mem=%.0f%%\n",
                g, n[g], pk[g], tot[g], s[g]/n[g], u[g]/n[g], um[g]/n[g] }' "${GPU_RUN_DIR}/gpu.csv"
    fi
    if [ -s "${GPU_RUN_DIR}/processes.csv" ]; then
      # peak memory per process (this job's python is in here; others share the GPU)
      awk -F', *' 'NR>1 && $5 ~ /^[0-9]/ { k=$3" "$4; if ($5+0>pk[k]) pk[k]=$5+0 }
        END { for (k in pk) printf "process_peak: pid=%s %d MiB\n", k, pk[k] }' "${GPU_RUN_DIR}/processes.csv"
    fi
    if [ -n "${GPU_TRAIN_LOG}" ] && [ -f "${GPU_TRAIN_LOG}" ]; then
      awk '/every_epoch_time/ { n++; t=$NF+0; s+=t; last=t }
        END { if (n) printf "epochs_done: %d, mean_epoch_time: %.0f s, last_epoch_time: %.0f s\n", n, s/n, last }' "${GPU_TRAIN_LOG}"
      gzip -c "${GPU_TRAIN_LOG}" > "${GPU_RUN_DIR}/train.log.gz"
    fi
  } >> "${GPU_RUN_DIR}/summary.txt"
  cat "${GPU_RUN_DIR}/summary.txt"
  GPU_RUN_DIR=""
}
