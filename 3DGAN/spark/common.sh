#!/usr/bin/env bash
# Shared settings for the DGX Spark scripts. Sourced, not run.
#
# Two ways to run (pick with SPARK_MODE):
#   docker (default)  NGC PyTorch container built from spark/Dockerfile
#   venv              python venv with the PyTorch cu130 aarch64 wheels
#                     (fallback when Docker is not allowed for our user)
#
# Every path is mounted at the same absolute path inside the container, so
# logs, run.json and checkpoints show the same paths as on the host.

SPARK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GAN_DIR=$(cd "${SPARK_DIR}/.." && pwd)          # .../AECT-GAN/3DGAN
REPO_DIR=$(cd "${GAN_DIR}/.." && pwd)           # .../AECT-GAN

SPARK_MODE=${SPARK_MODE:-docker}
IMAGE=${IMAGE:-aect-gan:spark}
VENV=${VENV:-${GAN_DIR}/.venv-spark}
# VGG16/LPIPS weights, downloaded once by setup_spark.sh (jobs then run offline)
export TORCH_HOME=${TORCH_HOME:-${GAN_DIR}/.torch_cache}
# checkpoints (lib/config/config.py reads AECT_SAVE_DIR)
export AECT_SAVE_DIR=${AECT_SAVE_DIR:-${GAN_DIR}/save_models}
# GPU memory is the same LPDDR5x as CPU memory on GB10: expandable segments
# reduce fragmentation when two runs share the 128 GB.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

# Extra host folders to mount (datasets). ROOT_E/ROOT_M/ROOT_C/DATAROOT are
# added automatically when set.
spark_mounts() {
  local args=() seen=" " d
  for d in "${REPO_DIR}" "${TORCH_HOME}" "${AECT_SAVE_DIR}" \
           ${ROOT_E:-} ${ROOT_M:-} ${ROOT_C:-} ${DATAROOT:-} ${EXTRA_MOUNTS:-}; do
    [ -e "$d" ] || continue
    d=$(cd "$d" && pwd)   # same path as given (symlinks kept)
    case "${seen}" in *" $d "*) continue ;; esac
    seen+="$d "
    args+=(-v "$d:$d")
  done
  printf '%s\n' "${args[@]}"
}

# spark_exec <command...>: run a command in the training environment, from 3DGAN/
spark_exec() {
  mkdir -p "${TORCH_HOME}" "${AECT_SAVE_DIR}"
  if [ "${SPARK_MODE}" = "venv" ]; then
    ( cd "${GAN_DIR}" && source "${VENV}/bin/activate" && "$@" )
    return
  fi
  local mounts=()
  mapfile -t mounts < <(spark_mounts)
  local envs=() v
  for v in TORCH_HOME AECT_SAVE_DIR PYTORCH_CUDA_ALLOC_CONF CUBLAS_WORKSPACE_CONFIG \
           HDF5_USE_FILE_LOCKING ROOT_E ROOT_M ROOT_C LIST_E LIST_M LIST_C DATAROOT LIST \
           ONLY SEEDS_EM SEEDS_C FINAL_EPOCH DETERMINISTIC DRY_RUN CHECK_POINT SPLITS YML \
           LOG_DIR N_CASES SEED GPU HF_HUB_OFFLINE TORCH_HUB_OFFLINE; do
    [ -n "${!v+x}" ] && envs+=(-e "$v=${!v}")
  done
  # --user: files written to the mounted repo/checkpoints stay ours, not root's.
  # --ipc=host: DataLoader workers share tensors through /dev/shm.
  docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="${USER:-aect}" \
    --name "aect-${SPARK_JOB_NAME:-$$}" \
    "${mounts[@]}" "${envs[@]}" -w "${GAN_DIR}" \
    "${IMAGE}" "$@"
}
