#!/usr/bin/env bash
# Shared settings for the DGX Spark scripts. Sourced, not run.
#
# Three ways to run (pick with SPARK_MODE):
#   conda (default)   conda env with PyTorch's cu130 aarch64 wheels. This is
#                     what the lab cluster allows (cluster guide, sections 9
#                     and 16: own conda envs, no Docker, no sudo).
#   venv              same wheels in a python venv
#   docker            NGC PyTorch container from spark/Dockerfile, for a Spark
#                     where Docker is allowed. Every path is mounted at the
#                     same absolute path inside the container.
#
# Lab cluster layout (guide, section 7): code in ~/my_projects (spark1 SSD),
# large files (datasets, checkpoints, caches) in ~/work (spark2 SSD); both
# folders are visible from spark1 and spark2.

SPARK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GAN_DIR=$(cd "${SPARK_DIR}/.." && pwd)          # .../AECT-GAN/3DGAN
REPO_DIR=$(cd "${GAN_DIR}/.." && pwd)           # .../AECT-GAN

SPARK_MODE=${SPARK_MODE:-conda}
# the lab cluster has Miniforge in /opt/miniforge3 but does not put conda on PATH
if [ "${SPARK_MODE}" = "conda" ] && ! command -v conda >/dev/null 2>&1; then
  for c in /opt/miniforge3 "${HOME}/miniforge3" "${HOME}/miniconda3"; do
    [ -f "$c/etc/profile.d/conda.sh" ] && { source "$c/etc/profile.d/conda.sh"; break; }
  done
fi
CONDA_ENV=${CONDA_ENV:-aect-gan}
IMAGE=${IMAGE:-aect-gan:spark}
VENV=${VENV:-${GAN_DIR}/.venv-spark}
# big files go to ~/work when it exists (lab cluster), else next to the repo
if [ -d "${HOME}/work" ]; then BIG_DIR=${BIG_DIR:-${HOME}/work/aect-gan}; else BIG_DIR=${BIG_DIR:-${GAN_DIR}}; fi
# VGG16/LPIPS weights, downloaded once by setup_spark.sh (jobs then run offline)
export TORCH_HOME=${TORCH_HOME:-${BIG_DIR}/.torch_cache}
# checkpoints (lib/config/config.py reads AECT_SAVE_DIR)
export AECT_SAVE_DIR=${AECT_SAVE_DIR:-${BIG_DIR}/save_models}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-${BIG_DIR}/.cache/pip}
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
  if [ "${SPARK_MODE}" = "conda" ]; then
    ( cd "${GAN_DIR}" && eval "$(conda shell.bash hook)" && conda activate "${CONDA_ENV}" && "$@" )
    return
  fi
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
