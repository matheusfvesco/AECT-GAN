#!/usr/bin/env bash
# M02 trainings for the revision (Asana M01.6; Reviewer 2, point 2).
#
#   E and M: one run per seed (default seeds 1 2 3), tags E_seed1, M_seed1, ...
#   C: not retrained by default. With the revision splits (data/splits_rev1) no
#      test patient is in Model C's training list (data/train.txt), so C stays the
#      published AECT-GAN weight. Set SEEDS_C="1" to retrain it anyway.
#
# Checkpoint protocol (M01.3, option A): no checkpoint selection. Every 10th
# epoch is saved (YAML save_epoch_freq), and only FINAL_EPOCH is tested, the same
# for every model and seed, fixed here before training. The test lists are never
# passed to train.py (train.py refuses a --valid_datasetfile named *test*).
#
# Only thing left before running: point ROOT_E / ROOT_M (and ROOT_C) to the
# datasets regenerated in D14.
#
# Usage:
#   ROOT_E=./data/<E from D14> ROOT_M=./data/<M from D14> GPU=0 bash run_revision_train.sh
#   DRY_RUN=1 bash run_revision_train.sh        # only print the commands
#   ONLY=M_seed2 bash run_revision_train.sh     # one run (used by hpc/train_array.slurm)
#   SEEDS_EM=7 ONLY=M_seed7 CHECK_POINT=auto bash run_revision_train.sh
# If hpc-notify is installed (setup-hpc-notify.sh), each run sends one Telegram
# message (SUCCESS/FAILED, exit code, duration). Without it, nothing changes.
set -euo pipefail
cd "$(dirname "$0")"

GPU=${GPU:-0}
SEEDS_EM=${SEEDS_EM:-"1 2 3"}
SEEDS_C=${SEEDS_C:-""}
FINAL_EPOCH=${FINAL_EPOCH:-90}           # M01.3: fixed a priori, epoch 90 (Millie, 2026-12-14)
DETERMINISTIC=${DETERMINISTIC:-1}       # cudnn.deterministic + deterministic torch ops
DRY_RUN=${DRY_RUN:-0}
ONLY=${ONLY:-}                          # run a single tag, e.g. ONLY=E_seed1
CHECK_POINT=${CHECK_POINT:-}            # auto, or an explicit epoch
HPC_NOTIFY=$(command -v hpc-notify 2>/dev/null || true)
# cuBLAS needs this before CUDA starts for deterministic matmuls
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
SPLITS=${SPLITS:-./data/splits_rev1}
YML=${YML:-./experiment/multiview2500/d2_multiview2500.yml}
LOG_DIR=${LOG_DIR:-./logs/revision}
MODEL_DATA=data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN

# Datasets from D14 (TODO: fill in when D14 is done)
ROOT_C=${ROOT_C:-./data/LIDC-HDF5-256}
LIST_C=${LIST_C:-./data/train.txt}
ROOT_E=${ROOT_E:-./data/D14_E_TODO}
LIST_E=${LIST_E:-${SPLITS}/synthetic_train.txt}
ROOT_M=${ROOT_M:-./data/D14_M_TODO}
LIST_M=${LIST_M:-${SPLITS}/mixed_train.txt}

DET_FLAG=""
[ "${DETERMINISTIC}" = "1" ] && DET_FLAG="--deterministic"
COMMON="--ymlpath=${YML} --gpu=${GPU} --dataset=train --data=${MODEL_DATA} --dataset_class=align_ct_xray_views_std --model_class=MultiView-AECT-GAN ${DET_FLAG}"

mkdir -p "${LOG_DIR}"

# protocol written before any training starts
{
  echo "date: $(date -Iseconds)"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "final_epoch: ${FINAL_EPOCH}"
  echo "seeds_EM: ${SEEDS_EM}"
  echo "seeds_C: ${SEEDS_C:-none (published weight)}"
  echo "deterministic: ${DETERMINISTIC}"
  echo "splits:"
  for f in "${SPLITS}"/*.txt "${LIST_C}"; do
    echo "  $(md5sum "$f")"
  done
} > "${LOG_DIR}/protocol_${ONLY:-all}.txt"
cat "${LOG_DIR}/protocol_${ONLY:-all}.txt"

run() {  # run <tag> <dataroot> <datasetfile> <seed>
  local tag=$1 root=$2 list=$3 seed=$4
  if [ -n "${ONLY}" ] && [ "${ONLY}" != "${tag}" ]; then return; fi
  local cmd="python -u train.py ${COMMON} --dataroot=${root} --datasetfile=${list} --tag=${tag} --seed=${seed}"
  if [ -n "${CHECK_POINT}" ]; then cmd+=" --check_point=${CHECK_POINT}"; fi
  echo "[$(date -Iseconds)] ${tag}: ${cmd}"
  if [ "${DRY_RUN}" = "1" ]; then return; fi
  if [ ! -d "${root}" ]; then
    echo "ERROR: dataroot ${root} not found (set ROOT_E / ROOT_M to the D14 datasets)" >&2
    exit 1
  fi
  if [ -z "${CHECK_POINT}" ]; then : > "${LOG_DIR}/${tag}.log"; fi
  if [ -n "${HPC_NOTIFY}" ]; then
    "${HPC_NOTIFY}" "${tag}" ${cmd} >> "${LOG_DIR}/${tag}.log" 2>&1
  else
    ${cmd} >> "${LOG_DIR}/${tag}.log" 2>&1
  fi
}

for s in ${SEEDS_C}; do
  run "C_seed${s}" "${ROOT_C}" "${LIST_C}" "${s}"
done
for s in ${SEEDS_EM}; do
  run "E_seed${s}" "${ROOT_E}" "${LIST_E}" "${s}"
  run "M_seed${s}" "${ROOT_M}" "${LIST_M}" "${s}"
done
echo "Done. Test only epoch ${FINAL_EPOCH} of each run (see ${LOG_DIR}/protocol_*.txt)."
