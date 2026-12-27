#!/usr/bin/env bash
# M02 trainings (E and M x seeds) on the DGX Spark, the Spark version of
# hpc/train_array.slurm + hpc/train_pair.slurm. No SLURM: runs go through a
# simple queue, PARALLEL at a time on the single GB10 GPU, each one with
# run_revision_train.sh (same commands, seeds, protocol and FINAL_EPOCH=90).
#
# Lab cluster (two Sparks, guide sections 15.4 and 18): run ONE training per
# node (PARALLEL=1, ~32 GB each, under the 60 GB "tell the group" line) and
# split the runs between spark1 and spark2 with SPLIT. Both nodes see the same
# ~/work and ~/my_projects, so checkpoints and logs land in the same folders.
# A run lasts days: reserve the nodes with the group first (guide 15.10).
#   dgx1, in tmux:  SEEDS_EM="1 2 3 4 5" SPLIT=1/2 bash spark/train_spark.sh
#   dgx2, in tmux:  SEEDS_EM="1 2 3 4 5" SPLIT=2/2 bash spark/train_spark.sh
#
# Start it inside tmux/screen (or with nohup) so it survives the SSH session:
#   export ROOT_E=/data/D14_E ROOT_M=/data/D14_M          # datasets from Matheus
#   export AECT_SAVE_DIR=/data/aect_save                   # checkpoints (~5 GB per run)
#   bash spark/train_spark.sh                              # all 6 runs, 2 at a time
#   TAGS="M_seed1" bash spark/train_spark.sh               # one run
#   PARALLEL=1 bash spark/train_spark.sh                   # one at a time
#   DRY_RUN=1 bash spark/train_spark.sh                    # only print the commands
#
# Resuming: runs start with CHECK_POINT=auto (Matheus, f46c7df), so after a
# reboot or a crash the same command resumes each run from its newest complete
# checkpoint, and runs that already saved the last epoch exit at once.
# A resumed run reloads the weights but not the optimizer/RNG state, so it is
# not bit-identical to an uninterrupted run: note it in the paper's methods if
# it happens (spark_runs/<tag>_*/summary.txt and logs/revision/<tag>.log show it).
#
# Do not mix platforms between seeds: the H100/torch 2.5.1 runs and the
# GB10/NGC runs are not numerically identical. Run every E/M seed of the
# revision on the same machine and image (run.json records the versions).
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "${GAN_DIR}"
# dataset paths written by spark/prepare_datasets.sh (explicit ROOT_E/ROOT_M win)
if [ -f spark/datasets.env ] && [ -z "${ROOT_E:-}${ROOT_M:-}" ]; then source spark/datasets.env; fi

SEEDS_EM=${SEEDS_EM:-"1 2 3"}
if [ -z "${TAGS:-}" ]; then
  TAGS=""
  for s in ${SEEDS_EM}; do TAGS+="E_seed${s} M_seed${s} "; done
fi
# SPLIT=k/n keeps every n-th run starting at the k-th (one share per node)
if [ -n "${SPLIT:-}" ]; then
  k=${SPLIT%/*}; n=${SPLIT#*/}; i=0; mine=""
  for t in ${TAGS}; do [ $(( i % n )) -eq $(( k - 1 )) ] && mine+="$t "; i=$((i + 1)); done
  TAGS=${mine}
fi
PARALLEL=${PARALLEL:-1}
export CHECK_POINT=${CHECK_POINT-auto}
export FINAL_EPOCH=${FINAL_EPOCH:-90}
export DETERMINISTIC=${DETERMINISTIC:-1}
export HF_HUB_OFFLINE=1 TORCH_HUB_OFFLINE=1
LOG_DIR=${LOG_DIR:-./logs/revision}
mkdir -p "${LOG_DIR}" spark_runs

if [ "${DRY_RUN:-0}" != "1" ]; then
  for v in ROOT_E ROOT_M; do
    d=${!v:-}
    if [[ " ${TAGS} " == *" ${v#ROOT_}_seed"* ]] && [ ! -d "${d}" ]; then
      echo "ERROR: ${v}=${d:-<unset>} is not a folder (dataset from Matheus)" >&2; exit 1
    fi
  done
  case "${ROOT_E:-}${ROOT_M:-}" in *TODO*) echo "ERROR: ROOT_E/ROOT_M still point to the TODO placeholders" >&2; exit 1;; esac
fi

echo "Spark queue on $(hostname): ${TAGS}(PARALLEL=${PARALLEL}, CHECK_POINT=${CHECK_POINT:-none}, FINAL_EPOCH=${FINAL_EPOCH})"
echo "git $(git rev-parse --short HEAD) | ROOT_E=${ROOT_E:-} | ROOT_M=${ROOT_M:-} | AECT_SAVE_DIR=${AECT_SAVE_DIR}"

run_one() {  # run_one <tag>: one training, with its own usage log
  local tag=$1 seed=${1##*_seed}
  (
    source spark/monitor.sh
    [ "${DRY_RUN:-0}" = "1" ] || spark_monitor_start "${tag}" "${LOG_DIR}/${tag}.log"
    SPARK_JOB_NAME=${tag} SEEDS_EM=${seed} ONLY=${tag} GPU=0 spark_exec bash ./run_revision_train.sh
  ) > "spark_logs/${tag}.out" 2>&1
}

mkdir -p spark_logs
rc=0
declare -A pid_tag=()
for tag in ${TAGS}; do
  while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do
    wait -n || rc=1
  done
  echo "[$(date -Iseconds)] start ${tag} (log: ${LOG_DIR}/${tag}.log, spark_logs/${tag}.out)"
  run_one "${tag}" &
  pid_tag[$!]=${tag}
  [ "${DRY_RUN:-0}" = "1" ] || sleep 60   # stagger start-up (dataset scan, model build)
done
for p in "${!pid_tag[@]}"; do
  if wait "$p"; then echo "[$(date -Iseconds)] done ${pid_tag[$p]}"
  else echo "[$(date -Iseconds)] FAILED ${pid_tag[$p]} (see spark_logs/${pid_tag[$p]}.out)"; rc=1; fi
done
for tag in ${TAGS}; do echo "== ${tag}"; tail -n 12 "spark_logs/${tag}.out" || true; done
echo "Test only epoch ${FINAL_EPOCH} of each run. Usage logs: spark_runs/"
exit ${rc}
