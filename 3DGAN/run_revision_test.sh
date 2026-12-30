#!/usr/bin/env bash
# M02 evaluation for the revision (Asana M02; mirrors run_revision_train.sh).
#
# Tests ONLY epoch FINAL_EPOCH (default 90, fixed a priori in M01.3) of each
# run, always on the revision splits (data/splits_rev1). The legacy
# run_all_test.sh / run_all_comparison.sh point at the OLD top-level lists
# (data/*_test.txt) and are for the manuscript only - do not use them here.
#
# Default matrix (paper directions: every model reconstructs the real test
# x-rays; plus each model on its own test list):
#   E_seedN: synthetic_test (own list, ROOT_E) + real_test (ROOT_R)
#   M_seedN: mixed_test     (own list, ROOT_M) + real_test (ROOT_R)
#   C (published AECT-GAN weight): real_test, synthetic_test, mixed_test
#   (SEEDS_C set: same three lists for each retrained C_seedN)
#
# Extra inter-dataset directions are opt-in (EXTRA=1):
#   E_seedN on mixed_test (ROOT_M) and M_seedN on synthetic_test (ROOT_E).
#
# Outputs: outputs/results/multiView_CTGAN/${MODEL_DATA}/<tag>/ (<case>.h5,
# metrics.tsv, sample_results.tsv), consumed by eval_revision.py ->
# stats_revision.py.
#
# Only thing left before running: point ROOT_E / ROOT_M / ROOT_R to the
# datasets regenerated in D14 (real x-rays included).
#
# Usage:
#   ROOT_E=./data/<E from D14> ROOT_M=./data/<M from D14> ROOT_R=./data/<R from D14> GPU=0 bash run_revision_test.sh
#   DRY_RUN=1 bash run_revision_test.sh            # only print the commands
#   ONLY=M_seed2_real bash run_revision_test.sh    # one run (also for a slurm array)
# Re-running skips complete outputs. Move partial outputs aside before retrying.
# If hpc-notify is installed (setup-hpc-notify.sh), each run sends one Telegram
# message (SUCCESS/FAILED, exit code, duration). Without it, nothing changes.
set -euo pipefail
cd "$(dirname "$0")"

GPU=${GPU:-0}
SEEDS_EM=${SEEDS_EM:-"1 2 3"}
SEEDS_C=${SEEDS_C:-""}                  # only if C was retrained (run_revision_train.sh SEEDS_C)
FINAL_EPOCH=${FINAL_EPOCH:-90}          # must stay equal to run_revision_train.sh
DRY_RUN=${DRY_RUN:-0}
ONLY=${ONLY:-}                          # run a single output tag, e.g. ONLY=M_seed2_real
EXTRA=${EXTRA:-0}                       # 1: also E on mixed_test and M on synthetic_test
HPC_NOTIFY=$(command -v hpc-notify 2>/dev/null || true)
SPLITS=${SPLITS:-./data/splits_rev1}
YML=${YML:-./experiment/multiview2500/d2_multiview2500.yml}
LOG_DIR=${LOG_DIR:-./logs/revision_test}
MODEL_DATA=data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN
MODEL_NAME=multiView_CTGAN
# checkpoints written by run_revision_train.sh (AECT_SAVE_DIR may move them to scratch)
CKPT_ROOT=${AECT_SAVE_DIR:-./save_models}

# Datasets from D14 (TODO: fill in when D14 is done)
ROOT_E=${ROOT_E:-./data/D14_E_TODO}                     # synthetic x-rays
ROOT_M=${ROOT_M:-./data/D14_M_TODO}                     # mixed x-rays
ROOT_R=${ROOT_R:-./data/D14_R_TODO}                     # real x-rays (all real_test evals)
C_CKPT=${C_CKPT:-./save_models/${MODEL_NAME}/${MODEL_DATA}/d2_multiview2500/checkpoint}
# Optional sanity check of C on the data it was trained for (AECT-GAN/X2CT original
# preprocessing, original split data/test.txt, 102 LIDC cases). Not paired with E/M.
ROOT_ORIG=${ROOT_ORIG:-}                # original AECT-GAN dataset (empty: skip)
LIST_ORIG=${LIST_ORIG:-./data/test.txt}
C_FORK_CKPT=${C_FORK_CKPT:-}            # C retrained by us on the original data (empty: skip)
OUT=outputs/results/${MODEL_NAME}/${MODEL_DATA}

LIST_SYN=${SPLITS}/synthetic_test.txt
LIST_MIX=${SPLITS}/mixed_test.txt
LIST_REAL=${SPLITS}/real_test.txt

ckpt() {  # ckpt <train_tag>
  echo "${CKPT_ROOT}/${MODEL_NAME}/${MODEL_DATA}/${1}/checkpoint"
}

mkdir -p "${LOG_DIR}"

# protocol written before any evaluation starts
{
  echo "date: $(date -Iseconds)"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "final_epoch: ${FINAL_EPOCH}"
  echo "seeds_EM: ${SEEDS_EM}"
  echo "seeds_C: ${SEEDS_C:-none (published weight)}"
  echo "extra: ${EXTRA}"
  printf 'roots: synthetic=%s mixed=%s real=%s\n' "${ROOT_E}" "${ROOT_M}" "${ROOT_R}"
  echo "splits (test lists):"
  for f in "${LIST_SYN}" "${LIST_MIX}" "${LIST_REAL}"; do
    md5sum "$f"
  done
  echo "checkpoints:"
  echo "  C: ${C_CKPT}"
  [ -n "${C_FORK_CKPT}" ] && echo "  Cfork: ${C_FORK_CKPT}"
  [ -n "${ROOT_ORIG}" ] && echo "original data: ${ROOT_ORIG} ($(md5sum < "${LIST_ORIG}" | cut -c1-32) ${LIST_ORIG})"
  for s in ${SEEDS_C}; do
    echo "  C_seed${s}: $(ckpt "C_seed${s}")"
  done
  for s in ${SEEDS_EM}; do
    echo "  E_seed${s}: $(ckpt "E_seed${s}")"
    echo "  M_seed${s}: $(ckpt "M_seed${s}")"
  done
} > "${LOG_DIR}/protocol_test_${ONLY:-all}.txt"
cat "${LOG_DIR}/protocol_test_${ONLY:-all}.txt"

matched=0
run() {  # run <out_tag> <ckpt_dir> <dataroot> <testlist> <seed>
  local tag=$1 ckpt=$2 root=$3 list=$4 seed=$5
  if [ -n "${ONLY}" ] && [ "${ONLY}" != "${tag}" ]; then return; fi
  matched=1
  local -a cmd=(python -u test.py "--ymlpath=${YML}" "--gpu=${GPU}" --dataset=test
    "--data=${MODEL_DATA}" --dataset_class=align_ct_xray_views_std
    --model_class=MultiView-AECT-GAN "--dataroot=${root}" "--datasetfile=${list}"
    "--tag=${tag}" "--check_point=${FINAL_EPOCH}" "--seed=${seed}" "--load_path=${ckpt}")
  printf '[%s] %s:' "$(date -Iseconds)" "${tag}"
  printf ' %q' "${cmd[@]}"
  printf '\n'
  if [ "${DRY_RUN}" = "1" ]; then return; fi
  if [ ! -d "${root}" ]; then
    echo "ERROR: dataroot ${root} not found (set ROOT_E / ROOT_M / ROOT_R to the D14 datasets)" >&2
    exit 1
  fi
  if [ ! -s "${list}" ]; then
    echo "ERROR: test list ${list} is missing or empty" >&2
    exit 1
  fi
  local weights="${ckpt}/${FINAL_EPOCH}/${FINAL_EPOCH}_net_G.pth"
  if [ ! -s "${weights}" ]; then
    echo "ERROR: generator checkpoint ${weights} is missing or empty" >&2
    exit 1
  fi
  if [ -e "${OUT}/${tag}" ]; then
    local count=0 prediction
    for prediction in "${OUT}/${tag}"/*.h5; do
      if [ -s "${prediction}" ]; then count=$((count + 1)); fi
    done
    if [ -s "${OUT}/${tag}/sample_results.tsv" ] && [ "${count}" -eq "$(awk 'END { print NR }' "${list}")" ]; then
      echo "SKIP: ${OUT}/${tag} already has results for ${count} cases"
      return 0
    fi
    echo "ERROR: incomplete output in ${OUT}/${tag}; move it aside before retrying" >&2
    exit 1
  fi
  if [ -n "${HPC_NOTIFY}" ]; then
    "${HPC_NOTIFY}" "${tag}" "${cmd[@]}" > "${LOG_DIR}/${tag}.log" 2>&1
  else
    "${cmd[@]}" > "${LOG_DIR}/${tag}.log" 2>&1
  fi
}

for s in ${SEEDS_EM}; do
  run "E_seed${s}_syn"  "$(ckpt "E_seed${s}")" "${ROOT_E}" "${LIST_SYN}" "${s}"
  run "E_seed${s}_real" "$(ckpt "E_seed${s}")" "${ROOT_R}" "${LIST_REAL}" "${s}"
  run "M_seed${s}_mix"  "$(ckpt "M_seed${s}")" "${ROOT_M}" "${LIST_MIX}" "${s}"
  run "M_seed${s}_real" "$(ckpt "M_seed${s}")" "${ROOT_R}" "${LIST_REAL}" "${s}"
  if [ "${EXTRA}" = "1" ]; then
    run "E_seed${s}_mix" "$(ckpt "E_seed${s}")" "${ROOT_M}" "${LIST_MIX}" "${s}"
    run "M_seed${s}_syn" "$(ckpt "M_seed${s}")" "${ROOT_E}" "${LIST_SYN}" "${s}"
  fi
done

if [ -n "${SEEDS_C}" ]; then
  for s in ${SEEDS_C}; do
    run "C_seed${s}_real" "$(ckpt "C_seed${s}")" "${ROOT_R}" "${LIST_REAL}" "${s}"
    run "C_seed${s}_syn"  "$(ckpt "C_seed${s}")" "${ROOT_E}" "${LIST_SYN}" "${s}"
    run "C_seed${s}_mix"  "$(ckpt "C_seed${s}")" "${ROOT_M}" "${LIST_MIX}" "${s}"
  done
else
  run "C_real" "${C_CKPT}" "${ROOT_R}" "${LIST_REAL}" 0
  run "C_syn"  "${C_CKPT}" "${ROOT_E}" "${LIST_SYN}" 0
  run "C_mix"  "${C_CKPT}" "${ROOT_M}" "${LIST_MIX}" 0
fi
if [ -n "${C_FORK_CKPT}" ]; then
  run "Cfork_real" "${C_FORK_CKPT}" "${ROOT_R}" "${LIST_REAL}" 0
  run "Cfork_syn"  "${C_FORK_CKPT}" "${ROOT_E}" "${LIST_SYN}" 0
  run "Cfork_mix"  "${C_FORK_CKPT}" "${ROOT_M}" "${LIST_MIX}" 0
fi
if [ -n "${ROOT_ORIG}" ]; then
  run "C_orig" "${C_CKPT}" "${ROOT_ORIG}" "${LIST_ORIG}" 0
  [ -n "${C_FORK_CKPT}" ] && run "Cfork_orig" "${C_FORK_CKPT}" "${ROOT_ORIG}" "${LIST_ORIG}" 0
fi

if [ "${matched}" = 0 ]; then
  echo "ERROR: no evaluation matches ONLY=${ONLY}" >&2
  exit 1
fi

echo "Results: ${OUT}/<tag> (see REVISION.md for per-case metrics and statistics)."
