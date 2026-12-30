#!/usr/bin/env bash
# M02 evaluation on the DGX Spark: run_revision_test.sh (test.py, epoch 90 only,
# splits_rev1 test lists) -> eval_revision.py (per-case metrics, LPIPS on GPU)
# -> stats_revision.py (seeds averaged per case, paired tests). Same code and
# options as REVISION.md, so results can be compared with runs made elsewhere.
#
# Needs (see spark/README.md):
#   * test cases only, sent with spark/send_test_subset.py, then
#     TEST_ONLY=1 bash spark/prepare_datasets.sh   (writes spark/datasets.env)
#   * epoch-90 generators from the HPC runs, in the layout train.py writes:
#     ${CKPT_ROOT}/multiView_CTGAN/data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN/<E_seedN|M_seedN>/checkpoint/90/90_net_G.pth
#   * C_CKPT: folder with 90/90_net_G.pth of the published AECT-GAN weight
#     (optional; without it the C rows are skipped)
#   * SPACING: voxel size in mm (D H W) of the 128^3 volumes, for HD95/ASSD/
#     volumes. Matheus (28/12): ~2.4 mm per axis after 1 mm resampling, crop and
#     resize; it varies a little per patient and axis, so HD95/ASSD/volumes in mm
#     are approximate (same factor for every model; Dice and % errors unaffected).
#     No default on purpose.
#
#   SEEDS_EM="1 2 3 4 5" SPACING="2.4 2.4 2.4" bash spark/eval_spark.sh        # everything
#   C_FORK_CKPT=dir      also C retrained on the original data (Cfork_*)
#   ROOT_ORIG=dir SPACING_ORIG="D H W"   also C/Cfork on the original AECT-GAN data,
#                        split data/test.txt (sanity check of the scale; not paired with E/M)
#   SPLIT=1/2 ... on dgx1 and SPLIT=2/2 ... on dgx2 to share the test.py runs
#   STEP=test | metrics | stats   to run one stage only
#   DRY_RUN=1                     print the plan
#   FLOW_TEST=1                   allow SPACING unset (1 mm) to try the pipeline,
#                                 e.g. with the OLD epoch-90 checkpoints; not results
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "${GAN_DIR}"
[ -f spark/datasets.env ] && [ -z "${ROOT_E:-}${ROOT_M:-}${ROOT_R:-}" ] && source spark/datasets.env

SEEDS_EM=${SEEDS_EM:-"1 2 3 4 5"}
STEP=${STEP:-all}
EXTRA=${EXTRA:-0}
FINAL_EPOCH=${FINAL_EPOCH:-90}
export CKPT_ROOT=${CKPT_ROOT:-${BIG_DIR}/ckpt_revision}
RES=${RES:-${BIG_DIR}/revision_results}
MODEL_DATA=data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN
OUT=outputs/results/multiView_CTGAN/${MODEL_DATA}
export HF_HUB_OFFLINE=1 TORCH_HUB_OFFLINE=1

if [ -z "${SPACING:-}" ]; then
  if [ "${FLOW_TEST:-0}" = "1" ]; then SPACING="1 1 1"; echo "FLOW_TEST: SPACING=1 1 1 (HD95/ASSD in voxels, not mm)"
  else echo "ERROR: set SPACING=\"D H W\" (mm per voxel of the 128^3 volumes; ask Matheus)" >&2; exit 1; fi
fi

[ "${DRY_RUN:-0}" = "1" ] || {
# predictions are big (gt + fake per case): keep them in ~/work, not in ~ (guide 18.3)
if [ ! -e outputs ] && [ "${BIG_DIR}" != "${GAN_DIR}" ]; then
  mkdir -p "${BIG_DIR}/outputs" && ln -s "${BIG_DIR}/outputs" outputs
fi
mkdir -p "${RES}"
}
mkdir -p spark_logs

# evaluation matrix, same tags as run_revision_test.sh
TAGS=""
for s in ${SEEDS_EM}; do
  TAGS+="E_seed${s}_syn E_seed${s}_real M_seed${s}_mix M_seed${s}_real "
  [ "${EXTRA}" = "1" ] && TAGS+="E_seed${s}_mix M_seed${s}_syn "
done
if [ -n "${C_CKPT:-}" ] && [ -s "${C_CKPT}/${FINAL_EPOCH}/${FINAL_EPOCH}_net_G.pth" ]; then
  TAGS+="C_real C_syn C_mix "
else
  echo "WARN: C_CKPT not set or without ${FINAL_EPOCH}/${FINAL_EPOCH}_net_G.pth: C rows skipped"
fi
# C retrained on the original data (Matheus' "Fork" weight), same test sets as C
if [ -n "${C_FORK_CKPT:-}" ] && [ -s "${C_FORK_CKPT}/${FINAL_EPOCH}/${FINAL_EPOCH}_net_G.pth" ]; then
  TAGS+="Cfork_real Cfork_syn Cfork_mix "
fi
# sanity check of C on its own data: original preprocessing + data/test.txt (102 cases)
if [ -n "${ROOT_ORIG:-}" ]; then
  [ -n "${SPACING_ORIG:-}" ] || { echo "ERROR: ROOT_ORIG needs SPACING_ORIG (mm per voxel of the ORIGINAL 128^3 volumes)" >&2; exit 1; }
  echo "${TAGS}" | grep -q "C_real" && TAGS+="C_orig "
  echo "${TAGS}" | grep -q "Cfork_real" && TAGS+="Cfork_orig "
  export ROOT_ORIG
fi
export C_FORK_CKPT=${C_FORK_CKPT:-}
if [ -n "${SPLIT:-}" ]; then
  k=${SPLIT%/*}; n=${SPLIT#*/}; i=0; mine=""
  for t in ${TAGS}; do [ $(( i % n )) -eq $(( k - 1 )) ] && mine+="$t "; i=$((i + 1)); done
  TAGS=${mine}
fi
echo "eval on $(hostname): ${TAGS}"
echo "CKPT_ROOT=${CKPT_ROOT} C_CKPT=${C_CKPT:-none} ROOT_E=${ROOT_E:-} ROOT_M=${ROOT_M:-} ROOT_R=${ROOT_R:-} SPACING=${SPACING}"

seed_of() { local t=${1#*_seed}; [ "$t" = "$1" ] && echo 0 || echo "${t%%_*}"; }
model_of() { echo "${1%%_*}"; }

if [ "${STEP}" = all ] || [ "${STEP}" = test ]; then
  for t in ${TAGS}; do
    # run_revision_test.sh skips complete outputs and stops on partial ones (57fdcec)
    echo "[$(date -Iseconds)] test.py ${t}"
    [ "${DRY_RUN:-0}" = "1" ] && { ONLY=$t DRY_RUN=1 SEEDS_EM="${SEEDS_EM}" EXTRA=${EXTRA} AECT_SAVE_DIR=${CKPT_ROOT} spark_exec bash ./run_revision_test.sh | tail -2; continue; }
    ONLY=$t SEEDS_EM="${SEEDS_EM}" EXTRA=${EXTRA} AECT_SAVE_DIR=${CKPT_ROOT} SPARK_JOB_NAME=test-$t \
      spark_exec bash ./run_revision_test.sh > "spark_logs/test_${t}.out" 2>&1 \
      || { echo "FAILED ${t}: see spark_logs/test_${t}.out and logs/revision_test/${t}.log"; exit 1; }
  done
fi

if [ "${STEP}" = all ] || [ "${STEP}" = metrics ]; then
  for t in ${TAGS}; do
    [ -s "${RES}/${t}.tsv" ] && { echo "skip metrics ${t}"; continue; }
    echo "[$(date -Iseconds)] eval_revision ${t}"
    [ "${DRY_RUN:-0}" = "1" ] && continue
    sp=${SPACING}; case $t in *_orig) sp=${SPACING_ORIG};; esac
    spark_exec python -u eval_revision.py --pred_dir "${OUT}/${t}" --model "$(model_of "$t")" --seed "$(seed_of "$t")" \
      --out "${RES}/${t}.tsv" --spacing ${sp} --lpips --gpu > "spark_logs/metrics_${t}.out" 2>&1 \
      || { echo "FAILED metrics ${t}: see spark_logs/metrics_${t}.out"; exit 1; }
  done
fi

if [ "${STEP}" = all ] || [ "${STEP}" = stats ]; then
  # one comparison per test set; models with all their seed tables present
  files() { local m=$1 set=$2 out="" s; if [ "${m#C}" != "$m" ]; then out="${RES}/${m}_${set}.tsv"
    else for s in ${SEEDS_EM}; do out+="${RES}/${m}_seed${s}_${set}.tsv,"; done; out=${out%,}; fi
    for f in ${out//,/ }; do [ -s "$f" ] || return 1; done; echo "$out"; }
  for set in real syn mix orig; do
    args=()
    case $set in real) models="E M C Cfork";; syn) models="E C Cfork";; mix) models="M C Cfork";; orig) models="C Cfork";; esac
    [ "${EXTRA}" = "1" ] && [ "$set" != orig ] && models="E M C Cfork"
    for m in $models; do f=$(files "$m" "$set") && args+=(--model "$m=$f"); done
    if [ "${#args[@]}" -lt 4 ]; then echo "stats ${set}: fewer than 2 models complete, skipped"; continue; fi
    echo "[$(date -Iseconds)] stats ${set}: ${args[*]}"
    [ "${DRY_RUN:-0}" = "1" ] && continue
    spark_exec python -u stats_revision.py "${args[@]}" --out_dir "${RES}/stats_${set}" --plots \
      > "spark_logs/stats_${set}.out" 2>&1 || { echo "FAILED stats ${set}: see spark_logs/stats_${set}.out"; exit 1; }
  done
  [ "${DRY_RUN:-0}" = "1" ] && exit 0
  {
    echo "date: $(date -Iseconds)"; echo "git: $(git rev-parse HEAD)"; echo "host: $(hostname)"
    echo "final_epoch: ${FINAL_EPOCH}"; echo "seeds_EM: ${SEEDS_EM}"; echo "spacing_mm: ${SPACING}"
    echo "flow_test: ${FLOW_TEST:-0}"; echo "ckpt_root: ${CKPT_ROOT}"; echo "c_ckpt: ${C_CKPT:-none}"
    echo "c_fork_ckpt: ${C_FORK_CKPT:-none}"; echo "root_orig: ${ROOT_ORIG:-none}"; echo "spacing_orig_mm: ${SPACING_ORIG:-none}"
    echo "lpips: vgg on GPU"; spark_exec python -c "import torch; print('torch', torch.__version__)"
  } > "${RES}/eval_protocol.txt"
  echo "Results: ${RES} (per-case .tsv, stats_*/), protocol: ${RES}/eval_protocol.txt"
fi
