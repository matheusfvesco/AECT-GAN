#!/usr/bin/env bash
# First runs on the DGX Spark, before the 6 real trainings.
#
#   1) Reproducibility (Asana M01.5): check_determinism.sh in the Spark
#      environment, 1 epoch on N_CASES cases, twice; must print SAME LOSSES.
#   2) Speed and memory: 1 epoch of one run alone, then of two runs at once
#      (PARALLEL=2 in train_spark.sh), to decide how many runs share the GPU.
#
#   DATAROOT=/data/D14_M LIST=./data/splits_rev1/mixed_train.txt bash spark/smoke_spark.sh
#   # before the real data arrives (timing only, not results):
#   python spark/make_fake_dataset.py /tmp/aect_fake --cases 32
#   DATAROOT=/tmp/aect_fake LIST=/tmp/aect_fake/list.txt bash spark/smoke_spark.sh
#
# Usage logs: spark_runs/smoke_*; checkpoints go to a throwaway AECT_SAVE_DIR.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "${GAN_DIR}"
export DATAROOT=${DATAROOT:?set DATAROOT to a processed dataset folder}
export LIST=${LIST:-./data/splits_rev1/mixed_train.txt}
export N_CASES=${N_CASES:-8}
export AECT_SAVE_DIR=${SMOKE_SAVE_DIR:-${GAN_DIR}/save_models_smoke}
export HF_HUB_OFFLINE=1 TORCH_HUB_OFFLINE=1
TIMING_CASES=${TIMING_CASES:-32}
mkdir -p logs/revision spark_logs
source spark/monitor.sh

echo "== 1) determinism (${N_CASES} cases, 1 epoch, twice)"
spark_monitor_start smoke_determinism
SPARK_JOB_NAME=smoke-det spark_exec bash ./check_determinism.sh | tee spark_logs/smoke_determinism.txt
spark_monitor_stop 0; trap - EXIT

echo "== 2) speed: 1 epoch on ${TIMING_CASES} cases, 1 run alone, then 2 at once"
TMP=$(mktemp -d "${GAN_DIR}/spark_logs/smoke_XXXX")
head -n "${TIMING_CASES}" "${LIST}" > "${TMP}/subset.txt"
sed -e 's/^\(\s*niter:\).*/\1 1/' -e 's/^\(\s*niter_decay:\).*/\1 0/' \
    -e 's/^\(\s*save_epoch_freq:\).*/\1 1/' ./experiment/multiview2500/d2_multiview2500.yml > "${TMP}/smoke.yml"
one() {  # one <tag>
  spark_exec python -u train.py --ymlpath="${TMP}/smoke.yml" --gpu=0 --dataset=train \
    --data=data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN --dataset_class=align_ct_xray_views_std \
    --model_class=MultiView-AECT-GAN --dataroot="${DATAROOT}" --datasetfile="${TMP}/subset.txt" \
    --tag="$1" --seed=1 --deterministic > "${TMP}/$1.log" 2>&1
}
spark_monitor_start smoke_speed_1run "${TMP}/speed_single.log"
SPARK_JOB_NAME=smoke-1 one speed_single
spark_monitor_stop 0; trap - EXIT
spark_monitor_start smoke_speed_2runs "${TMP}/speed_pair_a.log"
SPARK_JOB_NAME=smoke-2a one speed_pair_a & a=$!
SPARK_JOB_NAME=smoke-2b one speed_pair_b & b=$!
wait $a; wait $b
spark_monitor_stop 0; trap - EXIT
for t in speed_single speed_pair_a speed_pair_b; do
  echo "${t}: $(grep -m1 -oE 'End of epoch.*' "${TMP}/${t}.log" || echo 'no epoch line, see log')"
done
echo "If one epoch of a pair takes clearly less than 2x the single run, PARALLEL=2 pays off."
echo "Logs: ${TMP} and spark_runs/smoke_*"
