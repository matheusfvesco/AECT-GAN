#!/usr/bin/env bash
# Acceptance test for Asana M01.5: a short training run twice with the same seed
# must give the same losses, and run.json must be written.
#
# Trains 1 epoch on the first N_CASES cases of the list, twice, with --seed and
# --deterministic, then compares the per-epoch losses stored in run.json.
#
# Usage:
#   DATAROOT=./data/<dataset> LIST=./data/splits_rev1/mixed_train.txt GPU=0 bash check_determinism.sh
set -euo pipefail
cd "$(dirname "$0")"

DATAROOT=${DATAROOT:?set DATAROOT to a processed dataset folder}
LIST=${LIST:-./data/splits_rev1/mixed_train.txt}
N_CASES=${N_CASES:-8}
SEED=${SEED:-1}
GPU=${GPU:-0}
YML=${YML:-./experiment/multiview2500/d2_multiview2500.yml}
MODEL_DATA=data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN
TMP=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}

head -n "${N_CASES}" "${LIST}" > "${TMP}/subset.txt"
# 1 epoch, saving it, otherwise the same YAML
sed -e 's/^\(\s*niter:\).*/\1 1/' -e 's/^\(\s*niter_decay:\).*/\1 0/' \
    -e 's/^\(\s*save_epoch_freq:\).*/\1 1/' "${YML}" > "${TMP}/smoke.yml"

for i in 1 2; do
  python -u train.py --ymlpath="${TMP}/smoke.yml" --gpu="${GPU}" --dataset=train \
    --data=${MODEL_DATA} --dataset_class=align_ct_xray_views_std \
    --model_class=MultiView-AECT-GAN --dataroot="${DATAROOT}" \
    --datasetfile="${TMP}/subset.txt" --tag="determinism_check_${i}" \
    --seed="${SEED}" --deterministic > "${TMP}/run${i}.log" 2>&1
done

python - <<EOF
import json, sys
import re
paths = []
for i in (1, 2):
    log = open("${TMP}/run%d.log" % i).read()
    m = re.findall(r"Run metadata saved to (\S+)", log)
    if not m:
        sys.exit("run.json not found; see ${TMP}/run%d.log" % i)
    paths.append(m[-1])
a, b = (json.load(open(p)) for p in paths)
if not (a.get("finished") and b.get("finished")):
    sys.exit("a run did not finish; see logs in ${TMP}")
same = a["D_loss_per_epoch"] == b["D_loss_per_epoch"] and a["G_loss_per_epoch"] == b["G_loss_per_epoch"]
print("run 1:", a["D_loss_per_epoch"], a["G_loss_per_epoch"])
print("run 2:", b["D_loss_per_epoch"], b["G_loss_per_epoch"])
print("checkpoints run 1:", a["checkpoints"])
print("checkpoints run 2:", b["checkpoints"])
print("SAME LOSSES" if same else "LOSSES DIFFER")
sys.exit(0 if same else 1)
EOF
