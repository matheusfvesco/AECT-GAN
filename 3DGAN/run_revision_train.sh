#!/usr/bin/env bash
# Revision (Reviewer 2, point 2): retrain C, E and M with several seeds.
# Plan: 3 seeds for E and M, 1 for C (7 runs). Override any variable from the
# environment, e.g.  SEEDS_EM="0 1 2" GPU=0 bash run_revision_train.sh
#
# TODO(confirm with Matheus): dataroot/datasetfile of model M. The values below
# come from run_all_test.sh (the "mixed" test) because run_all_train.sh has no
# training command for M.
set -euo pipefail

GPU=${GPU:-0}
SEEDS_EM=${SEEDS_EM:-"0 1 2"}
SEEDS_C=${SEEDS_C:-"0"}
YML=${YML:-./experiment/multiview2500/d2_multiview2500.yml}
COMMON="--ymlpath=${YML} --gpu=${GPU} --dataset=train --data=data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN --dataset_class=align_ct_xray_views_std --model_class=MultiView-AECT-GAN"

# Model C: original simulated set (1,018 pairs)
ROOT_C=${ROOT_C:-./data/LIDC-HDF5-256}
LIST_C=${LIST_C:-./data/train.txt}
# Model E: extended simulated set (2,228 pairs)
ROOT_E=${ROOT_E:-./data/GAN-dataset-complete-clipped-shifted}
LIST_E=${LIST_E:-./data/synthetic_train.txt}
# Model M: 2,026 simulated + 202 real pairs
ROOT_M=${ROOT_M:-./data/GAN-dataset-complete-clipped-shifted-real_mixed}
LIST_M=${LIST_M:-./data/mixed_train.txt}

for s in ${SEEDS_C}; do
  python train.py ${COMMON} --dataroot=${ROOT_C} --datasetfile=${LIST_C} --tag=rev_C_seed${s} --seed=${s}
done
for s in ${SEEDS_EM}; do
  python train.py ${COMMON} --dataroot=${ROOT_E} --datasetfile=${LIST_E} --tag=rev_E_seed${s} --seed=${s}
  python train.py ${COMMON} --dataroot=${ROOT_M} --datasetfile=${LIST_M} --tag=rev_M_seed${s} --seed=${s}
done
