#!/bin/bash
# Same M02 runs as hpc/train_array.slurm, but two runs share one GPU
# (one run of AECT-GAN, batch 2, uses ~32 GB of an 80 GB H100).
# Array task i runs the pair PAIRS[i] in parallel on the same GPU.
#
# Submit from 3DGAN/ (same exports as train_array.slurm):
#   sbatch hpc/train_pair.slurm                 # 3 jobs: seeds 1, 2, 3 (E and M each)
#   sbatch --array=0 hpc/train_pair.slurm       # only E_seed1 + M_seed1
#
# The two runs do not collide: each has its own tag, so its own checkpoint dir
# (<AECT_SAVE_DIR>/.../<tag>), training log (logs/revision/<tag>.log) and GPU log
# (hpc_runs/<tag>_job<id>_<task>/). The datasets are only read: the loader opens
# each .h5 in mode 'r' and closes it after each sample (lib/dataset/alignDataSetViews.py),
# and HDF5 lets any number of readers open a file at once; one run alone already
# reads with 6 DataLoader workers in parallel. HDF5_USE_FILE_LOCKING=FALSE only
# avoids lock errors on network filesystems (Lustre/NFS); it is not required.
# Running in parallel does not change the results (same seeds, deterministic ops);
# only the speed of each run.
#SBATCH --job-name=aect-m02-pair
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/revision/slurm_pair_%A_%a.out
##SBATCH --partition=<gpu partition>
##SBATCH --account=<project>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs/revision

PAIRS=("E_seed1 M_seed1" "E_seed2 M_seed2" "E_seed3 M_seed3")
read -r -a TAGS <<< "${PAIRS[${SLURM_ARRAY_TASK_ID}]}"

if [ -n "${VENV:-}" ]; then source "${VENV}/bin/activate"; else
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${ENV_NAME:-AECT-GAN-H100}"; fi
export TORCH_HOME=${TORCH_HOME:-$PWD/.torch_cache}
export HF_HUB_OFFLINE=1 TORCH_HUB_OFFLINE=1
export HDF5_USE_FILE_LOCKING=FALSE

echo "host=$(hostname) tags=${TAGS[*]} gpu=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

pids=()
for TAG in "${TAGS[@]}"; do
  (
    source hpc/gpu_monitor.sh
    gpu_monitor_start "${TAG}" "${LOG_DIR:-./logs/revision}/${TAG}.log"
    ONLY=${TAG} GPU=0 bash ./run_revision_train.sh
  ) > "logs/revision/slurm_pair_${TAG}.out" 2>&1 &
  pids+=($!)
  sleep 30   # stagger start-up (dataset scan, model build)
done

rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for TAG in "${TAGS[@]}"; do echo "== ${TAG}"; tail -n 15 "logs/revision/slurm_pair_${TAG}.out"; done
exit ${rc}
