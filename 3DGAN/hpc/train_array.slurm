#!/bin/bash
# M02 trainings on a SLURM cluster: one array task per run (E/M x seeds 1-3).
# Adjust the #SBATCH lines (partition, account, time) to the Einstein HPC.
#
# Submit from 3DGAN/:
#   export ROOT_E=/path/to/D14/E ROOT_M=/path/to/D14/M
#   export TORCH_HOME=$PWD/.torch_cache AECT_SAVE_DIR=/scratch/$USER/aect_save
#   sbatch hpc/train_array.slurm                # all 6 runs
#   sbatch --array=1 hpc/train_array.slurm      # only M_seed1
#
# GPU usage (nvidia-smi every 60 s), elapsed time and peak VRAM go to
# hpc_runs/<tag>_job<id>_<task>/ (see hpc/gpu_monitor.sh). After the run:
#   git add hpc_runs && git commit -m "HPC logs" && git push
#
# One run must fit in --time: resuming with --check_point reloads the weights
# but not the optimizer/RNG state, so a resumed run is not bit-reproducible.
#SBATCH --job-name=aect-m02
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/revision/slurm_%A_%a.out
##SBATCH --partition=<gpu partition>
##SBATCH --account=<project>
set -euo pipefail

# sbatch runs a copy of this file from a spool dir, so use the submit dir
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs/revision

TAGS=(E_seed1 M_seed1 E_seed2 M_seed2 E_seed3 M_seed3)
TAG=${TAGS[${SLURM_ARRAY_TASK_ID}]}

# environment: conda (default) or a venv made by hpc/setup_env.sh
# module load cuda/12.1   # only if the cluster needs it; the pip wheels bring CUDA
if [ -n "${VENV:-}" ]; then source "${VENV}/bin/activate"; else
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${ENV_NAME:-AECT-GAN-H100}"; fi
export TORCH_HOME=${TORCH_HOME:-$PWD/.torch_cache}
export HF_HUB_OFFLINE=1 TORCH_HUB_OFFLINE=1
export HDF5_USE_FILE_LOCKING=FALSE   # read-only .h5; avoids lock errors on Lustre/NFS

echo "host=$(hostname) tag=${TAG} gpu=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
source hpc/gpu_monitor.sh
gpu_monitor_start "${TAG}" "${LOG_DIR:-./logs/revision}/${TAG}.log"

# SLURM maps the allocated GPU to index 0
ONLY=${TAG} GPU=0 bash ./run_revision_train.sh
