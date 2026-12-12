#!/bin/bash
# Short test run on the HPC (Asana M01.5 acceptance): 1 epoch on 8 cases, twice
# with the same seed; prints SAME LOSSES if training is reproducible there.
#
# Submit from 3DGAN/:
#   export DATAROOT=/path/to/dataset LIST=./data/splits_rev1/mixed_train.txt
#   sbatch hpc/smoke_test.slurm
# GPU usage and elapsed time go to hpc_runs/smoke_job<id>/ (hpc/gpu_monitor.sh).
#SBATCH --job-name=aect-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/revision/smoke_%j.out
##SBATCH --partition=<gpu partition>
##SBATCH --account=<project>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs/revision
if [ -n "${VENV:-}" ]; then source "${VENV}/bin/activate"; else
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${ENV_NAME:-AECT-GAN-H100}"; fi
export TORCH_HOME=${TORCH_HOME:-$PWD/.torch_cache}
export AECT_SAVE_DIR=${AECT_SAVE_DIR:-$PWD/save_models_smoke}
nvidia-smi --query-gpu=name,driver_version --format=csv || true
source hpc/gpu_monitor.sh
gpu_monitor_start smoke
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
GPU=0 bash ./check_determinism.sh
