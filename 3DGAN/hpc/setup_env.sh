#!/usr/bin/env bash
# Prepare the training environment on a Linux x86_64 HPC (run once, on a login
# node with internet). Compute nodes often have no internet, so this also
# downloads the torchvision VGG16 weights used by the perceptual loss
# (lib/model/mul_AECT_GAN.py builds PerceptualLoss(net='vgg') at import time).
#
# Usage (from 3DGAN/):
#   bash hpc/setup_env.sh                 # conda env from environment_dgx.yml
#   USE_VENV=1 bash hpc/setup_env.sh      # python -m venv + pip (no conda)
# Then, in every job:  export TORCH_HOME=<same path as below>
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_NAME=${ENV_NAME:-AECT-GAN-H100}
TORCH_HOME=${TORCH_HOME:-$PWD/.torch_cache}
export TORCH_HOME

if [ "${USE_VENV:-0}" = "1" ]; then
  VENV=${VENV:-$PWD/.venv}
  python3.10 -m venv "${VENV}"   # same Python as the DGX env
  "${VENV}/bin/pip" install --upgrade pip
  "${VENV}/bin/pip" install -r hpc/requirements_hpc.txt
  PY="${VENV}/bin/python"
else
  conda env create -n "${ENV_NAME}" -f environment_dgx.yml || conda env update -n "${ENV_NAME}" -f environment_dgx.yml
  PY="conda run -n ${ENV_NAME} python"
fi

${PY} - <<'PY'
import torch, torchvision
torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1)
print("torch", torch.__version__, "torchvision", torchvision.__version__)
print("VGG16 weights cached in", torch.hub.get_dir())
PY
echo "Use in jobs: export TORCH_HOME=${TORCH_HOME}"
