#!/usr/bin/env bash
# One-time setup of the AECT-GAN training environment on a DGX Spark.
# Run on the Spark itself, from anywhere, with internet access:
#
#   bash 3DGAN/spark/setup_spark.sh                  # Docker + NGC PyTorch (default)
#   SPARK_MODE=venv bash 3DGAN/spark/setup_spark.sh  # no Docker: venv + cu130 wheels
#   ROOT_M=/data/D14_M bash 3DGAN/spark/setup_spark.sh   # also read 2 cases of a dataset
#
# Steps: host checks (arch, GPU, driver, disk, memory) -> build the image or
# venv -> download VGG16 weights into TORCH_HOME -> spark/check_env.py.
# Everything it prints goes to spark_logs/setup_<date>.log too.
set -uo pipefail
source "$(dirname "$0")/common.sh"
MIN_FREE_GB=${MIN_FREE_GB:-300}
LOG=${GAN_DIR}/spark_logs/setup_$(date +%Y%m%d_%H%M%S).log
mkdir -p "$(dirname "${LOG}")"
exec > >(tee -a "${LOG}") 2>&1

fail=0
ok()   { echo "[ OK ] $*"; }
warn() { echo "[WARN] $*"; }
bad()  { echo "[FAIL] $*"; fail=1; }

echo "== host checks ($(date -Iseconds), $(hostname))"
[ "$(uname -m)" = "aarch64" ] && ok "arch aarch64" || warn "arch $(uname -m): this script is meant for the DGX Spark (aarch64)"
[ -r /etc/dgx-release ] && ok "$(grep -h DGX_SWBUILD_VERSION /etc/dgx-release | tail -1)" || warn "no /etc/dgx-release (not DGX OS?)"
if command -v nvidia-smi >/dev/null; then
  ok "GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
  nvidia-smi | grep -m1 "CUDA Version" || true
else
  bad "nvidia-smi not found"
fi
ok "memory: $(free -g | awk '/^Mem/ {print $2 " GiB total, " $7 " GiB available"}') (CPU and GPU share it on GB10)"
for d in "${GAN_DIR}" "${AECT_SAVE_DIR%/*}" ${ROOT_E:-} ${ROOT_M:-}; do
  [ -d "$d" ] || continue
  free_gb=$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9)
  if [ "${free_gb}" -lt "${MIN_FREE_GB}" ]; then
    warn "only ${free_gb} GB free on $(df --output=target "$d" | tail -1) ($d); plan: ~30 GB image + ~215 GB datasets (unpacked) + ~5 GB checkpoints per run"
  else
    ok "${free_gb} GB free on $(df --output=target "$d" | tail -1) ($d)"
  fi
done
command -v git >/dev/null && ok "repo at $(git -C "${REPO_DIR}" rev-parse --short HEAD) ($(git -C "${REPO_DIR}" rev-parse --abbrev-ref HEAD))" || warn "git not found"
[ -s "${GAN_DIR}/lib/model/lpips/weights/v0.1/vgg.pth" ] || bad "lib/model/lpips/weights/v0.1/vgg.pth missing (git lfs?)"

echo "== environment (${SPARK_MODE})"
if [ "${SPARK_MODE}" = "venv" ]; then
  PYBIN=${PYBIN:-python3}
  "${PYBIN}" -m venv "${VENV}" || bad "python venv failed (apt install python3-venv?)"
  "${VENV}/bin/pip" install --upgrade pip
  # PyTorch's own aarch64 CUDA 13.0 wheels (match DGX OS CUDA 13.0 driver).
  "${VENV}/bin/pip" install torch torchvision --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}" \
    || bad "torch cu130 wheels did not install"
  "${VENV}/bin/pip" install -r "${SPARK_DIR}/requirements_spark.txt" || bad "extra packages did not install"
  "${VENV}/bin/pip" freeze > "${GAN_DIR}/spark_logs/pip_freeze_venv.txt"
else
  if ! command -v docker >/dev/null; then
    bad "docker not found; ask the lab, or use SPARK_MODE=venv"
  elif ! docker info >/dev/null 2>&1; then
    bad "cannot talk to Docker as $(whoami): ask to be added to the 'docker' group (sudo usermod -aG docker $(whoami)), or use SPARK_MODE=venv"
  else
    ok "docker $(docker --version | awk '{print $3}' | tr -d ,) / nvidia-ctk $(nvidia-ctk --version 2>/dev/null | head -1 | awk '{print $NF}')"
    docker build ${NGC_TAG:+--build-arg NGC_TAG=${NGC_TAG}} -f "${SPARK_DIR}/Dockerfile" -t "${IMAGE}" "${SPARK_DIR}" \
      || bad "docker build failed"
    docker run --rm "${IMAGE}" cat /opt/aect-pip-freeze.txt > "${GAN_DIR}/spark_logs/pip_freeze_image.txt" 2>/dev/null || true
  fi
fi
[ "${fail}" = 0 ] || { echo "Setup stopped: fix the FAIL lines above. Log: ${LOG}"; exit 1; }

echo "== VGG16 weights -> ${TORCH_HOME} (training runs offline after this)"
spark_exec python - <<'PY' || bad "VGG16 download failed"
import torch, torchvision
torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1)
print("VGG16 cached in", torch.hub.get_dir())
PY

echo "== spark/check_env.py"
DATA_ARGS=()
if [ -n "${ROOT_M:-}" ]; then DATA_ARGS=(--dataroot "${ROOT_M}" --list "${LIST_M:-data/splits_rev1/mixed_train.txt}")
elif [ -n "${ROOT_E:-}" ]; then DATA_ARGS=(--dataroot "${ROOT_E}" --list "${LIST_E:-data/splits_rev1/synthetic_train.txt}"); fi
spark_exec python spark/check_env.py "${DATA_ARGS[@]}" || fail=1

if [ "${fail}" = 0 ]; then
  echo "Setup OK. Next: spark/smoke_spark.sh (needs a dataset). Log: ${LOG}"
else
  echo "Setup finished with failures. Log: ${LOG}"
  exit 1
fi
