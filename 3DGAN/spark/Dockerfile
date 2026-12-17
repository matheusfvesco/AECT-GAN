# Training image for AECT-GAN on an NVIDIA DGX Spark (GB10, aarch64, CUDA 13).
# The x86 environment of the old DGX/HPC (torch 2.5.1+cu121, environment_dgx.yml)
# has no aarch64/sm_121 build, so this starts from NVIDIA's NGC PyTorch
# container, which is published for arm64 (SBSA) and supports Blackwell.
#
# Build (from the repo root, on the Spark):
#   docker build -f 3DGAN/spark/Dockerfile -t aect-gan:spark 3DGAN/spark
# Another NGC tag:  --build-arg NGC_TAG=26.11-py3
ARG NGC_TAG=26.10-py3
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpl

COPY requirements_spark.txt /tmp/requirements_spark.txt
# Pin what the container already ships (torch, torchvision, numpy, ...) so pip
# cannot swap it for a PyPI wheel built without sm_121 kernels.
RUN pip list --format=freeze \
      | grep -iE '^(torch|torchvision|torchaudio|triton|numpy|scipy|pillow|opencv)[-_a-z]*==' \
      > /tmp/ngc-constraints.txt \
 && pip install -c /tmp/ngc-constraints.txt -r /tmp/requirements_spark.txt \
 && python -c "import cv2, h5py, IPython, skimage, easydict, dominate, tensorboardX, torchmetrics, yaml; print('extra packages OK')" \
 && pip list --format=freeze > /opt/aect-pip-freeze.txt

WORKDIR /workspace
