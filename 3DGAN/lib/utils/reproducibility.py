# ------------------------------------------------------------------------------
# Reproducibility helpers for the revision (Asana M01).
#
# Reviewer 2, point 2: "GAN training varies between runs. Please repeat
# training with several seeds". To make each run repeatable we seed every RNG
# the training touches (python `random`, used by the models' random crop of the
# LPIPS patch; numpy, used by the 3D augmentations; torch CPU/CUDA) and the
# DataLoader workers, and we write a metadata file next to the checkpoints.
# ------------------------------------------------------------------------------

import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch


def set_seed(seed, deterministic=False):
    """Seed python, numpy and torch.

    deterministic=True also asks cuDNN/torch for deterministic kernels. This is
    slower and some 3D ops (e.g. ConvTranspose3d backward) have no deterministic
    CUDA kernel, so we use warn_only instead of failing the run.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Needed by cuBLAS for deterministic matmuls (CUDA >= 10.2).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def seed_worker(worker_id):
    """DataLoader worker_init_fn: derive numpy/random seeds from torch's.

    torch gives each worker base_seed + worker_id; without this, numpy-based
    augmentations would repeat the same random stream in every worker.
    """
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def _git(args, cwd):
    try:
        return (
            subprocess.check_output(["git"] + args, cwd=cwd, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return None


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # classes (e.g. data_augmentation) and other objects: keep their name
    return getattr(obj, "__name__", repr(obj))


def write_run_metadata(out_dir, opt, extra=None, filename="run_metadata.json"):
    """Save the merged config, seed, git commit and library versions of a run."""
    os.makedirs(out_dir, exist_ok=True)
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    meta = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "command": " ".join(sys.argv),
        "git_commit": _git(["rev-parse", "HEAD"], repo_dir),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir),
        "git_dirty": bool(_git(["status", "--porcelain"], repo_dir)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "config": _to_jsonable(dict(opt)),
    }
    if extra:
        meta.update(_to_jsonable(extra))
    path = os.path.join(out_dir, filename)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return path
