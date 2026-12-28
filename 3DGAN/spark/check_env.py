"""Check that this environment can train AECT-GAN on a DGX Spark (GB10).

Run from 3DGAN/ inside the training environment (setup_spark.sh does it):
    python spark/check_env.py                 # all checks
    python spark/check_env.py --dataroot DIR --list FILE   # also read 2 real cases
    python spark/check_env.py --allow-cpu     # only imports/API (machine without GPU)

Exit code 0 = every check passed. Each line says PASS, WARN or FAIL.
"""

import argparse
import importlib
import os
import platform
import sys
import tempfile
import time

results = []


def report(status, name, detail=""):
    results.append(status)
    print(f"[{status}] {name}{': ' + detail if detail else ''}", flush=True)


def check(name, fn):
    try:
        detail = fn()
        report("PASS", name, detail or "")
    except Exception as exc:  # noqa: BLE001 - report every failure and go on
        report("FAIL", name, f"{type(exc).__name__}: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-cpu", action="store_true", help="no GPU here: skip the CUDA checks")
    ap.add_argument("--dataroot", help="processed dataset folder (<case>/ct_xray_data.h5)")
    ap.add_argument("--list", help="case list for --dataroot (e.g. data/splits_rev1/mixed_train.txt)")
    args = ap.parse_args()
    sys.path.insert(0, os.getcwd())

    print("python", sys.version.split()[0], "| machine", platform.machine(), "| host", platform.node())
    if platform.machine() not in ("aarch64", "arm64"):
        report("WARN", "architecture", f"{platform.machine()} (DGX Spark is aarch64)")

    import torch
    import torchvision

    print("torch", torch.__version__, "| torchvision", torchvision.__version__,
          "| CUDA build", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())

    for mod in ["numpy", "scipy", "h5py", "IPython", "skimage", "cv2", "easydict", "yaml",
                "dominate", "tensorboardX", "torchmetrics", "matplotlib", "tqdm", "pandas"]:
        check(f"import {mod}", lambda m=mod: getattr(importlib.import_module(m), "__version__", "ok"))

    # APIs this repo uses that changed in recent torch/torchvision releases
    def tv_pretrained_kw():
        # lib/model/lpips/pretrained_networks.py calls tv.vgg16(pretrained=...)
        torchvision.models.vgg16(pretrained=False)
        return "tv.vgg16(pretrained=...) still accepted"

    check("torchvision pretrained= keyword", tv_pretrained_kw)

    def torch_load_ckpt():
        # base_model.load_networks: torch.load(path) without weights_only.
        # torch >= 2.6 defaults to weights_only=True; our checkpoints only hold
        # tensors + int/float, which weights_only allows.
        d = {"iters": 10, "epoch": 90, "lr": 2e-4,
             "state_dict": torch.nn.Conv3d(1, 2, 3).state_dict()}
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "90_net_G.pth")
            torch.save(d, p)
            back = torch.load(p)
        assert back["epoch"] == 90 and "weight" in back["state_dict"]
        return "checkpoint dict loads with the default weights_only"

    check("torch.load of a checkpoint in our format", torch_load_ckpt)

    def vgg_cache():
        hub = torch.hub.get_dir()
        ckpt = os.path.join(hub, "checkpoints")
        files = os.listdir(ckpt) if os.path.isdir(ckpt) else []
        vgg = [f for f in files if f.startswith("vgg16")]
        if not vgg:
            raise FileNotFoundError(f"no vgg16 weights in {ckpt}; run spark/setup_spark.sh (needs internet)")
        return f"{vgg[0]} in {ckpt}"

    check("VGG16 weights cached (TORCH_HOME)", vgg_cache)

    def lpips_weights():
        path = os.path.join("lib", "model", "lpips", "weights", "v0.1", "vgg.pth")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path

    check("LPIPS linear weights in repo", lpips_weights)

    if not torch.cuda.is_available():
        report("WARN" if args.allow_cpu else "FAIL", "CUDA available", "no GPU visible to torch")
    else:
        dev = torch.device("cuda:0")
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        arches = torch.cuda.get_arch_list()
        report("PASS", "CUDA device", f"{name}, sm_{cap[0]}{cap[1]}, arch list {arches}")
        if cap[0] >= 12 and not any(a.startswith(("sm_12", "compute_12")) for a in arches):
            report("WARN", "sm_12x kernels", "this torch build has no sm_120/121 kernels; use the NGC image")
        free, total = torch.cuda.mem_get_info()
        report("PASS", "GPU memory (unified on GB10)", f"{free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")

        def train_step():
            # Small stand-in for the 3D generator/discriminator: conv3d,
            # transposed conv3d, instance norm, trilinear upsample, with the
            # same deterministic settings as train.py --deterministic.
            from lib.utils.reproducibility import set_seed
            set_seed(1, True)
            torch.manual_seed(1)
            net = torch.nn.Sequential(
                torch.nn.Conv3d(1, 32, 3, padding=1), torch.nn.InstanceNorm3d(32), torch.nn.ReLU(),
                torch.nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1), torch.nn.ReLU(),
                torch.nn.Upsample(scale_factor=0.5, mode="trilinear", align_corners=False),
                torch.nn.Conv3d(16, 1, 3, padding=1),
            ).to(dev)
            opt = torch.optim.Adam(net.parameters(), lr=2e-4, betas=(0.5, 0.99))
            x = torch.randn(2, 1, 64, 64, 64, device=dev)
            losses = []
            t0 = time.time()
            for _ in range(5):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(net(x), x)
                loss.backward()
                opt.step()
                losses.append(loss.item())
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            return f"5 steps in {time.time() - t0:.2f}s, peak {peak:.2f} GiB, losses {losses[0]:.4f}->{losses[-1]:.4f}"

        check("3D conv forward/backward on GPU (deterministic)", train_step)

        def lpips_on_gpu():
            # lib/model/mul_AECT_GAN.py builds this at import, on the GPU
            from lib.model.lpips import PerceptualLoss
            p = PerceptualLoss(model="net-lin", net="vgg", use_gpu=True)
            a = torch.rand(1, 3, 64, 64, device=dev) * 2 - 1
            return f"LPIPS(a, a) = {p(a, a).item():.4f}"

        check("LPIPS/VGG perceptual loss on GPU", lpips_on_gpu)

    if args.dataroot:
        def read_cases():
            import h5py
            import numpy as np
            names = [l.strip() for l in open(args.list) if l.strip()] if args.list else sorted(os.listdir(args.dataroot))
            out = []
            missing = [n for n in names if not os.path.isfile(os.path.join(args.dataroot, n, "ct_xray_data.h5"))]
            for n in names[:2]:
                with h5py.File(os.path.join(args.dataroot, n, "ct_xray_data.h5"), "r") as f:
                    out.append(f"{n}: ct {f['ct'].shape} {f['ct'].dtype}, xray1 {f['xray1'].shape}, xray2 {f['xray2'].shape}")
                    np.asarray(f["ct"])
            if missing:
                raise FileNotFoundError(f"{len(missing)} of {len(names)} cases in the list have no .h5, e.g. {missing[:3]}")
            return f"{len(names)} cases found; " + "; ".join(out)

        check(f"dataset {args.dataroot}", read_cases)

    n_fail = results.count("FAIL")
    n_warn = results.count("WARN")
    print(f"\n{len(results)} checks: {n_fail} FAIL, {n_warn} WARN")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
