"""Write a small random dataset in the training format, to time the Spark
before the real .h5 files arrive. NOT for results: the volumes are noise.

    python spark/make_fake_dataset.py OUT_DIR [--cases 16] [--ct 128] [--xray 128]

Creates OUT_DIR/<case>/ct_xray_data.h5 with datasets 'ct' (ct x ct x ct,
float32 in [0, 2500], like CT_MIN_MAX) and 'xray1'/'xray2' (xray x xray, uint8),
plus OUT_DIR/list.txt. The loader resizes to fine_size (128) anyway; use
--ct/--xray with the real sizes (see check_env.py --dataroot) to also time the
resize and the disk reads.
"""
import argparse
import os

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--cases", type=int, default=16)
ap.add_argument("--ct", type=int, default=128)
ap.add_argument("--xray", type=int, default=128)
args = ap.parse_args()

rng = np.random.default_rng(0)
os.makedirs(args.out, exist_ok=True)
names = [f"FAKE-{i:04d}" for i in range(args.cases)]
for n in names:
    os.makedirs(os.path.join(args.out, n), exist_ok=True)
    with h5py.File(os.path.join(args.out, n, "ct_xray_data.h5"), "w") as f:
        f["ct"] = rng.uniform(0, 2500, (args.ct,) * 3).astype(np.float32)
        f["xray1"] = rng.integers(0, 256, (args.xray, args.xray), dtype=np.uint8)
        f["xray2"] = rng.integers(0, 256, (args.xray, args.xray), dtype=np.uint8)
with open(os.path.join(args.out, "list.txt"), "w") as f:
    f.write("\n".join(names) + "\n")
print(f"{len(names)} fake cases in {args.out} (list: {os.path.join(args.out, 'list.txt')})")
