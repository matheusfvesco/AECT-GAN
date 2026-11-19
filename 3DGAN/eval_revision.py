# ------------------------------------------------------------------------------
# Per-case evaluation for the revision (Asana D08 + D09).
#
# Reads the .h5 files that test.py already writes to
#   outputs/results/<model>/<data>/<tag>/<case>.h5   (datasets "fake" and "gt",
#   [D, H, W] in stored CT units, i.e. HU + 1024 in [0, 2500])
# and writes one row per case with corrected image metrics and the anatomical
# agreement (body/lung Dice, HD95, ASSD, volume difference).
#
# Example:
#   python eval_revision.py --pred_dir outputs/results/.../multiview-...-real_mixed-real-test \
#       --model M --seed 0 --out revision_results/M_seed0.tsv --lpips
# ------------------------------------------------------------------------------

import argparse
import glob
import os

import h5py
import numpy as np
import pandas as pd

from lib.utils.metrics_revision import CT_DATA_RANGE, image_metrics
from lib.utils.anatomy import anatomy_metrics


def parse_args():
    p = argparse.ArgumentParser(description="Revision metrics per case")
    p.add_argument("--pred_dir", required=True, help="folder with test.py .h5 outputs")
    p.add_argument("--out", required=True, help="output .tsv (one row per case)")
    p.add_argument("--model", default="", help="model label, e.g. C, E, M")
    p.add_argument("--seed", default="", help="training seed of this run")
    p.add_argument("--data_range", type=float, default=CT_DATA_RANGE)
    p.add_argument(
        "--spacing",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        help="voxel size in mm (D H W) of the 128^3 volumes, for HD95/ASSD/volumes",
    )
    p.add_argument("--lpips", action="store_true", help="also compute per-slice LPIPS (needs torch)")
    p.add_argument("--lpips_net", default="vgg", help="LPIPS backbone (manuscript used vgg)")
    p.add_argument("--gpu", action="store_true", help="run LPIPS on cuda:0")
    p.add_argument("--save_masks", default="", help="folder to save body/lung masks as .h5")
    return p.parse_args()


def load_case(path):
    with h5py.File(path, "r") as f:
        gt = np.asarray(f["gt"], dtype=np.float32)
        fake = np.asarray(f["fake"], dtype=np.float32)
    return gt, fake


def main():
    args = parse_args()
    files = sorted(glob.glob(os.path.join(args.pred_dir, "*.h5")))
    if not files:
        raise SystemExit("no .h5 files in {}".format(args.pred_dir))

    percept, device = None, None
    if args.lpips:
        from lib.model.lpips import PerceptualLoss

        percept = PerceptualLoss(model="net-lin", net=args.lpips_net, use_gpu=args.gpu)
        device = "cuda:0" if args.gpu else None

    rows = []
    for path in files:
        case = os.path.splitext(os.path.basename(path))[0]
        gt, fake = load_case(path)
        row = {"case_id": case, "model": args.model, "seed": args.seed}
        row.update(image_metrics(gt, fake, args.data_range, percept, device))
        if args.save_masks:
            anat, masks = anatomy_metrics(gt, fake, tuple(args.spacing), return_masks=True)
            os.makedirs(args.save_masks, exist_ok=True)
            with h5py.File(os.path.join(args.save_masks, case + "_masks.h5"), "w") as f:
                for k, v in masks.items():
                    f.create_dataset(k, data=v.astype(np.uint8), compression="gzip")
        else:
            anat = anatomy_metrics(gt, fake, tuple(args.spacing))
        row.update(anat)
        rows.append(row)
        print(
            "{}  PSNR_3D={:.2f}  SSIM_3D={:.3f}  lung_Dice={:.3f}  body_Dice={:.3f}".format(
                case, row["PSNR_3D"], row["SSIM_3D"], row["lung_Dice"], row["body_Dice"]
            )
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
    print("{} cases -> {}".format(len(rows), args.out))


if __name__ == "__main__":
    main()
