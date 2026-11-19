# Revision 1 (Einstein São Paulo): training seeds, metrics and anatomy

Code added for the first-round revision. Nothing here changes the network,
the losses or the data pipeline.

## M01: seeds and run metadata

* `train.py --seed N [--deterministic]` seeds python `random`, numpy and torch,
  seeds every DataLoader worker and the shuffling generator, and writes
  `run_metadata.json` (merged config, seed, git commit, library versions, GPU)
  next to the checkpoints.
* `test.py --seed N` seeds the evaluation run.
* `run_revision_train.sh`: 3 seeds for E and M, 1 for C (7 runs). The training
  command for M is inferred from `run_all_test.sh` and must be confirmed.
* Fixed the end of `train.py`, which crashed on the training-time print and wrote
  the loss plot to a hard-coded `/root/autodl-tmp/...` folder. The plot and loss
  curves now go to the run folder. Checkpoints were already saved before that
  point, so earlier runs are not affected.
* Note for Reviewer 2 (5b): `train.py` builds a loader from `--valid_datasetfile`
  (the test list) but the validation loop is commented out, so the test set was
  never used during training. All models were tested at the fixed epoch 90.

## D08: metrics (`lib/utils/metrics_revision.py`)

Audit of `lib/utils/metrics_np.py` as called by `test.py`:

| Metric | What the manuscript numbers are | Consequence |
|---|---|---|
| PSNR | mean of 2D slice PSNRs over the 3 views, `PIXEL_MAX=4095` on volumes in [0, 2500] | every value is +4.29 dB (`20 log10(4095/2500)`); differences between models and the tests are unchanged |
| SSIM | `multichannel=True` is ignored by scikit-image ≥ 0.19 (checked on 0.25.2, the DGX env), so TS/CS/SS are all the same 3D SSIM (7×7×7 window), data range [0, 1] | report as "3D SSIM" |
| LPIPS | VGG LPIPS **summed** over the 128 slices of each view, inputs in [0, 1] instead of [-1, 1] | the reported ~42–50 are ~128× a per-slice LPIPS |
| skipped cases | cases with cosine similarity NaN or > 1 were dropped silently | check that n = 20 in every table |

`metrics_revision.py` gives explicit versions: `PSNR_3D` and slice-wise PSNR with
data range 2500, `SSIM_3D` and true slice-wise SSIM (`channel_axis`), per-slice
LPIPS averaged with [-1, 1] inputs, MAE/RMSE in HU. `PSNR_legacy4095_mean`
reproduces the manuscript's "PSNR-avg" for traceability.

## D09: anatomy (`lib/utils/anatomy.py`)

Body outline (> −500 HU, largest component, holes filled) and lungs (< −400 HU
inside the body, border-touching air removed, two largest components) are
segmented with the same thresholds in the reference CT and in the generated
volume. Reported per case: Dice, HD95, ASSD (mm, with `--spacing`), and volume
difference (%).

## Running

```bash
# 1. test.py as before (writes outputs/results/.../<case>.h5 with fake and gt)
# 2. per-case table
python eval_revision.py --pred_dir outputs/results/<model>/<data>/<tag> \
    --model M --seed 0 --out revision_results/M_seed0.tsv --spacing <mm> <mm> <mm> --lpips --gpu
# 3. statistics: seeds averaged per case, median/IQR, paired Wilcoxon,
#    rank-biserial r, Bonferroni with the number of comparisons written out
python stats_revision.py --model E=res/E_seed0.tsv,res/E_seed1.tsv,res/E_seed2.tsv \
    --model M=res/M_seed0.tsv,res/M_seed1.tsv,res/M_seed2.tsv --out_dir res/stats
# tests (no GPU, no data needed)
python -m pytest tests -q
```

Open item: the voxel size of the 128³ volumes (needed for HD95/ASSD in mm and
lung volumes in mL) depends on the preprocessing in NeX2ct-GAN.
