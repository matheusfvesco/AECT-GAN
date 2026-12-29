# Revision 1 (Einstein São Paulo): training seeds, metrics and anatomy

Code added for the first-round revision. Nothing here changes the network,
the losses or the data pipeline.

## M01: seeds, run metadata, splits and checkpoint protocol

Decisions (Asana, Matheus, 2026-12-03):

* M01.2: epoch 90 was used because it is the epoch of the X2CT-GAN and AECT-GAN
  papers; validation was too slow to run on other epochs. No test result was
  used to choose it.
* M01.3: option A, a fixed epoch chosen before training, the same for every
  model and seed: epoch 90 of 100 (decided 2026-12-14, same as the X2CT-GAN and
  AECT-GAN papers and the manuscript). No checkpoint selection, no validation split.
* M01.4: Matheus rebuilt the splits so that no test patient is in Model C's
  training list. They are in `data/splits_rev1/` (the manuscript splits stay in
  `data/` for traceability). `python check_splits.py --new data/splits_rev1
  --old data` checks them:
  * no patient in train and test of the same split; real ⊂ synthetic; mixed lists
    identical to synthetic; same 2,228 cases overall as before;
  * real test: 16 LIDC patients (was 18), none in Model C training (was 17);
  * synthetic test: 28 LIDC patients (was 94), none in Model C training (was 89);
  * 17 of the 20 real-test patients and 89 of the 222 synthetic-test cases changed,
    so all test results must be recomputed on the new lists.

Code:

* `train.py --seed N [--deterministic]` seeds python `random`, numpy and torch,
  seeds every DataLoader worker and the shuffling generator; `--deterministic`
  sets `cudnn.deterministic=True`, `cudnn.benchmark=False` and deterministic torch
  ops.
* `run.json` next to the checkpoints: seed, git commit/branch/dirty, full command,
  YAML path + MD5 + text, merged config, MD5 and size of the split lists, library
  versions and GPU. At the end of training it gets the MD5 of every saved
  `*_net_G.pth`/`*_net_D.pth`, the per-epoch losses and the training time.
* `train.py` refuses a `--valid_datasetfile` whose name contains "test".
* `test.py --seed N` seeds the evaluation run.
* Fixed the end of `train.py`, which crashed on the training-time print
  (TypeError) and wrote the loss plot to a hard-coded `/root/autodl-tmp/...`
  folder. The plot and loss curves now go to the run folder.
* `check_determinism.sh` (M01.5 acceptance): trains 1 epoch on a few cases twice
  with the same seed and compares the losses in the two `run.json`.
* `run_revision_train.sh` (M01.6): E and M × seeds 1 2 3, tags `E_seed1`,
  `M_seed1`, ..., one log per run in `logs/revision/`, and a `protocol.txt` with
  the fixed final epoch, seeds and split MD5s written before training. Model C is
  not retrained by default (published AECT-GAN weight; set `SEEDS_C`). Only
  `ROOT_E`/`ROOT_M` (datasets from D14) are missing.
* Note for Reviewer 2 (5b): `train.py` built a loader from `--valid_datasetfile`
  (the test list) but the validation loop is commented out, so the test set was
  never used during training.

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
# 1. From 3DGAN/: preview the evaluation matrix, then run with D14 dataset paths.
DRY_RUN=1 bash run_revision_test.sh
ROOT_E=/path/to/synthetic ROOT_M=/path/to/mixed ROOT_R=/path/to/real bash run_revision_test.sh
# 2. per-case table
python eval_revision.py --pred_dir outputs/results/<model>/<data>/<tag> \
    --model M --seed 0 --out revision_results/M_seed0.tsv --spacing 2.4 2.4 2.4 --lpips --gpu
# 3. statistics: seeds averaged per case, median/IQR, paired Wilcoxon,
#    rank-biserial r, Bonferroni with the number of comparisons written out
python stats_revision.py --model E=res/E_seed0.tsv,res/E_seed1.tsv,res/E_seed2.tsv \
    --model M=res/M_seed0.tsv,res/M_seed1.tsv,res/M_seed2.tsv --out_dir res/stats
# tests (no GPU, no data needed)
python -m pytest tests -q
```

Use `ONLY=E_seed1_real` for one evaluation and `EXTRA=1` for the two
additional cross-dataset directions. Set `C_CKPT` if the published checkpoint
is stored outside the default location. Before evaluating, confirm the actual
checkpoints were trained on the intended lists; a clean current split does not
validate checkpoints trained before a split change. Move any existing output
directory for the tag before rerunning it, so predictions cannot be mixed.

## D10 / M03 / D02: statistics, seed robustness and temporal subset

`stats_revision.py` (D10, M03):

* unit = test patient; seeds of a model are averaged per case first;
* paired Wilcoxon only when both models were evaluated on exactly the same
  cases, otherwise Mann-Whitney U (column `test`, `same_cases`); this answers
  Reviewer 2 5c (no paired tests on different groups);
* `summary.tsv`: n, median, Q1/Q3, IQR and bootstrap 95% CI of the median;
* `pairwise.tsv`: Hodges-Lehmann difference A-B with bootstrap 95% CI,
  rank-biserial r, `better` (only when the CI excludes 0, using the metric's
  direction), raw p, Holm and Bonferroni p, and `n_comparisons`;
* M03: `seed_spread.tsv` (range of run medians, between-seed SD inside a case vs
  between-case SD), `seed_pairs.tsv` and `seed_robustness.tsv` (every seed of A
  against every seed of B: how many pairings favour each model);
* `--plots`: one PNG per metric, one line per case, seed range as error bars;
* `--cases file` restricts everything to a case list (D02);
* `protocol.txt` records inputs with MD5, subset, metrics and the correction.

`temporal_subset.py` (D02, D02.01): takes the D01 interval table and a
pre-registered rule (`--max_days`, optional `--exclude_col` such as treatment
between exams) and writes the case list with the rule, date and input MD5s in
its header, plus a per-case report. It reads no metric. If the file already
exists with another rule it stops (`--force` only with the authors' agreement).
The threshold is a clinical decision (Matheus); fewer than 5 cases → per-case
report only.

`split_summary.py` (R04 Fig. 1, Reviewer 2 minor 1/4): cases and patients per
split and collection, from the split lists. Manuscript counts explained:
C = 916 train + 102 synthetic test = 1,018; E/M = 2,006 + 222 = 2,228; real pairs
= 182 + 20 = 202. Collections are only guessed from the id prefix unless the D00
manifest is passed with `--manifest`.

```bash
python temporal_subset.py --intervals d01.tsv --test_list data/splits_rev1/real_test.txt \
    --max_days <rule> --out data/splits_rev1/real_test_temporal.txt
python stats_revision.py --model C=... --model E=... --model M=... \
    --cases data/splits_rev1/real_test_temporal.txt --out_dir res/stats_temporal
python split_summary.py --out revision_results/split_summary.tsv
```

Resolved (2026-12-28): the voxel size of the 128³ volumes is 2.4 mm isotropic
(measured outside this repository, from the NeX2ct-GAN preprocessing). Use
`eval_revision.py --spacing 2.4 2.4 2.4` for HD95/ASSD in mm and volumes in mL.

## Running on an HPC (Linux x86_64, SLURM)

Files in `hpc/`. All paths are relative to `3DGAN/`; the code has no Windows
assumptions (split lists are LF via `.gitattributes`).

1. Login node (has internet): `bash hpc/setup_env.sh` creates the env from
   `environment_dgx.yml` (or `USE_VENV=1` for a pip venv from
   `hpc/requirements_hpc.txt`) and caches the torchvision VGG16 weights used by the
   perceptual loss in `$TORCH_HOME`. Compute nodes then need no internet. The
   LPIPS linear weights are already in the repo.
2. Data: copy the D14 datasets to the cluster and set `ROOT_E`/`ROOT_M` (absolute
   paths are fine). `AECT_SAVE_DIR=/scratch/...` sends checkpoints to scratch
   instead of `<repo>/save_models` (each run saves G and D every 10 epochs).
3. Test run: `DATAROOT=... sbatch hpc/smoke_test.slurm` (1 epoch, 8 cases, twice;
   should print `SAME LOSSES`).
4. Trainings: `sbatch hpc/train_array.slurm` runs E/M × seeds 1–3 as 6 array tasks
   (`--array=1` for only `M_seed1`). Edit partition/account/time first. Each run
   must fit in the walltime: `--check_point` resumes weights but not the
   optimizer/RNG state, so a resumed run is not bit-reproducible.
5. GPU log: both SLURM scripts source `hpc/gpu_monitor.sh`, which samples
   `nvidia-smi` every 60 s (`GPU_LOG_INTERVAL`) into
   `hpc_runs/<tag>_job<id>_<task>/`: `gpu.csv` (VRAM, utilization, power),
   `processes.csv` (VRAM per process, to tell apart runs sharing a GPU),
   `summary.txt` (start/end, elapsed, exit code, peak VRAM, mean utilization,
   epochs done and mean epoch time) and `train.log.gz`. The folder is not
   git-ignored: after a run, `git add hpc_runs && git commit && git push`.
6. Two runs per GPU: `sbatch hpc/train_pair.slurm` runs E_seedN and M_seedN in
   parallel on one GPU (one run uses ~32 GB of an 80 GB H100), 3 array tasks.
   Same results, separate checkpoints/logs per tag; the .h5 files are only read
   (mode 'r'), so both runs can use the same dataset copy.

The env pins torch 2.5.1 + CUDA 12.1 (driver ≥ 530). It will not work on ARM
nodes (e.g. DGX Spark/GH200) without rebuilding torch for aarch64.
