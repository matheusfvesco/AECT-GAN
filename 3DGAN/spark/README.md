# Training AECT-GAN on the NVIDIA DGX Spark

The old DGX/HPC environment (`environment_dgx.yml`, `hpc/requirements_hpc.txt`:
torch 2.5.1+cu121, x86_64) cannot run on the DGX Spark: the Spark is
**aarch64** with a **GB10** (Blackwell, sm_121) GPU and CUDA 13, and it has
one 128 GB memory pool shared by CPU and GPU. These scripts run the same M02
trainings (`run_revision_train.sh`) there.

| file | what it does |
|---|---|
| `requirements_spark.txt` | packages besides torch (conda/venv and Docker) |
| `Dockerfile` | NGC PyTorch image (`nvcr.io/nvidia/pytorch:26.10-py3`, arm64), only where Docker is allowed (not on the lab cluster) |
| `setup_spark.sh` | host checks (arch, GPU, who is using the node, disk), creates the conda env (or venv / image), downloads VGG16 weights, runs `check_env.py` |
| `check_env.py` | PASS/FAIL checks: imports, torch/torchvision APIs this repo uses, VGG/LPIPS weights, GPU sm_12x, a deterministic 3D conv step, LPIPS on GPU, reading 2 real `.h5` cases |
| `smoke_spark.sh` | `check_determinism.sh` (M01.5) on the Spark + 1-epoch timing of 1 run vs 2 runs at once |
| `make_fake_dataset.py` | random `.h5` cases in the training format, to time the Spark before the real data arrives |
| `prepare_datasets.sh` | unpacks Matheus' 3 `.tar` (E, M, R), checks every case of `splits_rev1` is there, writes `spark/datasets.env` |
| `train_spark.sh` | the E/M x seed runs, `SPLIT` between nodes, `PARALLEL` per node (default 1), resumable (`CHECK_POINT=auto`) |
| `monitor.sh` | GPU utilization/power + memory per run into `spark_runs/` (nvidia-smi shows GPU memory as "Not Supported" on GB10) |
| `common.sh` | shared paths/env; `spark_exec` runs a command in the container (or venv) |

## Order on the lab cluster (spark1 = dgx1, spark2 = dgx2)

The cluster guide (Guia completo do cluster DGX Spark) sets the rules used
here: no Docker and no sudo, own conda envs (create them on dgx1), code in
`~/my_projects`, big files in `~/work` (on spark2's SSD, seen from both
nodes), long jobs in `tmux`, tell the group before using >60 GB or a node for
>24 h, keep disks under 80 %, and tell the admin before writing >500 GB.

```bash
# on dgx1
mkdir -p ~/my_projects && cd ~/my_projects
git clone https://github.com/matheusfvesco/AECT-GAN && cd AECT-GAN
git checkout millie/dgx-spark          # or the branch this was merged into
bash 3DGAN/spark/setup_spark.sh        # conda env "aect-gan" + torch 2.14.1+cu130, VGG weights, checks

# datasets (~213 GB), streamed from the PC straight into ~/work (Windows cmd.exe):
#   ssh dgx2 "mkdir -p ~/work/aect-gan/data/E && tar -xf - -C ~/work/aect-gan/data/E" < GAN-dataset-complete-clipped-shifted.tar
#   ssh dgx2 "mkdir -p ~/work/aect-gan/data/M && tar -xf - -C ~/work/aect-gan/data/M" < GAN-dataset-complete-clipped-shifted-real_mixed.tar
#   ssh dgx2 "mkdir -p ~/work/aect-gan/data/R && tar -xf - -C ~/work/aect-gan/data/R" < GAN-dataset-complete-clipped-shifted-real.tar
cd 3DGAN
bash spark/prepare_datasets.sh                       # checks every case of splits_rev1, writes spark/datasets.env
source spark/datasets.env
DATAROOT=$ROOT_M bash spark/smoke_spark.sh           # must print SAME LOSSES; gives time per epoch

# trainings, after reserving the nodes with the group (guide 15.10)
tmux new -s aect   # dgx1:
SEEDS_EM="1 2 3 4 5" SPLIT=1/2 bash spark/train_spark.sh 2>&1 | tee spark_logs/train_dgx1.out
tmux new -s aect   # dgx2:
SEEDS_EM="1 2 3 4 5" SPLIT=2/2 bash spark/train_spark.sh 2>&1 | tee spark_logs/train_dgx2.out
```

Before the real data, `make_fake_dataset.py` writes random cases for a
timing-only smoke test. On a Spark where Docker is allowed, `SPARK_MODE=docker`
uses the NGC image instead of conda.

## Things to know

* **Same platform for every seed.** H100 + torch 2.5.1 and GB10 + NGC torch
  are not numerically identical. Run all E/M seeds of the revision on one
  machine/image; `run.json` records torch/CUDA versions for the methods text.
* **Speed is unknown until the smoke test.** GB10 has far less memory
  bandwidth and compute than an H100, so expect each run to take several times
  longer than on the HPC. `smoke_spark.sh` gives seconds per epoch; multiply by
  100 epochs (the YAML runs 100; only epoch 90 is tested).
* **Memory.** One run used ~32 GB on the H100 (batch 2). The 128 GB are
  shared with the other users of the node, and when it runs out the system
  kills processes (maybe a colleague's), so one run per node is the default.
  Check `free -h` before starting and watch `spark_runs/*/usage.csv`.
* **torch >= 2.6.** `torch.load` now defaults to `weights_only=True`, which
  refused the LPIPS weights in `lib/model/lpips/weights/v0.1/` (pre-1.6
  format) at import time. `dist_model.py` and `base_model.load_networks` now
  pass `weights_only=False` (our own files). No effect on torch 2.5.1.
* **Disk.** ~30 GB image (unpacked) + ~215 GB of datasets unpacked (another
  ~213 GB while the .tar files are kept) + ~4-5 GB of checkpoints per run
  (10 saved epochs of G and D).
* **Data.** The 23/12 datasets are 256^3 CT / 256^2 X-rays (float32); the
  loader resizes to 128 and clips CT to [0, 2500] after the resize, as before.
* **Seeds.** Matheus trains 5 seeds per model: `SEEDS_EM="1 2 3 4 5"`.

## Evaluation only (M02, epoch 90)

Training ran on the HPC; the Spark can run test.py + metrics + stats.
It only needs the test cases (~21 GB) and the epoch-90 generators.

1. Send only the test cases from the PC (cmd.exe, in the folder with the .tar files):

       python send_test_subset.py GAN-dataset-complete-clipped-shifted.tar ..\data\splits_rev1\synthetic_test.txt | ssh dgx2 "mkdir -p ~/work/aect-gan/data/E && tar -xf - -C ~/work/aect-gan/data/E"
       python send_test_subset.py GAN-dataset-complete-clipped-shifted-real_mixed.tar ..\data\splits_rev1\mixed_test.txt | ssh dgx2 "mkdir -p ~/work/aect-gan/data/M && tar -xf - -C ~/work/aect-gan/data/M"
       python send_test_subset.py GAN-dataset-complete-clipped-shifted-real.tar ..\data\splits_rev1\real_test.txt | ssh dgx2 "mkdir -p ~/work/aect-gan/data/R && tar -xf - -C ~/work/aect-gan/data/R"

   then on the Spark: `TEST_ONLY=1 bash spark/prepare_datasets.sh`.
2. Put the HPC checkpoints (only `90/90_net_G.pth` is needed) under
   `~/work/aect-gan/ckpt_revision/multiView_CTGAN/data/chengsq/AECT-GAN/model_dic/MultiView-AECT-GAN/<E_seedN|M_seedN>/checkpoint/90/`.
   The published C weight goes in any folder `X/90/90_net_G.pth`; pass `C_CKPT=X`.
3. In tmux: `SPACING="D H W" C_CKPT=... bash spark/eval_spark.sh`
   (`SPLIT=1/2` on dgx1 and `SPLIT=2/2` on dgx2 to share the work; `STEP=test|metrics|stats`; `DRY_RUN=1`).
   `FLOW_TEST=1` runs without SPACING (1 mm) only to try the pipeline, e.g. with the old checkpoints.

Outputs: predictions in `~/work/aect-gan/outputs`, per-case tables and stats in
`~/work/aect-gan/revision_results`, with `eval_protocol.txt` (git, torch, spacing, seeds).
