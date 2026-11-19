# ------------------------------------------------------------------------------
# Statistics for the revision (Reviewer 2, points 2 and 5d/5e).
#
# Input: per-case TSVs from eval_revision.py. Several seeds of the same model
# are averaged per case first (the case is the unit of analysis, n = number of
# test patients), and the spread between seeds is reported separately.
#
#   python stats_revision.py \
#       --model C=res/C_seed0.tsv \
#       --model E=res/E_seed0.tsv,res/E_seed1.tsv,res/E_seed2.tsv \
#       --model M=res/M_seed0.tsv,res/M_seed1.tsv,res/M_seed2.tsv \
#       --out_dir res/stats
#
# Outputs:
#   summary.tsv     n, median, Q1, Q3 per model and metric
#   pairwise.tsv    paired Wilcoxon signed-rank (or Mann-Whitney U with
#                   --unpaired), matched-pairs rank-biserial r, raw p,
#                   Bonferroni p with the number of comparisons written out
#   seeds.tsv       median of each seed, to show run-to-run variation
#   per_case.tsv    the case-level table (seed-averaged) for the supplement
# ------------------------------------------------------------------------------

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_METRICS = [
    "PSNR_3D",
    "SSIM_3D",
    "LPIPS_slice_mean",
    "MAE_HU",
    "lung_Dice",
    "lung_HD95",
    "body_Dice",
    "body_HD95",
]
ID_COLS = {"case_id", "model", "seed"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="NAME=file1.tsv[,file2.tsv...]")
    p.add_argument("--metrics", nargs="*", default=None)
    p.add_argument("--unpaired", action="store_true", help="Mann-Whitney U instead of Wilcoxon")
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def load_model(spec):
    name, files = spec.split("=", 1)
    frames = []
    for i, f in enumerate(files.split(",")):
        df = pd.read_csv(f, sep="\t")
        if "seed" not in df or df["seed"].isna().all():
            df["seed"] = i
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["model"] = name
    return name, df


def rank_biserial_paired(x, y):
    """Matched-pairs rank-biserial correlation (Kerby 2014), x - y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def rank_biserial_unpaired(x, y):
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2.0 * u / (len(x) * len(y)) - 1.0)


def magnitude(r):
    a = abs(r)
    if a < 0.1:
        return "negligible"
    if a < 0.3:
        return "small"
    if a < 0.5:
        return "moderate"
    return "large"


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    models = dict(load_model(s) for s in args.model)
    any_df = next(iter(models.values()))
    metrics = args.metrics or [m for m in DEFAULT_METRICS if m in any_df.columns]

    # seed spread
    seed_rows = []
    for name, df in models.items():
        for seed, g in df.groupby("seed"):
            row = {"model": name, "seed": seed, "n": len(g)}
            row.update({m: float(g[m].median()) for m in metrics})
            seed_rows.append(row)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out_dir, "seeds.tsv"), sep="\t", index=False)

    # seed-averaged per case
    per_case = {n: df.groupby("case_id")[metrics].mean() for n, df in models.items()}
    wide = pd.concat({n: d for n, d in per_case.items()}, axis=1)
    wide.to_csv(os.path.join(args.out_dir, "per_case.tsv"), sep="\t")

    summary = []
    for name, d in per_case.items():
        for m in metrics:
            v = d[m].dropna()
            summary.append(
                {
                    "model": name,
                    "metric": m,
                    "n": len(v),
                    "median": v.median(),
                    "Q1": v.quantile(0.25),
                    "Q3": v.quantile(0.75),
                    "IQR": v.quantile(0.75) - v.quantile(0.25),
                }
            )
    pd.DataFrame(summary).to_csv(os.path.join(args.out_dir, "summary.tsv"), sep="\t", index=False)

    pairs = list(itertools.combinations(per_case.keys(), 2))
    n_comp = len(pairs) * len(metrics)
    rows = []
    for (a, b), m in itertools.product(pairs, metrics):
        if args.unpaired:
            x, y = per_case[a][m].dropna(), per_case[b][m].dropna()
            p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
            r = rank_biserial_unpaired(x, y)
            test, n = "Mann-Whitney U", "{}/{}".format(len(x), len(y))
        else:
            j = pd.concat([per_case[a][m], per_case[b][m]], axis=1, join="inner").dropna()
            x, y = j.iloc[:, 0], j.iloc[:, 1]
            p = stats.wilcoxon(x, y, alternative="two-sided").pvalue
            r = rank_biserial_paired(x, y)
            test, n = "Wilcoxon signed-rank", str(len(j))
        rows.append(
            {
                "metric": m,
                "A": a,
                "B": b,
                "test": test,
                "n": n,
                "median_A": float(np.median(x)),
                "median_B": float(np.median(y)),
                "rank_biserial_r(A-B)": r,
                "effect": magnitude(r),
                "p": p,
                "n_comparisons": n_comp,
                "p_bonferroni": min(1.0, p * n_comp),
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "pairwise.tsv"), sep="\t", index=False)
    print("Bonferroni over {} comparisons ({} model pairs x {} metrics)".format(n_comp, len(pairs), len(metrics)))
    print(pd.DataFrame(rows)[["metric", "A", "B", "n", "rank_biserial_r(A-B)", "p_bonferroni"]].to_string(index=False))


if __name__ == "__main__":
    main()
