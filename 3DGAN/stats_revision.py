# ------------------------------------------------------------------------------
# Statistics for the revision (Asana D10, M03, D02; Reviewer 2 points 2, 3, 5c-5e).
#
# Input: per-case TSVs from eval_revision.py, one file per training run.
# The patient (case) is the unit of analysis: runs of the same model with
# different seeds are averaged per case first (n = number of test patients),
# and the spread between seeds is reported separately (M03).
#
#   python stats_revision.py \
#       --model C=res/C_seed0.tsv \
#       --model E=res/E_seed1.tsv,res/E_seed2.tsv,res/E_seed3.tsv \
#       --model M=res/M_seed1.tsv,res/M_seed2.tsv,res/M_seed3.tsv \
#       --out_dir res/stats [--cases subset.txt] [--plots]
#
# Paired vs unpaired: two models are compared with the paired Wilcoxon
# signed-rank test only when they were evaluated on exactly the same cases.
# Otherwise (e.g. synthetic test of C vs E/M in the manuscript) the
# Mann-Whitney U test is used and the row says so (Reviewer 2, 5c).
#
# Outputs (all tab-separated):
#   summary.tsv      n, median, Q1, Q3, IQR and bootstrap 95% CI of the median
#                    per model and metric
#   pairwise.tsv     test used, n, medians, Hodges-Lehmann difference (A-B)
#                    with bootstrap 95% CI, rank-biserial r, which model is
#                    better, raw p, Holm and Bonferroni p with the number of
#                    comparisons written out
#   per_case.tsv     case-level table (seed-averaged) for the supplement
#   seeds.tsv        median of every run (model x seed)
#   seed_spread.tsv  M03: range of run medians, between-seed SD within a case
#                    vs between-case SD
#   seed_pairs.tsv   M03: every seed of A against every seed of B (paired
#                    when possible): does the conclusion hold for all of them?
#   protocol.txt     inputs (MD5), subset, metrics, settings
#   plots/*.png      with --plots: one panel per metric, one line per case
# ------------------------------------------------------------------------------

import argparse
import datetime
import hashlib
import itertools
import os
import sys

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
    "lung_AbsVolDiff_pct",
    "body_Dice",
    "body_HD95",
]
ID_COLS = {"case_id", "model", "seed"}

HIGHER_IS_BETTER = ("PSNR", "SSIM", "Dice")
LOWER_IS_BETTER = ("LPIPS", "MAE", "RMSE", "HD95", "ASSD", "AbsVolDiff")


def direction(metric):
    """+1 if higher is better, -1 if lower is better, 0 if unknown."""
    if any(k in metric for k in LOWER_IS_BETTER):
        return -1
    if any(k in metric for k in HIGHER_IS_BETTER):
        return 1
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", action="append", required=True, help="NAME=file1.tsv[,file2.tsv...] (one file per seed)")
    p.add_argument("--metrics", nargs="*", default=None)
    p.add_argument("--cases", default="", help="text file with the case_ids to keep (e.g. D02 temporal subset)")
    p.add_argument("--unpaired", action="store_true", help="force Mann-Whitney U for every pair")
    p.add_argument("--n_boot", type=int, default=10000, help="bootstrap resamples for the CIs")
    p.add_argument("--boot_seed", type=int, default=0)
    p.add_argument("--plots", action="store_true", help="write one PNG per metric (needs matplotlib)")
    p.add_argument("--out_dir", required=True)
    return p.parse_args(argv)


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def add_derived(df):
    for part in ("lung", "body"):
        col = part + "_VolDiff_pct"
        if col in df.columns:
            df[part + "_AbsVolDiff_pct"] = df[col].abs()
    return df


def load_model(spec):
    name, files = spec.split("=", 1)
    frames = []
    for i, f in enumerate(files.split(",")):
        df = pd.read_csv(f, sep="\t", dtype={"case_id": str})
        if "seed" not in df or df["seed"].isna().all() or (df["seed"].astype(str) == "").all():
            df["seed"] = i
        df["seed"] = df["seed"].astype(str)
        df["source_file"] = f
        frames.append(df)
    df = add_derived(pd.concat(frames, ignore_index=True))
    df["model"] = name
    dup = df.duplicated(["seed", "case_id"])
    if dup.any():
        raise SystemExit("model {}: case repeated within a seed: {}".format(name, sorted(df.loc[dup, "case_id"])[:5]))
    return name, df


# ---------------------------------------------------------------- effect sizes
def rank_biserial_paired(x, y):
    """Matched-pairs rank-biserial correlation (Kerby 2014), sign of x - y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def rank_biserial_unpaired(x, y):
    """Rank-biserial r for Mann-Whitney U, sign of x - y."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2.0 * u / (len(x) * len(y)) - 1.0)


def hodges_lehmann_paired(x, y):
    """Median of the Walsh averages of the paired differences x - y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2.0))


def hodges_lehmann_unpaired(x, y):
    """Median of all differences x_i - y_j."""
    return float(np.median(np.subtract.outer(np.asarray(x, float), np.asarray(y, float))))


def bootstrap_ci(fn, samples, paired, n_boot, rng, level=0.95):
    """Percentile bootstrap CI of fn(*samples), resampling cases.

    paired=True resamples the same indices in every sample (cases are rows);
    otherwise each sample is resampled on its own.
    """
    if n_boot <= 0:
        return float("nan"), float("nan")
    samples = [np.asarray(s, float) for s in samples]
    out = np.empty(n_boot)
    for b in range(n_boot):
        if paired:
            idx = rng.integers(0, len(samples[0]), len(samples[0]))
            out[b] = fn(*[s[idx] for s in samples])
        else:
            out[b] = fn(*[s[rng.integers(0, len(s), len(s))] for s in samples])
    a = (1.0 - level) / 2.0
    return float(np.quantile(out, a)), float(np.quantile(out, 1.0 - a))


def magnitude(r):
    a = abs(r)
    if a < 0.1:
        return "negligible"
    if a < 0.3:
        return "small"
    if a < 0.5:
        return "moderate"
    return "large"


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def compare(x, y, paired, n_boot, rng):
    """Test, effect sizes and CI of the difference for two samples (A=x, B=y)."""
    if paired:
        diff = np.asarray(x, float) - np.asarray(y, float)
        p = stats.wilcoxon(x, y, alternative="two-sided").pvalue if np.any(diff != 0) else 1.0
        r = rank_biserial_paired(x, y)
        hl = hodges_lehmann_paired(x, y)
        lo, hi = bootstrap_ci(hodges_lehmann_paired, [x, y], True, n_boot, rng)
        return "Wilcoxon signed-rank", str(len(x)), float(p), r, hl, lo, hi
    p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
    r = rank_biserial_unpaired(x, y)
    hl = hodges_lehmann_unpaired(x, y)
    lo, hi = bootstrap_ci(hodges_lehmann_unpaired, [x, y], False, n_boot, rng)
    return "Mann-Whitney U", "{}/{}".format(len(x), len(y)), float(p), r, hl, lo, hi


def better_of(a, b, metric, hl, lo, hi):
    """Which model is better, only if the CI of A-B excludes 0."""
    d = direction(metric)
    if d == 0 or np.isnan(lo) or (lo <= 0 <= hi):
        return "no clear difference"
    return a if (hl * d) > 0 else b


# ---------------------------------------------------------------- main pieces
def summary_table(per_case, metrics, n_boot, rng):
    rows = []
    for name, d in per_case.items():
        for m in metrics:
            v = d[m].dropna().to_numpy()
            lo, hi = bootstrap_ci(np.median, [v], True, n_boot, rng) if len(v) else (np.nan, np.nan)
            rows.append(
                {
                    "model": name,
                    "metric": m,
                    "n": len(v),
                    "median": float(np.median(v)) if len(v) else np.nan,
                    "Q1": float(np.quantile(v, 0.25)) if len(v) else np.nan,
                    "Q3": float(np.quantile(v, 0.75)) if len(v) else np.nan,
                    "IQR": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)) if len(v) else np.nan,
                    "median_CI95_low": lo,
                    "median_CI95_high": hi,
                }
            )
    return pd.DataFrame(rows)


def pairwise_table(per_case, metrics, force_unpaired, n_boot, rng):
    pairs = list(itertools.combinations(per_case.keys(), 2))
    rows = []
    for (a, b), m in itertools.product(pairs, metrics):
        xa, xb = per_case[a][m].dropna(), per_case[b][m].dropna()
        same_cases = set(xa.index) == set(xb.index)
        paired = same_cases and not force_unpaired
        if paired:
            j = pd.concat([xa, xb], axis=1, join="inner")
            x, y = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
        else:
            x, y = xa.to_numpy(), xb.to_numpy()
        test, n, p, r, hl, lo, hi = compare(x, y, paired, n_boot, rng)
        rows.append(
            {
                "metric": m,
                "A": a,
                "B": b,
                "test": test,
                "same_cases": same_cases,
                "n": n,
                "median_A": float(np.median(x)),
                "median_B": float(np.median(y)),
                "HL_diff_A_minus_B": hl,
                "HL_CI95_low": lo,
                "HL_CI95_high": hi,
                "rank_biserial_r(A-B)": r,
                "effect": magnitude(r),
                "better": better_of(a, b, m, hl, lo, hi),
                "p": p,
            }
        )
    df = pd.DataFrame(rows)
    if len(df):
        df["n_comparisons"] = len(df)
        df["p_holm"] = holm(df["p"])
        df["p_bonferroni"] = np.minimum(1.0, df["p"] * len(df))
    return df, pairs


def seed_tables(models, metrics, force_unpaired):
    seed_rows, spread_rows, pair_rows = [], [], []
    for name, df in models.items():
        for seed, g in df.groupby("seed"):
            row = {"model": name, "seed": seed, "n": len(g)}
            row.update({m: float(g[m].median()) for m in metrics})
            seed_rows.append(row)
        n_seeds = df["seed"].nunique()
        for m in metrics:
            run_medians = df.groupby("seed")[m].median()
            within = df.groupby("case_id")[m].std(ddof=1) if n_seeds > 1 else pd.Series(dtype=float)
            between = df.groupby("case_id")[m].mean().std(ddof=1)
            spread_rows.append(
                {
                    "model": name,
                    "metric": m,
                    "n_seeds": n_seeds,
                    "run_median_min": float(run_medians.min()),
                    "run_median_max": float(run_medians.max()),
                    "run_median_range": float(run_medians.max() - run_medians.min()),
                    "between_seed_SD_median_over_cases": float(within.median()) if len(within) else np.nan,
                    "between_case_SD": float(between),
                }
            )
    names = list(models)
    for a, b in itertools.combinations(names, 2):
        A, B = models[a], models[b]
        for m in metrics:
            for sa, sb in itertools.product(sorted(A["seed"].unique()), sorted(B["seed"].unique())):
                xa = A[A["seed"] == sa].set_index("case_id")[m].dropna()
                xb = B[B["seed"] == sb].set_index("case_id")[m].dropna()
                same = set(xa.index) == set(xb.index)
                paired = same and not force_unpaired
                if paired:
                    j = pd.concat([xa, xb], axis=1, join="inner")
                    x, y = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
                    p = stats.wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                    r, hl = rank_biserial_paired(x, y), hodges_lehmann_paired(x, y)
                else:
                    x, y = xa.to_numpy(), xb.to_numpy()
                    p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
                    r, hl = rank_biserial_unpaired(x, y), hodges_lehmann_unpaired(x, y)
                d = direction(m)
                favours = "tie" if hl == 0 or d == 0 else (a if hl * d > 0 else b)
                pair_rows.append(
                    {
                        "metric": m,
                        "A": a,
                        "seed_A": sa,
                        "B": b,
                        "seed_B": sb,
                        "paired": paired,
                        "HL_diff_A_minus_B": hl,
                        "rank_biserial_r(A-B)": r,
                        "favours": favours,
                        "p_unadjusted": float(p),
                    }
                )
    return pd.DataFrame(seed_rows), pd.DataFrame(spread_rows), pd.DataFrame(pair_rows)


def seed_robustness(pair_df):
    """One line per (A, B, metric): how many seed pairings favour each model."""
    if pair_df.empty:
        return pair_df
    rows = []
    for (m, a, b), g in pair_df.groupby(["metric", "A", "B"], sort=False):
        rows.append(
            {
                "metric": m,
                "A": a,
                "B": b,
                "seed_pairings": len(g),
                "favour_A": int((g["favours"] == a).sum()),
                "favour_B": int((g["favours"] == b).sum()),
                "HL_min": float(g["HL_diff_A_minus_B"].min()),
                "HL_max": float(g["HL_diff_A_minus_B"].max()),
            }
        )
    return pd.DataFrame(rows)


def make_plots(models, per_case, metrics, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    names = list(per_case)
    for m in metrics:
        fig, ax = plt.subplots(figsize=(1.4 + 1.2 * len(names), 4))
        wide = pd.concat({n: per_case[n][m] for n in names}, axis=1)
        for _, row in wide.iterrows():
            ax.plot(range(len(names)), row.to_numpy(), color="0.75", lw=0.8, zorder=1)
        for i, n in enumerate(names):
            df = models[n]
            lo = df.groupby("case_id")[m].min().reindex(wide.index)
            hi = df.groupby("case_id")[m].max().reindex(wide.index)
            v = wide[n]
            # the seed mean can fall ~1e-16 outside [min, max] by rounding
            yerr = [(v - lo).clip(lower=0), (hi - v).clip(lower=0)]
            ax.errorbar(
                np.full(len(v), i), v, yerr=yerr, fmt="o", ms=3.5, color="0.15", ecolor="0.45", elinewidth=0.8, zorder=2
            )
            ax.hlines(v.median(), i - 0.25, i + 0.25, color="C3", lw=2, zorder=3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["{}\n(n={})".format(n, per_case[n][m].notna().sum()) for n in names])
        d = direction(m)
        ax.set_ylabel(m + ("  (higher is better)" if d > 0 else "  (lower is better)" if d < 0 else ""))
        ax.set_title("one line per test case; bars = range over seeds; red = median", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "plots", m + ".png"), dpi=200)
        plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    models = dict(load_model(s) for s in args.model)

    subset = None
    if args.cases:
        subset = read_list(args.cases)
        for name in models:
            df = models[name]
            missing = sorted(set(subset) - set(df["case_id"]))
            if missing:
                raise SystemExit("--cases: {} cases not evaluated for model {}: {}".format(len(missing), name, missing[:5]))
            models[name] = df[df["case_id"].isin(subset)].copy()

    any_df = next(iter(models.values()))
    metrics = args.metrics or [m for m in DEFAULT_METRICS if m in any_df.columns]
    rng = np.random.default_rng(args.boot_seed)

    seeds, spread, seed_pairs = seed_tables(models, metrics, args.unpaired)
    seeds.to_csv(os.path.join(args.out_dir, "seeds.tsv"), sep="\t", index=False)
    spread.to_csv(os.path.join(args.out_dir, "seed_spread.tsv"), sep="\t", index=False)
    seed_pairs.to_csv(os.path.join(args.out_dir, "seed_pairs.tsv"), sep="\t", index=False)
    robust = seed_robustness(seed_pairs)
    robust.to_csv(os.path.join(args.out_dir, "seed_robustness.tsv"), sep="\t", index=False)

    per_case = {n: df.groupby("case_id")[metrics].mean() for n, df in models.items()}
    pd.concat(per_case, axis=1).to_csv(os.path.join(args.out_dir, "per_case.tsv"), sep="\t")

    summary_table(per_case, metrics, args.n_boot, rng).to_csv(os.path.join(args.out_dir, "summary.tsv"), sep="\t", index=False)
    pw, pairs = pairwise_table(per_case, metrics, args.unpaired, args.n_boot, rng)
    pw.to_csv(os.path.join(args.out_dir, "pairwise.tsv"), sep="\t", index=False)

    with open(os.path.join(args.out_dir, "protocol.txt"), "w") as f:
        f.write("date: {}\n".format(datetime.datetime.now().isoformat(timespec="seconds")))
        f.write("command: {}\n".format(" ".join(sys.argv)))
        for name, df in models.items():
            for src in df["source_file"].unique():
                f.write("input {}: {} md5={}\n".format(name, src, md5(src)))
        if args.cases:
            f.write("subset: {} md5={} n={}\n".format(args.cases, md5(args.cases), len(subset)))
        f.write("metrics: {}\n".format(", ".join(metrics)))
        f.write("unit of analysis: test case (seed-averaged)\n")
        f.write(
            "multiple comparisons: {} = {} model pairs x {} metrics (Holm and Bonferroni)\n".format(
                len(pw), len(pairs), len(metrics)
            )
        )
        f.write("bootstrap: {} resamples, seed {}\n".format(args.n_boot, args.boot_seed))

    if args.plots:
        make_plots(models, per_case, metrics, args.out_dir)

    print("Comparisons corrected: {} ({} model pairs x {} metrics)".format(len(pw), len(pairs), len(metrics)))
    if len(pw):
        cols = ["metric", "A", "B", "test", "n", "HL_diff_A_minus_B", "HL_CI95_low", "HL_CI95_high", "better", "p_holm"]
        print(pw[cols].to_string(index=False))
    if len(robust):
        print("\nSeed robustness (each seed of A vs each seed of B):")
        print(robust.to_string(index=False))


if __name__ == "__main__":
    main()
