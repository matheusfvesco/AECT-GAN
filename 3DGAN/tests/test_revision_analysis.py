# Tests for stats_revision.py, temporal_subset.py and split_summary.py.
# Run from 3DGAN/:  python -m pytest tests -q   (no GPU, no data)
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import split_summary  # noqa: E402
import stats_revision as sr  # noqa: E402
import temporal_subset as ts  # noqa: E402

CASES = ["LIDC-IDRI-{:04d}".format(i) for i in range(1, 21)]


def write_run(path, model, seed, shift, rng, cases=CASES):
    n = len(cases)
    base = rng.normal(0.6, 0.05, n)
    df = pd.DataFrame(
        {
            "case_id": cases,
            "model": model,
            "seed": seed,
            "SSIM_3D": base + shift + rng.normal(0, 0.005, n),
            "lung_Dice": 0.8 + shift + rng.normal(0, 0.01, n),
            "lung_HD95": 10 - 20 * shift + rng.normal(0, 0.3, n),
            "lung_VolDiff_pct": rng.normal(-5, 3, n),
        }
    )
    df.to_csv(path, sep="\t", index=False)
    return str(path)


# ------------------------------------------------------------------ effect sizes
def test_hodges_lehmann_and_rank_biserial():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert sr.hodges_lehmann_paired(x + 1, x) == pytest.approx(1.0)
    assert sr.rank_biserial_paired(x + 1, x) == pytest.approx(1.0)
    assert sr.rank_biserial_paired(x, x + 1) == pytest.approx(-1.0)
    assert sr.hodges_lehmann_unpaired(x + 10, x) == pytest.approx(10.0)


def test_holm_is_monotone_and_bounded():
    p = [0.01, 0.04, 0.03, 0.5]
    adj = sr.holm(p)
    assert adj[0] == pytest.approx(0.04)
    assert all(a >= b for a, b in zip(adj, p))
    assert adj.max() <= 1.0


def test_direction():
    assert sr.direction("SSIM_3D") == 1
    assert sr.direction("lung_Dice") == 1
    assert sr.direction("lung_HD95") == -1
    assert sr.direction("LPIPS_slice_mean") == -1
    assert sr.direction("lung_AbsVolDiff_pct") == -1


# ------------------------------------------------------------------ full run
def test_stats_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    e = [write_run(tmp_path / "E_{}.tsv".format(s), "E", s, 0.0, rng) for s in (1, 2, 3)]
    m = [write_run(tmp_path / "M_{}.tsv".format(s), "M", s, 0.05, rng) for s in (1, 2, 3)]
    out = tmp_path / "stats"
    sr.main(["--model", "E=" + ",".join(e), "--model", "M=" + ",".join(m), "--out_dir", str(out), "--n_boot", "300"])

    pw = pd.read_csv(out / "pairwise.tsv", sep="\t")
    assert set(pw["test"]) == {"Wilcoxon signed-rank"}
    assert (pw["n"].astype(str) == "20").all()
    assert pw["n_comparisons"].iloc[0] == 4  # 1 pair x 4 metrics (AbsVolDiff derived)
    ssim = pw[pw["metric"] == "SSIM_3D"].iloc[0]
    assert ssim["better"] == "M"
    assert ssim["HL_CI95_high"] < 0  # E - M < 0
    hd = pw[pw["metric"] == "lung_HD95"].iloc[0]
    assert hd["better"] == "M"  # lower is better, M has lower HD95

    rob = pd.read_csv(out / "seed_robustness.tsv", sep="\t")
    r = rob[rob["metric"] == "SSIM_3D"].iloc[0]
    assert r["seed_pairings"] == 9 and r["favour_B"] == 9

    spread = pd.read_csv(out / "seed_spread.tsv", sep="\t")
    assert (spread["n_seeds"] == 3).all()
    summ = pd.read_csv(out / "summary.tsv", sep="\t")
    assert (summ["median_CI95_low"] <= summ["median"]).all()
    assert (out / "protocol.txt").read_text().count("md5=") == 6


def test_different_case_sets_are_unpaired(tmp_path):
    rng = np.random.default_rng(2)
    other = ["CASE-{:03d}".format(i) for i in range(30)]
    c = write_run(tmp_path / "C.tsv", "C", 0, 0.0, rng, cases=other)
    e = write_run(tmp_path / "E.tsv", "E", 0, 0.0, rng)
    out = tmp_path / "stats"
    sr.main(["--model", "C=" + c, "--model", "E=" + e, "--out_dir", str(out), "--n_boot", "100"])
    pw = pd.read_csv(out / "pairwise.tsv", sep="\t")
    assert set(pw["test"]) == {"Mann-Whitney U"}
    assert pw["n"].iloc[0] == "30/20"


def test_cases_subset(tmp_path):
    rng = np.random.default_rng(3)
    e = write_run(tmp_path / "E.tsv", "E", 0, 0.0, rng)
    m = write_run(tmp_path / "M.tsv", "M", 0, 0.05, rng)
    sub = tmp_path / "sub.txt"
    sub.write_text("# rule: test\n" + "\n".join(CASES[:8]) + "\n")
    out = tmp_path / "stats"
    sr.main(["--model", "E=" + e, "--model", "M=" + m, "--cases", str(sub), "--out_dir", str(out), "--n_boot", "100"])
    summ = pd.read_csv(out / "summary.tsv", sep="\t")
    assert (summ["n"] == 8).all()
    bad = tmp_path / "bad.txt"
    bad.write_text("NOT-A-CASE\n")
    with pytest.raises(SystemExit):
        sr.main(["--model", "E=" + e, "--cases", str(bad), "--out_dir", str(out), "--n_boot", "10"])


# ------------------------------------------------------------------ D02 subset
def test_temporal_subset_rule_is_frozen(tmp_path):
    test_list = tmp_path / "real_test.txt"
    test_list.write_text("\n".join(CASES[:5]) + "\n")
    table = tmp_path / "d01.tsv"
    pd.DataFrame(
        {
            "case_id": CASES[:4],
            "interval_days": ["3", "-20", "400", ""],
            "treatment_between": ["no", "no", "no", "no"],
        }
    ).to_csv(table, sep="\t", index=False)
    out = tmp_path / "subset.txt"
    args = ["--intervals", str(table), "--test_list", str(test_list), "--out", str(out), "--exclude_col", "treatment_between"]
    ts.main(args + ["--max_days", "30"])
    lines = [l for l in out.read_text().splitlines() if not l.startswith("#")]
    assert lines == CASES[:2]  # |-20| <= 30, 400 too far, unknown and missing excluded
    rep = pd.read_csv(str(out).replace(".txt", "_report.tsv"), sep="\t")
    assert set(rep["reason"].fillna("")) >= {"interval unknown", "not in D01 table"}
    with pytest.raises(SystemExit):
        ts.main(args + ["--max_days", "60"])  # a different rule needs --force
    ts.main(args + ["--max_days", "60", "--force"])


# ------------------------------------------------------------------ R04 counts
def test_collection_and_patient_parsing():
    assert split_summary.collection("LIDC-IDRI-0021") == "LIDC-IDRI"
    assert split_summary.collection("ACRIN-NSCLC-FDG-PET-164") == "ACRIN-NSCLC-FDG-PET"
    assert split_summary.collection("AP-2BGM") == "AP"
    assert split_summary.collection("419639-000421") == "numeric id"
    assert split_summary.patient("LIDC-IDRI-0021_2") == "LIDC-IDRI-0021"


def test_split_summary_on_repo_lists(tmp_path):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "s.tsv"
    split_summary.main(
        [
            "--splits", os.path.join(here, "data", "splits_rev1"),
            "--c_train", os.path.join(here, "data", "train.txt"),
            "--c_test", os.path.join(here, "data", "test.txt"),
            "--out", str(out),
        ]
    )
    df = pd.read_csv(out, sep="\t")
    tot = df[df["collection"] == "ALL"].set_index("list")["cases"]
    assert tot["synthetic_train"] + tot["synthetic_test"] == 2228
    assert tot["train.txt"] + tot["test.txt"] == 1018
    assert tot["real_train"] + tot["real_test"] == 202
