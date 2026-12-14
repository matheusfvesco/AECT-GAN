"""Freeze the temporal-proximity subset of the real test set (Asana D02, D02.01).

Editor point 1 / Reviewer 2 point 3: repeat the main analysis on the test pairs
whose CT and X-ray were acquired closest in time. The rule must be written down
before any metric is looked at, and must not change patients, series or splits.

Input: the per-pair interval table from the D01 audit (NeX2ct-GAN), CSV or TSV,
with a case id column and the CT-X-ray interval in days. Optional boolean
column(s) mark pairs to exclude (e.g. treatment between the exams).

    python temporal_subset.py --intervals d01_intervals.tsv \
        --test_list data/splits_rev1/real_test.txt \
        --max_days 30 --exclude_col treatment_between \
        --out data/splits_rev1/real_test_temporal.txt

The output is a case list with a header that records the rule, the date, and
the MD5 of the inputs. Pass it to stats_revision.py with --cases. If the output
already exists with a different rule, the script stops (use --force only when
the authors agree to change the pre-registered rule, and say so in the paper).
No metric file is read here.
"""

import argparse
import datetime
import hashlib
import os
import re
import sys

import pandas as pd

ID_CANDIDATES = ("case_id", "case", "pair_id", "patient_id", "PatientID")
DAYS_CANDIDATES = ("interval_days", "delta_days", "days", "ct_xray_days", "abs_interval_days")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def read_table(path):
    sep = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep, dtype=str)


def pick(df, given, candidates, what):
    if given:
        if given not in df.columns:
            raise SystemExit("column '{}' not in {}".format(given, list(df.columns)))
        return given
    for c in candidates:
        if c in df.columns:
            return c
    raise SystemExit("no {} column found; pass it explicitly (columns: {})".format(what, list(df.columns)))


def truthy(v):
    return str(v).strip().lower() in {"1", "true", "yes", "y", "sim", "s"}


def rule_text(args):
    parts = ["abs(CT-X-ray interval) <= {:g} days".format(args.max_days)]
    for c in args.exclude_col:
        parts.append("exclude pairs with {} = true".format(c))
    parts.append("pairs with unknown interval are excluded")
    return "; ".join(parts)


def frozen_rule(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            m = re.match(r"# rule: (.*)", line.rstrip("\n"))
            if m:
                return m.group(1)
    return ""


def select(table, test_cases, id_col, days_col, max_days, exclude_cols):
    """Return (selected, report) where report has one row per test case."""
    t = table.set_index(id_col)
    rows = []
    for case in test_cases:
        if case not in t.index:
            rows.append({"case_id": case, "interval_days": None, "included": False, "reason": "not in D01 table"})
            continue
        r = t.loc[case]
        if isinstance(r, pd.DataFrame):
            raise SystemExit("case {} appears more than once in the interval table".format(case))
        try:
            days = abs(float(r[days_col]))
        except (TypeError, ValueError):
            days = None
        if days is None or days != days:
            rows.append({"case_id": case, "interval_days": None, "included": False, "reason": "interval unknown"})
            continue
        excl = [c for c in exclude_cols if truthy(r[c])]
        if excl:
            rows.append({"case_id": case, "interval_days": days, "included": False, "reason": "excluded: " + ",".join(excl)})
        elif days > max_days:
            rows.append({"case_id": case, "interval_days": days, "included": False, "reason": "interval > {:g} d".format(max_days)})
        else:
            rows.append({"case_id": case, "interval_days": days, "included": True, "reason": ""})
    report = pd.DataFrame(rows)
    return report.loc[report["included"], "case_id"].tolist(), report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--intervals", required=True, help="D01 per-pair table (csv/tsv)")
    p.add_argument("--test_list", required=True, help="real test list, e.g. data/splits_rev1/real_test.txt")
    p.add_argument("--max_days", type=float, required=True, help="pre-registered maximum |interval| in days")
    p.add_argument("--id_col", default="")
    p.add_argument("--days_col", default="")
    p.add_argument("--exclude_col", action="append", default=[], help="boolean column; true = exclude (repeatable)")
    p.add_argument("--out", required=True, help="output case list (header records the rule)")
    p.add_argument("--force", action="store_true", help="overwrite a frozen subset that used another rule")
    args = p.parse_args(argv)

    table = read_table(args.intervals)
    id_col = pick(table, args.id_col, ID_CANDIDATES, "case id")
    days_col = pick(table, args.days_col, DAYS_CANDIDATES, "interval (days)")
    for c in args.exclude_col:
        pick(table, c, (), c)
    test_cases = read_list(args.test_list)

    rule = rule_text(args)
    old = frozen_rule(args.out)
    if old is not None and old != rule and not args.force:
        raise SystemExit("{} is frozen with another rule:\n  {}\nnew rule:\n  {}\n(use --force only if the authors agreed)".format(args.out, old, rule))

    selected, report = select(table, test_cases, id_col, days_col, args.max_days, args.exclude_col)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="\n") as f:
        f.write("# D02 temporal subset of the real test set\n")
        f.write("# rule: {}\n".format(rule))
        f.write("# created: {}\n".format(datetime.datetime.now().isoformat(timespec="seconds")))
        f.write("# intervals: {} md5={} (id={}, days={})\n".format(args.intervals, md5(args.intervals), id_col, days_col))
        f.write("# test_list: {} md5={} n={}\n".format(args.test_list, md5(args.test_list), len(test_cases)))
        f.write("# selected: {} of {}\n".format(len(selected), len(test_cases)))
        for c in selected:
            f.write(c + "\n")
    report_path = os.path.splitext(args.out)[0] + "_report.tsv"
    report.to_csv(report_path, sep="\t", index=False)

    print("rule: " + rule)
    print("selected {} of {} test cases -> {}".format(len(selected), len(test_cases), args.out))
    print(report.to_string(index=False))
    if len(selected) < 5:
        print("WARNING: fewer than 5 cases; report per case only, no test statistics.", file=sys.stderr)


if __name__ == "__main__":
    main()
