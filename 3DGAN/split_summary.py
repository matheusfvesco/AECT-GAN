"""Case and patient counts per split and source collection (Asana R04, Fig. 1;
Reviewer 2 minor 1 and 4; supports D06).

    python split_summary.py --splits data/splits_rev1 --c_train data/train.txt \
        --c_test data/test.txt --out revision_results/split_summary.tsv

Counts come only from the split lists, so they match what each model was
trained and tested on. A patient is a LIDC-IDRI-XXXX id, otherwise the case id
itself (same rule as check_splits.py).

Collection: without --manifest it is only a guess from the case id prefix
(LIDC-IDRI-0001 -> LIDC-IDRI, TCGA-17-... -> TCGA); many ids (C095, A829297,
R0274...) have no readable prefix and end up as "other". For the paper, pass the
D00 provenance manifest from NeX2ct-GAN (--manifest, columns case_id and
collection), so every case gets its TCIA collection.
"""

import argparse
import os
import re

import pandas as pd

LISTS = [
    ("E", "train", "synthetic_train"),
    ("E", "test (synthetic)", "synthetic_test"),
    ("M", "train", "mixed_train"),
    ("M", "train, real X-ray pairs", "real_train"),
    ("C/E/M", "test (real X-ray)", "real_test"),
]


def read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


GROUPS = ("TCGA", "MIDRC-RICORD-1B", "LCTSC", "MIDI")


def collection(case):
    if case.startswith("LIDC-IDRI"):
        return "LIDC-IDRI"
    for g in GROUPS:
        if case.startswith(g):
            return g
    m = re.match(r"^(.*?)[-_][^-_]+$", case)
    if not m:
        return "other"
    prefix = m.group(1)
    if re.fullmatch(r"[0-9-]+", prefix):
        return "numeric id"
    return prefix


def patient(case):
    m = re.match(r"(LIDC-IDRI-\d{4})", case)
    return m.group(1) if m else case


def summarize(lists, manifest=None):
    rows = []
    for model, part, name, cases in lists:
        df = pd.DataFrame({"case": cases})
        guess = df["case"].map(collection)
        df["collection"] = df["case"].map(manifest).fillna(guess) if manifest else guess
        df["patient"] = df["case"].map(patient)
        rows.append({"model": model, "part": part, "list": name, "collection": "ALL", "cases": len(df), "patients": df["patient"].nunique()})
        for col, g in df.groupby("collection"):
            rows.append({"model": model, "part": part, "list": name, "collection": col, "cases": len(g), "patients": g["patient"].nunique()})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", default="data/splits_rev1")
    p.add_argument("--c_train", default="data/train.txt", help="Model C training list (published AECT-GAN split)")
    p.add_argument("--c_test", default="data/test.txt", help="Model C synthetic test list")
    p.add_argument("--manifest", default="", help="csv/tsv with case_id and collection (D00 provenance)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    manifest = None
    if args.manifest:
        sep = "\t" if args.manifest.lower().endswith((".tsv", ".txt")) else ","
        mf = pd.read_csv(args.manifest, sep=sep, dtype=str)
        manifest = dict(zip(mf["case_id"], mf["collection"]))

    lists = [(m, part, n, read_list(os.path.join(args.splits, n + ".txt"))) for m, part, n in LISTS]
    lists.insert(0, ("C", "test (synthetic)", os.path.basename(args.c_test), read_list(args.c_test)))
    lists.insert(0, ("C", "train", os.path.basename(args.c_train), read_list(args.c_train)))
    df = summarize(lists, manifest)
    df["collection_source"] = "manifest" if manifest else "id prefix (guess)"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    tot = df[df["collection"] == "ALL"]
    print(tot[["model", "part", "list", "cases", "patients"]].to_string(index=False))
    syn = {r["list"]: r["cases"] for _, r in tot.iterrows()}
    print(
        "\nC: {} + {} = {} cases; E/M: {} + {} = {} cases".format(
            syn[os.path.basename(args.c_train)],
            syn[os.path.basename(args.c_test)],
            syn[os.path.basename(args.c_train)] + syn[os.path.basename(args.c_test)],
            syn["synthetic_train"],
            syn["synthetic_test"],
            syn["synthetic_train"] + syn["synthetic_test"],
        )
    )
    print("full table -> {}".format(args.out))


if __name__ == "__main__":
    main()
