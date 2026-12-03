"""Patient-level checks of the revision splits (Asana M01.4 / D07).

Checks, per patient (LIDC cases are reduced to LIDC-IDRI-XXXX):
  * no patient in both train and test of the same split (synthetic, real, mixed);
  * real pairs are a subset of the synthetic/mixed split on the same side;
  * no test patient (real or synthetic) is in the training list of Model C
    (the published AECT-GAN LIDC split, data/train.txt);
  * the new splits use the same set of patients as the old ones.

Usage:
    python check_splits.py --new data/splits_rev1 --old data --c_train data/train.txt
Exit code 1 if any leakage check fails.
"""

import argparse
import hashlib
import os
import re
import sys

NAMES = [
    "synthetic_train", "synthetic_test",
    "real_train", "real_test",
    "mixed_train", "mixed_test",
]


def read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def patient(case):
    m = re.match(r"(LIDC-IDRI-\d{4})", case)
    return m.group(1) if m else case


def patients(cases):
    return {patient(c) for c in cases}


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load(folder):
    return {n: read_list(os.path.join(folder, n + ".txt")) for n in NAMES}


def check(folder, c_train, label):
    s = load(folder)
    ok = True
    print("== {} ({})".format(label, folder))
    for n in NAMES:
        dup = len(s[n]) - len(set(s[n]))
        print("  {:16s} n={:5d}  md5={}{}".format(
            n, len(s[n]), md5(os.path.join(folder, n + ".txt")),
            "  DUPLICATES={}".format(dup) if dup else ""))
    P = {n: patients(v) for n, v in s.items()}
    for kind in ("synthetic", "real", "mixed"):
        inter = P[kind + "_train"] & P[kind + "_test"]
        ok &= not inter
        print("  {} train and test: {}".format(kind, len(inter) or "0 (ok)"))
    for side in ("train", "test"):
        print("  real_{0} subset of synthetic_{0}: {1}".format(side, P["real_" + side] <= P["synthetic_" + side]))
    print("  mixed == synthetic lists: {}".format(
        s["mixed_train"] == s["synthetic_train"] and s["mixed_test"] == s["synthetic_test"]))
    for n in ("real_test", "synthetic_test"):
        lidc = {p for p in P[n] if p.startswith("LIDC-IDRI-")}
        leak = sorted(lidc & c_train)
        ok &= not leak
        print("  {}: {} LIDC patients, {} in Model C training{}".format(
            n, len(lidc), len(leak), " -> " + ", ".join(leak) if leak else " (ok)"))
    return s, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="data/splits_rev1")
    ap.add_argument("--old", default=None, help="folder with the splits used in the manuscript")
    ap.add_argument("--c_train", default="data/train.txt", help="Model C training list (LIDC)")
    a = ap.parse_args()

    c_train = patients(read_list(a.c_train))
    print("Model C training list: {} cases, {} patients".format(len(read_list(a.c_train)), len(c_train)))
    new, ok = check(a.new, c_train, "new")
    if a.old:
        old, _ = check(a.old, c_train, "old (manuscript)")
        u = lambda s, k: set(s[k + "_train"]) | set(s[k + "_test"])
        print("== old vs new")
        for k in ("synthetic", "real"):
            print("  same {} cases overall: {}".format(k, u(old, k) == u(new, k)))
        for n in ("real_test", "synthetic_test"):
            o, nw = set(old[n]), set(new[n])
            print("  {}: kept {}, removed {}, added {}".format(n, len(o & nw), len(o - nw), len(nw - o)))
    print("RESULT:", "OK" if ok else "LEAKAGE FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
