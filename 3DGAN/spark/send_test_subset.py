"""Stream only the test cases of one of Matheus' dataset archives (~102 GB
each) to the Spark, so evaluation needs ~21 GB on the wire instead of 213 GB.
Runs on the PC that holds the .tar (Windows: from cmd.exe, not PowerShell,
which breaks binary pipes). Opens the archive seekable ("r:"), so the data of
the training cases is skipped, not read; writes a tar of
the selected cases to stdout:

  python send_test_subset.py GAN-dataset-complete-clipped-shifted.tar ^
      ..\\data\\splits_rev1\\synthetic_test.txt ^
      | ssh dgx2 "mkdir -p ~/work/aect-gan/data/E && tar -xf - -C ~/work/aect-gan/data/E"
  (same with -real_mixed.tar + mixed_test.txt -> data/M,
   and -real.tar + real_test.txt -> data/R)

A case is kept when a folder in its member path equals a name in the lists,
so a top folder in the archive does not matter. Progress goes to stderr.
"""
import sys
import tarfile


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, lists = sys.argv[1], sys.argv[2:]
    keep = set()
    for path in lists:
        with open(path) as f:
            keep.update(line.strip() for line in f if line.strip())
    found, sent = set(), 0
    with tarfile.open(src, "r:") as tin, tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tout:
        for m in tin:
            parts = m.name.replace("\\", "/").split("/")
            hit = next((p for p in parts if p in keep), None)
            if hit is None:
                continue
            if m.isfile():
                tout.addfile(m, tin.extractfile(m))
                sent += m.size
                if hit not in found:
                    found.add(hit)
                    print(f"{len(found)}/{len(keep)} {hit} ({sent / 2**30:.1f} GiB sent)", file=sys.stderr, flush=True)
            elif m.isdir():
                tout.addfile(m)
    missing = sorted(keep - found)
    print(f"done: {len(found)} of {len(keep)} cases, {sent / 2**30:.1f} GiB", file=sys.stderr)
    if missing:
        print(f"MISSING {len(missing)}: {missing[:10]}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
