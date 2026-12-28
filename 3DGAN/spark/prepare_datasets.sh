#!/usr/bin/env bash
# Unpack Matheus' processed datasets on the Spark and check them against the
# revision splits, then write spark/datasets.env for train_spark.sh.
#
# The three archives from Matheus (23/12/2026, ~213 GB in total):
#   GAN-dataset-complete-clipped-shifted.tar             synthetic X-rays -> model E (ROOT_E)
#   GAN-dataset-complete-clipped-shifted-real_mixed.tar  real where available -> model M (ROOT_M)
#   GAN-dataset-complete-clipped-shifted-real.tar        real X-rays only (test set R, ROOT_R)
#
#   bash spark/prepare_datasets.sh ~/work/*.tar   # DATA_DIR defaults to ~/work/aect-gan/data
#   DELETE_TAR=1 ...      # remove each .tar after it is unpacked (saves ~213 GB)
#   bash spark/prepare_datasets.sh               # no args: only re-check DATA_DIR
#
# Better on the lab cluster (no second copy, stays under the 500 GB "tell the
# admin" line of guide 18.3): stream each archive from the PC to dgx2, where
# ~/work lives (Windows cmd.exe, not PowerShell, which breaks binary pipes):
#   ssh dgx2 "mkdir -p ~/work/aect-gan/data/E && tar -xf - -C ~/work/aect-gan/data/E" < GAN-dataset-complete-clipped-shifted.tar
# (same for M with -real_mixed.tar and R with -real.tar), then run this script
# with no arguments to check them.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "${GAN_DIR}"
DATA_DIR=${DATA_DIR:-${BIG_DIR}/data}   # ~215 GB
SPLITS=${SPLITS:-./data/splits_rev1}
mkdir -p "${DATA_DIR}"

for tar in "$@"; do
  case "$(basename "$tar")" in
    *-real_mixed.tar) dest=M ;;
    *-real.tar)       dest=R ;;
    *.tar)            dest=E ;;
    *) echo "skip $tar (not a .tar)"; continue ;;
  esac
  need=$(( $(stat -c %s "$tar") / 1024 / 1024 / 1024 + 5 ))
  free=$(df -BG --output=avail "${DATA_DIR}" | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$need" ] || { echo "ERROR: ${free} GB free in ${DATA_DIR}, ${need} GB needed for $tar" >&2; exit 1; }
  echo "[$(date -Iseconds)] unpack $(basename "$tar") -> ${DATA_DIR}/${dest}"
  mkdir -p "${DATA_DIR}/${dest}"
  tar -xf "$tar" -C "${DATA_DIR}/${dest}"
  [ "${DELETE_TAR:-0}" = "1" ] && rm -v "$tar"
done

# folder that directly holds <case>/ct_xray_data.h5 (the archive may add a top folder)
root_of() {
  local f; f=$(find "$1" -maxdepth 4 -name ct_xray_data.h5 -print -quit 2>/dev/null || true)
  [ -n "$f" ] && dirname "$(dirname "$f")"
}

check() {  # check <label> <root> <list>...
  local label=$1 root=$2; shift 2
  local have; have=$(mktemp)
  find "$root" -mindepth 2 -maxdepth 2 -name ct_xray_data.h5 -printf '%h\n' | xargs -r -n1 basename | sort > "$have"
  echo "== ${label}: ${root} ($(wc -l < "$have") cases)"
  local all; all=$(mktemp)
  for l in "$@"; do
    local miss; miss=$(sort "$l" | comm -23 - "$have" | wc -l)
    echo "   $(basename "$l"): $(grep -c . "$l") listed, ${miss} missing"
    [ "$miss" = 0 ] || { sort "$l" | comm -23 - "$have" | head -5 | sed 's/^/     missing: /'; bad=1; }
    cat "$l" >> "$all"
  done
  echo "   not in any list: $(sort -u "$all" | comm -13 - "$have" | tr '\n' ' ')"
  rm -f "$have" "$all"
}

bad=0
# TEST_ONLY=1: only the test lists must be present (send_test_subset.py, evaluation)
if [ "${TEST_ONLY:-0}" = "1" ]; then TR_E=""; TR_M=""; TR_R=""; else
  TR_E="${SPLITS}/synthetic_train.txt"; TR_M="${SPLITS}/mixed_train.txt"; TR_R="${SPLITS}/real_train.txt"; fi
ROOT_E=$(root_of "${DATA_DIR}/E" || true); ROOT_M=$(root_of "${DATA_DIR}/M" || true); ROOT_R=$(root_of "${DATA_DIR}/R" || true)
[ -n "${ROOT_E}" ] && check E "${ROOT_E}" ${TR_E} "${SPLITS}/synthetic_test.txt" || echo "== E: no dataset in ${DATA_DIR}/E"
[ -n "${ROOT_M}" ] && check M "${ROOT_M}" ${TR_M} "${SPLITS}/mixed_test.txt" || echo "== M: no dataset in ${DATA_DIR}/M"
[ -n "${ROOT_R}" ] && check R "${ROOT_R}" ${TR_R} "${SPLITS}/real_test.txt" || echo "== R: no dataset in ${DATA_DIR}/R"

cat > "${SPARK_DIR}/datasets.env" <<ENV
# written by spark/prepare_datasets.sh on $(date -Iseconds); source it before train_spark.sh
export ROOT_E=${ROOT_E}
export ROOT_M=${ROOT_M}
export ROOT_R=${ROOT_R}
ENV
echo "Wrote spark/datasets.env:"; cat "${SPARK_DIR}/datasets.env"
[ -z "${ROOT_M}" ] || spark_exec python spark/check_env.py --dataroot "${ROOT_M}" --list "${SPLITS}/mixed_test.txt" | grep -E "dataset|checks" || true
exit ${bad}
