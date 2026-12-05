#!/usr/bin/env bash
# Download CHB-MIT patients from PhysioNet (open access, ~42 GB total; ~1-3 GB per patient).
# Usage: bash scripts/download_chbmit.sh data/chbmit chb01 chb02 chb03 ...
set -euo pipefail
OUT=${1:-data/chbmit}; shift || true
PATIENTS=${@:-chb01 chb02 chb03 chb05 chb08}
BASE=https://physionet.org/files/chbmit/1.0.0
mkdir -p "$OUT"
for p in $PATIENTS; do
  echo "== $p"
  wget -q -r -N -c -np -nH --cut-dirs=3 -A "*.edf,*summary.txt" -P "$OUT" "$BASE/$p/"
done
# Faster alternative: aws s3 sync --no-sign-request s3://physionet-open/chbmit/1.0.0/chb01 $OUT/chb01
