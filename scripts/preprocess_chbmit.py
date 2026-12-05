"""Filter + decimate CHB-MIT EDFs once and cache them as float16 .npy.

    python scripts/preprocess_chbmit.py --root data/chbmit --cache data/cache --patients chb01 chb02
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seizure.data.chbmit import cache_patient  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--patients", nargs="+", required=True)
ap.add_argument("--fs", type=float, default=128.0)
a = ap.parse_args()
for p in a.patients:
    cache_patient(a.root, a.cache, p, fs_out=a.fs)
