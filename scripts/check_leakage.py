"""Task 1.3 - Automated zero-leakage verification. Exits non-zero if anything overlaps.

Checks (pairwise across train/val/test):
  1. no shared row ids
  2. no shared Bikol / Tagalog / English sentence (case- and punctuation-insensitive)
  3. no shared template skeleton (name-masked), i.e. no near-duplicates
  4. split sizes within 1.5 percentage points of 70/15/15
Run: python scripts/check_leakage.py
"""
import itertools
import sys
from pathlib import Path

import pandas as pd

from common import match_key, skeleton

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
TARGETS = {"train": 0.70, "val": 0.15, "test": 0.15}


def main():
    sp = {k: pd.read_csv(PROC / f"{k}.csv", keep_default_na=False) for k in TARGETS}
    total = sum(len(v) for v in sp.values())
    failures = []

    for a, b in itertools.combinations(sp, 2):
        if set(sp[a].id) & set(sp[b].id):
            failures.append(f"id overlap {a}/{b}")
        for col in ("bcl", "tgl", "eng"):
            ov = set(sp[a][col].map(match_key)) & set(sp[b][col].map(match_key))
            if ov:
                failures.append(f"{col} sentence overlap {a}/{b}: {len(ov)}")
        ov = set(sp[a].bcl.map(skeleton)) & set(sp[b].bcl.map(skeleton))
        if ov:
            failures.append(f"template overlap {a}/{b}: {len(ov)} e.g. {sorted(ov)[:3]}")

    for k, t in TARGETS.items():
        pct = len(sp[k]) / total
        print(f"{k:5s} {len(sp[k]):5d} rows  {100*pct:5.2f}%  (target {100*t:.0f}%)")
        if abs(pct - t) > 0.015:
            failures.append(f"{k} share {pct:.3f} off target {t}")

    if failures:
        print("\nLEAKAGE CHECK FAILED:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("\nLEAKAGE CHECK PASSED: zero overlap of ids, sentences (bcl/tgl/eng) and templates; split ratios OK.")


if __name__ == "__main__":
    main()
