"""Task 1.3 - Leakage-safe 70/15/15 split.

Sentences that differ only by the person named (e.g. 'Nagkakan si Maria.' / 'Nagkakan si Juan.')
share a template skeleton. They are kept together in ONE split, so the test set never contains a
near-copy of a training sentence. Split is seeded and reproducible.

Input : data/processed/corpus_clean.csv
Output: data/processed/{train,val,test}.csv/.json, results/split_summary.json
Run   : python scripts/split_data.py
"""
import json
import random
from pathlib import Path

import pandas as pd

from common import SEED, skeleton

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REP = ROOT / "results"
TARGETS = {"train": 0.70, "val": 0.15, "test": 0.15}


def main():
    df = pd.read_csv(PROC / "corpus_clean.csv", keep_default_na=False)
    df["template_group"] = df.bcl.map(skeleton)
    groups = list(df.groupby("template_group").indices.items())  # (skeleton, row positions)
    random.Random(SEED).shuffle(groups)
    groups.sort(key=lambda g: -len(g[1]))  # place big groups first -> tighter ratios (stable after shuffle)

    n = len(df)
    assigned = {k: [] for k in TARGETS}
    for _, idx in groups:
        # give the group to the split currently furthest below its target share
        deficit = {k: TARGETS[k] * n - len(assigned[k]) for k in TARGETS}
        assigned[max(deficit, key=deficit.get)].extend(idx)

    summary = {"seed": SEED, "total": n, "n_template_groups": len(groups)}
    for name, idx in assigned.items():
        part = df.iloc[sorted(idx)].copy()
        part.insert(1, "split", name)
        part.to_csv(PROC / f"{name}.csv", index=False, encoding="utf-8")
        part.to_json(PROC / f"{name}.json", orient="records", force_ascii=False, indent=1)
        summary[name] = {"rows": len(part), "pct": round(100 * len(part) / n, 2),
                         "template_groups": int(part.template_group.nunique())}
    (REP / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
