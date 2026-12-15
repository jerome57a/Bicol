"""Phase 4 (Task 4.3): pick 30-50 mis-translated sentences and categorise the errors.

Usage:
    python scripts/error_analysis.py --direction bcl-eng            # 40 worst sentences
    python scripts/error_analysis.py --direction bcl-eng --n 50

Reads  results/predictions_<direction>.csv  (from evaluate.py)
Writes results/error_analysis_<direction>.csv   - edit `reviewed_category` / `note` by hand
       results/error_analysis_<direction>.md    - counts + full table (report 5.3 and Appendix A)
After reviewing the CSV, re-run with --from-reviewed to rebuild the .md from your corrected labels.

Categories (from the project instructions):
  1. Untranslated Tokens (OOV)        - output still contains source-language words
  2. Morphological / Prefix errors    - right word stems, wrong affix / inflected form
  3. Word Order / Syntactic           - right words, wrong order
  4. Other (lexical / meaning)        - wrong word choice (evidence names the words, and any
                                        source word never seen in training = OOV)
The category is assigned by RULES (a first pass). Review the `category` column by hand and
correct it in the CSV (`reviewed_category`) before reporting - rules are not a linguist.
"""
import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
WORD = re.compile(r"[\w'-]+", re.UNICODE)


def toks(s):
    return WORD.findall(str(s).lower())


def train_source_vocab(direction):
    """Bikol words seen in training - a source word outside this set is out-of-vocabulary (OOV)."""
    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv", keep_default_na=False)
    return {w for s in train[direction.split("-")[0]] for w in toks(s)}


def categorise(source, ref, hyp, train_vocab=frozenset()):
    """Rule-based first pass. Returns (category, evidence)."""
    s, r, h = toks(source), toks(ref), toks(hyp)
    oov = [w for w in s if train_vocab and w not in train_vocab]
    oov_note = f"; source word(s) unseen in training: {', '.join(oov)}" if oov else ""
    if not h:
        return "Other (lexical / meaning)", "empty output" + oov_note
    # 1. untranslated: output words copied from the source that are not in the reference
    copied = [w for w in h if w in set(s) and w not in set(r)]
    if len(copied) / len(h) >= 0.3:
        return "Untranslated Tokens (OOV)", f"copied from source: {', '.join(copied[:4])}" + oov_note
    # 2. word order: the words they share appear in a different order
    shared_h = [w for w in h if w in set(r)]
    shared_r = [w for w in r if w in set(h)]
    if sorted(h) == sorted(r) or (len(shared_h) >= 2 and sorted(shared_h) == sorted(shared_r) and shared_h != shared_r):
        return "Word Order / Syntactic", "same words, different order" + oov_note
    # 3. morphological: an unmatched word pair sharing a stem but differing in affix/inflection
    miss_h = [w for w in h if w not in set(r)]
    miss_r = [w for w in r if w not in set(h)]
    pairs = [(x, y) for x in miss_h for y in miss_r
             if len(x) >= 3 and len(y) >= 3 and SequenceMatcher(None, x, y).ratio() >= 0.7]
    if pairs:
        return "Morphological / Prefix", f"'{pairs[0][0]}' instead of '{pairs[0][1]}'" + oov_note
    # 4. otherwise a wrong word choice; name the words that differ
    diff = f"'{' '.join(miss_h) or '-'}' instead of '{' '.join(miss_r) or '-'}'"
    return "Other (lexical / meaning)", "wrong word: " + diff + oov_note


def md_cell(x):
    return str(x).replace("|", "/").replace("\n", " ")


def write_md(df, direction, cat_col, note_col):
    counts = df[cat_col].value_counts()
    lines = [f"# Error analysis - {direction} ({len(df)} mistranslated test sentences, fine-tuned model)", "",
             f"Category source: `{cat_col}`" + (" (rule-based first pass - review by hand!)" if cat_col == "category" else " (reviewed by hand)"), "",
             "## Count per category (report 5.3)", "", "| Category | Count | Share |", "|---|---|---|"]
    lines += [f"| {k} | {v} | {v / len(df):.0%} |" for k, v in counts.items()]
    lines += ["", "## Table A1 - complete error analysis log (Appendix A)", "",
              "| No. | Source sentence | Reference translation | System output | Error category | Note |",
              "|---|---|---|---|---|---|"]
    for i, (_, r) in enumerate(df.iterrows(), 1):
        lines.append(f"| {i} | {md_cell(r['source'])} | {md_cell(r['reference'])} | {md_cell(r['finetuned'])} | "
                     f"{md_cell(r[cat_col])} | {md_cell(r[note_col])} |")
    (OUT / f"error_analysis_{direction}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(counts.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", default="bcl-eng", choices=["bcl-eng", "bcl-tgl"])
    ap.add_argument("--n", type=int, default=40, help="30-50 sentences (project requirement)")
    ap.add_argument("--from-reviewed", action="store_true",
                    help="rebuild the .md from the hand-reviewed CSV instead of re-selecting sentences")
    a = ap.parse_args()
    csv = OUT / f"error_analysis_{a.direction}.csv"

    if a.from_reviewed:
        df = pd.read_csv(csv, keep_default_na=False)
        missing = (df["reviewed_category"].str.strip() == "").sum()
        if missing:
            raise SystemExit(f"{missing} rows still have an empty reviewed_category in {csv}")
        df["note"] = [n or e for n, e in zip(df["note"], df["evidence"])]
        write_md(df, a.direction, "reviewed_category", "note")
        return

    if not 30 <= a.n <= 50:
        raise SystemExit("--n must be between 30 and 50 (project requirement)")
    df = pd.read_csv(OUT / f"predictions_{a.direction}.csv", keep_default_na=False)
    df["sent_chrf"] = [sacrebleu.sentence_chrf(h, [r], word_order=2).score
                       for h, r in zip(df["finetuned"], df["reference"])]
    wrong = df[df["finetuned"].str.lower().str.strip(" .!?") != df["reference"].str.lower().str.strip(" .!?")]
    if len(wrong) < 30:
        print(f"WARNING: only {len(wrong)} test sentences are wrong; all of them are listed (spec asks for 30-50).")
    worst = wrong.sort_values("sent_chrf").head(a.n).copy()

    vocab = train_source_vocab(a.direction)
    cats = [categorise(s, r, h, vocab) for s, r, h in zip(worst["source"], worst["reference"], worst["finetuned"])]
    worst["category"] = [c[0] for c in cats]
    worst["evidence"] = [c[1] for c in cats]
    worst["reviewed_category"] = ""   # fill in by hand: rules are only a first pass
    worst["note"] = ""
    worst.to_csv(csv, index=False, encoding="utf-8")
    write_md(worst, a.direction, "category", "evidence")


if __name__ == "__main__":
    main()
