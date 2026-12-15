"""Task 1.4 - Baseline vocabulary analysis.

Computes: sentence-length distributions, type-token ratios (TTR), vocabulary overlap
(Bikol vs Tagalog vs English), and train->val/test OOV rates. Optionally measures
NLLB tokenizer fragmentation if `transformers` + network/cache are available (e.g. Colab).
External reference corpus (report Table 2.4): put plain sentences, one per line, at
data/external/reference_sentences.txt and name the corpus in data/external/REFERENCE_NAME.txt
(the Colab notebook downloads Tatoeba Tagalog for this). Mean length, size-matched TTR and
vocabulary overlap are then reported for Bikol vs. that reference. Without the file, the Tagalog
side of our own parallel corpus is used as the reference.

Run: python scripts/analyze_corpus.py
Out: results/corpus_stats.json, results/corpus_stats.md, results/fig_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import tokenize

ROOT = Path(__file__).resolve().parents[1]
PROC, REP = ROOT / "data" / "processed", ROOT / "results"
LANGS = {"bcl": "Bikol (Caramoran)", "tgl": "Tagalog", "eng": "English"}


def ttr(tokens):
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def size_matched_ttr(tokens, n, seed=42):
    """TTR falls as a corpus grows, so compare corpora on the same number of tokens (mean of 10 samples)."""
    if len(tokens) < n:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(10):
        start = rng.integers(0, len(tokens) - n + 1)
        vals.append(ttr(tokens[start:start + n]))
    return round(float(np.mean(vals)), 4)


def reference_comparison(full, bcl_tokens, bcl_vocab):
    """Report Table 2.4: our Bikol corpus vs a named reference corpus."""
    ext = ROOT / "data" / "external" / "reference_sentences.txt"
    if ext.exists():
        sents = [s.strip() for s in ext.read_text(encoding="utf-8").splitlines() if s.strip()]
        name_file = ext.parent / "REFERENCE_NAME.txt"
        name = name_file.read_text(encoding="utf-8").strip() if name_file.exists() else ext.name
    else:
        sents, name = list(full["tgl"]), "Tagalog side of this parallel corpus (no external file found)"
    ref_tokens = [w for s in sents for w in tokenize(s)]
    ref_vocab = set(ref_tokens)
    n = min(len(bcl_tokens), len(ref_tokens))
    return {
        "reference_name": name,
        "reference_sentences": len(sents),
        "mean_sentence_length": {"bcl": round(len(bcl_tokens) / len(full), 2),
                                 "reference": round(len(ref_tokens) / max(len(sents), 1), 2)},
        "ttr_size_matched_tokens": n,
        "ttr_size_matched": {"bcl": size_matched_ttr(bcl_tokens, n), "reference": size_matched_ttr(ref_tokens, n)},
        "pct_bcl_types_in_reference": round(100 * len(bcl_vocab & ref_vocab) / len(bcl_vocab), 2),
        "pct_bcl_tokens_in_reference": round(100 * np.mean([w in ref_vocab for w in bcl_tokens]), 2),
    }


def main():
    sp = {k: pd.read_csv(PROC / f"{k}.csv", keep_default_na=False) for k in ("train", "val", "test")}
    full = pd.concat(sp.values(), ignore_index=True)
    stats = {"rows": {k: len(v) for k, v in sp.items()} | {"all": len(full)}}

    # ---- 1. sentence length distributions (words)
    lens = {c: full[c].map(lambda s: len(tokenize(s))) for c in LANGS}
    stats["sentence_length_words"] = {
        c: {"mean": round(float(l.mean()), 2), "median": float(l.median()), "std": round(float(l.std()), 2),
            "min": int(l.min()), "max": int(l.max()), "p95": float(np.percentile(l, 95))}
        for c, l in lens.items()}
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(0.5, max(l.max() for l in lens.values()) + 1.5)
    for c, l in lens.items():
        ax.hist(l, bins=bins, alpha=0.55, label=LANGS[c])
    ax.set(xlabel="Words per sentence", ylabel="Sentences", title="Sentence length distribution")
    ax.legend(); fig.tight_layout(); fig.savefig(REP / "fig_sentence_lengths.png", dpi=150); plt.close(fig)

    # ---- 2. TTR (full corpus, and per split)
    toks = {c: [w for s in full[c] for w in tokenize(s)] for c in LANGS}
    stats["ttr_all"] = {c: {"tokens": len(t), "types": len(set(t)), "ttr": round(ttr(t), 4)} for c, t in toks.items()}
    stats["ttr_per_split"] = {
        k: {c: round(ttr([w for s in v[c] for w in tokenize(s)]), 4) for c in LANGS} for k, v in sp.items()}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([LANGS[c] for c in LANGS], [stats["ttr_all"][c]["ttr"] for c in LANGS], color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set(ylabel="Type-token ratio", title="TTR by language (full corpus)")
    fig.tight_layout(); fig.savefig(REP / "fig_ttr.png", dpi=150); plt.close(fig)

    # ---- 3. vocabulary overlap
    vocab = {c: set(t) for c, t in toks.items()}
    pairs = [("bcl", "tgl"), ("bcl", "eng"), ("tgl", "eng")]
    stats["vocab_overlap"] = {
        f"{a}_vs_{b}": {"shared_types": len(vocab[a] & vocab[b]), "jaccard": round(jaccard(vocab[a], vocab[b]), 4),
                        f"pct_{a}_types_in_{b}": round(100 * len(vocab[a] & vocab[b]) / len(vocab[a]), 2)}
        for a, b in pairs}
    # token-level: share of Bikol running words that also exist in the Tagalog side's vocab
    stats["bcl_tokens_covered_by_tgl_vocab_pct"] = round(100 * np.mean([w in vocab["tgl"] for w in toks["bcl"]]), 2)
    stats["reference_comparison"] = reference_comparison(full, toks["bcl"], vocab["bcl"])
    fig, ax = plt.subplots(figsize=(6, 4))
    lab = [f"{a.upper()}-{b.upper()}" for a, b in pairs]
    ax.bar(lab, [stats["vocab_overlap"][f"{a}_vs_{b}"]["jaccard"] for a, b in pairs], color="#4c78a8")
    ax.set(ylabel="Jaccard overlap of word types", title="Vocabulary overlap")
    fig.tight_layout(); fig.savefig(REP / "fig_vocab_overlap.png", dpi=150); plt.close(fig)

    # ---- 4. OOV rates vs training vocabulary (how hard are val/test?)
    tr_vocab = {c: {w for s in sp["train"][c] for w in tokenize(s)} for c in LANGS}
    stats["oov_vs_train_pct"] = {}
    for k in ("val", "test"):
        stats["oov_vs_train_pct"][k] = {}
        for c in LANGS:
            t = [w for s in sp[k][c] for w in tokenize(s)]
            stats["oov_vs_train_pct"][k][c] = round(100 * np.mean([w not in tr_vocab[c] for w in t]), 2)

    # ---- 5. optional tokenizer fragmentation (NLLB)
    try:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
        frag = {}
        # NLLB has no Bikol code; Bikol is tagged tgl_Latn exactly as in training
        for c, name in (("bcl", "tgl_Latn"), ("tgl", "tgl_Latn"), ("eng", "eng_Latn")):
            tk.src_lang = name
            n_sub = sum(len(tk.tokenize(s)) for s in full[c])
            n_w = sum(len(s.split()) for s in full[c])
            frag[c] = {"subwords_per_word": round(n_sub / n_w, 3),
                       "unk_rate_pct": round(100 * np.mean([t == tk.unk_token for s in full[c] for t in tk.tokenize(s)]), 3)}
        stats["nllb_tokenizer"] = frag
    except Exception as e:  # no transformers / no network
        stats["nllb_tokenizer"] = f"skipped ({type(e).__name__}): run this script on Colab to fill it in"

    (REP / "corpus_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(stats)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def write_markdown(s):
    L = ["# Phase 1 - Baseline corpus statistics", "", "## Split sizes", "",
         "| Split | Rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in s["rows"].items()]
    L += ["", "## Sentence length (words)", "", "| Language | Mean | Median | Std | Min | Max | P95 |", "|---|---|---|---|---|---|---|"]
    for c, d in s["sentence_length_words"].items():
        L.append(f"| {LANGS[c]} | {d['mean']} | {d['median']} | {d['std']} | {d['min']} | {d['max']} | {d['p95']} |")
    L += ["", "## Type-token ratio (full corpus)", "", "| Language | Tokens | Types | TTR |", "|---|---|---|---|"]
    for c, d in s["ttr_all"].items():
        L.append(f"| {LANGS[c]} | {d['tokens']} | {d['types']} | {d['ttr']} |")
    L += ["", "## Vocabulary overlap", "", "| Pair | Shared types | Jaccard |", "|---|---|---|"]
    for k, d in s["vocab_overlap"].items():
        L.append(f"| {k} | " + (f"{d.get('shared_types', '-')} | {d['jaccard']} |" if isinstance(d, dict) else f"- | {d} |"))
    rc = s["reference_comparison"]
    L += ["", f"Bikol running words found in the Tagalog vocabulary: {s['bcl_tokens_covered_by_tgl_vocab_pct']}%", "",
          f"## Bikol vs reference corpus (report Table 2.4): {rc['reference_name']}", "",
          "| Measure | Bikol corpus | Reference |", "|---|---|---|",
          f"| Mean sentence length (words) | {rc['mean_sentence_length']['bcl']} | {rc['mean_sentence_length']['reference']} |",
          f"| TTR on {rc['ttr_size_matched_tokens']} tokens (size-matched) | {rc['ttr_size_matched']['bcl']} | {rc['ttr_size_matched']['reference']} |",
          f"| Bikol word types found in reference (%) | {rc['pct_bcl_types_in_reference']} | n/a |",
          f"| Bikol running words found in reference (%) | {rc['pct_bcl_tokens_in_reference']} | n/a |", "",
          "## OOV rate vs training vocabulary (%)", "", "| Split | Bikol | Tagalog | English |", "|---|---|---|---|"]
    for k, d in s["oov_vs_train_pct"].items():
        L.append(f"| {k} | {d['bcl']} | {d['tgl']} | {d['eng']} |")
    L += ["", "## NLLB tokenizer fragmentation", "", f"{s['nllb_tokenizer']}" if isinstance(s["nllb_tokenizer"], str) else json.dumps(s["nllb_tokenizer"])]
    (REP / "corpus_stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
