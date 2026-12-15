"""Phase 4 (Tasks 4.1 / 4.2): zero-shot NLLB vs LoRA fine-tuned, on the held-out TEST set.

Usage (Colab, after train.py):
    python scripts/evaluate.py --direction bcl-eng
    python scripts/evaluate.py --direction bcl-tgl
    python scripts/evaluate.py --direction bcl-eng --limit 20       # quick check only - not for the report

This is the ONLY script that reads test.csv, and it should be run once per direction, after all
choices (hyperparameters, epochs) were made on the validation set.

Outputs (results/):
    predictions_<direction>.csv   id, source, reference, zeroshot, finetuned
    metrics_<direction>.json      BLEU / chrF++ / TER for both systems + sacreBLEU signatures (report 5.1)
    benchmark.md                  report Table 5.2, rebuilt from every metrics_*.json
Metrics: sacreBLEU corpus BLEU, chrF++ (chrF with word bigrams, word_order=2), TER (lower is better).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import sacrebleu
import torch
from peft import PeftModel
from sacrebleu.metrics import BLEU, CHRF, TER
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import BASE_MODEL, NLLB_CODE  # noqa: E402

RESULTS = ROOT / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = {"zeroshot": "Zero-shot base model (un-tuned)", "finetuned": "LoRA fine-tuned model"}


def translate(model, tok, texts, tgt, batch_size=32):
    """Beam search (4 beams), same decoding settings as the API."""
    out = []
    bos = tok.convert_tokens_to_ids(NLLB_CODE[tgt])
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=64).to(DEVICE)
        with torch.no_grad():
            ids = model.generate(**enc, forced_bos_token_id=bos, num_beams=4, max_new_tokens=64)
        out += tok.batch_decode(ids, skip_special_tokens=True)
    return out


def score(hyps, refs):
    bleu, chrf, ter = BLEU(), CHRF(word_order=2), TER()
    return {
        "BLEU": round(bleu.corpus_score(hyps, [refs]).score, 2),
        "chrF++": round(chrf.corpus_score(hyps, [refs]).score, 2),
        "TER": round(ter.corpus_score(hyps, [refs]).score, 2),
        "exact_match_pct": round(100 * sum(h.strip().lower() == r.strip().lower() for h, r in zip(hyps, refs)) / len(refs), 2),
        "signatures": {"BLEU": str(bleu.get_signature()), "chrF++": str(chrf.get_signature()), "TER": str(ter.get_signature())},
    }


def build_benchmark_md():
    """Report Table 5.2 for every direction evaluated so far."""
    lines = ["# Benchmark on the held-out test set (report Table 5.2)", "",
             "| Direction | Model | BLEU | chrF++ | TER (lower is better) | Exact match % |", "|---|---|---|---|---|---|"]
    sig = None
    for f in sorted(RESULTS.glob("metrics_*.json")):
        m = json.loads(f.read_text())
        if m.get("limited"):
            continue
        z, t = m["zeroshot"], m["finetuned"]
        for key in ("zeroshot", "finetuned"):
            s = m[key]
            lines.append(f"| {m['direction']} | {LABELS[key]} | {s['BLEU']} | {s['chrF++']} | {s['TER']} | {s['exact_match_pct']} |")
        lines.append(f"| {m['direction']} | **Difference** | {t['BLEU'] - z['BLEU']:+.2f} | {t['chrF++'] - z['chrF++']:+.2f} | "
                     f"{t['TER'] - z['TER']:+.2f} | {t['exact_match_pct'] - z['exact_match_pct']:+.2f} |")
        sig = (m["sacrebleu_version"], m["n_test"], t["signatures"])
    if sig:
        lines += ["", f"Test sentences per direction: {sig[1]}. sacreBLEU {sig[0]}.", "",
                  *[f"- {k}: `{v}`" for k, v in sig[2].items()]]
    (RESULTS / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", default="bcl-eng", choices=["bcl-eng", "bcl-tgl"])
    ap.add_argument("--limit", type=int, default=None, help="first N test rows only (smoke test)")
    a = ap.parse_args()
    src, tgt = a.direction.split("-")
    RESULTS.mkdir(exist_ok=True)

    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv", keep_default_na=False)
    if a.limit:
        test = test.head(a.limit)
    sources, refs = test[src].tolist(), test[tgt].tolist()

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, src_lang=NLLB_CODE[src], tgt_lang=NLLB_CODE[tgt])
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL).to(DEVICE).eval()

    print(f"[1/2] Zero-shot baseline on {len(sources)} test sentences ...")
    zero = translate(base, tok, sources, tgt)

    adapter = ROOT / "models" / a.direction / "adapter"
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"No adapter at {adapter}. Run: python train.py --direction {a.direction}")
    print("[2/2] LoRA fine-tuned ...")
    tuned_model = PeftModel.from_pretrained(base, adapter).to(DEVICE).eval()
    tuned = translate(tuned_model, tok, sources, tgt)

    suffix = "_limited" if a.limit else ""
    metrics = {"direction": a.direction, "n_test": len(refs), "limited": bool(a.limit),
               "sacrebleu_version": sacrebleu.__version__, "device": DEVICE,
               "zeroshot": score(zero, refs), "finetuned": score(tuned, refs)}
    (RESULTS / f"metrics_{a.direction}{suffix}.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"id": test["id"], "source": sources, "reference": refs, "zeroshot": zero, "finetuned": tuned}) \
        .to_csv(RESULTS / f"predictions_{a.direction}{suffix}.csv", index=False, encoding="utf-8")
    build_benchmark_md()
    print(json.dumps({k: v for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()
