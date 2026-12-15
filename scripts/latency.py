"""Latency analysis (deliverable "inference time per token length", report Table 4.4).

    python scripts/latency.py                       # both directions, 10/25/50 tokens, 20 runs each
    python scripts/latency.py --lengths 10 25 50 100 --runs 30

Uses the SAME Translator class as the API (main.py): same adapters, fp16 on GPU, same beam size.
The model is loaded once before timing (load time is NOT counted), then one warm-up call runs
(the first CUDA call is slow). Each input is timed --runs times; the timer wraps translate() only,
which is exactly what the API reports as inference_latency_ms.

Inputs of a given length are built by joining validation sentences until the NLLB token count
reaches the target, then cutting to exactly that many tokens. (Validation, not test, so the test
set stays untouched.)

Outputs: results/latency.csv (every run), results/latency.md (table for the report).
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.pop("BIKOL_MOCK", None)            # always time the real model
import main  # noqa: E402

TARGET_MS = 300
TARGET_FOR = {"bcl-eng": "eng_Latn", "bcl-tgl": "tgl_Latn"}


def build_input(tok, sentences, n_tokens):
    """Text whose tokenized length (without special tokens) is exactly n_tokens."""
    ids = []
    for s in sentences:
        ids += tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) >= n_tokens:
            break
    return tok.decode(ids[:n_tokens])


def main_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[10, 25, 50])
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--directions", nargs="+", default=["bcl-eng", "bcl-tgl"], choices=list(TARGET_FOR))
    a = ap.parse_args()

    t0 = time.perf_counter()
    tr = main.Translator()
    load_s = time.perf_counter() - t0
    print(f"Model loaded in {load_s:.1f} s (not counted). mode={tr.mode} device={tr.device} adapters={tr.adapters}")
    tr.tok.src_lang = main.SOURCE_LANGS["bcl_North"]

    val = pd.read_csv(ROOT / "data" / "processed" / "val.csv", keep_default_na=False)["bcl"].tolist()
    rows = []
    for d in a.directions:
        if tr.mode == "fine-tuned" and d not in tr.adapters:
            print(f"skip {d}: adapter not loaded")
            continue
        tgt = TARGET_FOR[d]
        tr.translate(val[0], "bcl_North", tgt)          # warm-up
        for n in a.lengths:
            text = build_input(tr.tok, val, n)
            for r in range(a.runs):
                s = time.perf_counter()
                out, _ = tr.translate(text, "bcl_North", tgt)
                rows.append({"direction": d, "input_tokens": n, "run": r + 1,
                             "latency_ms": (time.perf_counter() - s) * 1000, "output_chars": len(out)})

    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "latency.csv", index=False)

    gpu = "cpu"
    if tr.device == "cuda":
        gpu = tr.torch.cuda.get_device_name(0)
    lines = ["# Latency per input length (report Table 4.4)", "",
             f"Hardware: {gpu}; precision: {'fp16' if tr.device == 'cuda' else 'fp32'}; beams: {main.NUM_BEAMS}; "
             f"mode: {tr.mode}; {a.runs} runs per row after 1 warm-up call; model loading ({load_s:.1f} s) not included.", "",
             f"| Direction | Input length (tokens) | Mean ms | Median ms | P95 ms | Within {TARGET_MS} ms target? |",
             "|---|---|---|---|---|---|"]
    for (d, n), g in df.groupby(["direction", "input_tokens"]):
        ms = g.latency_ms.tolist()
        p95 = sorted(ms)[max(0, int(round(0.95 * len(ms))) - 1)]
        mean = statistics.mean(ms)
        lines.append(f"| {d} | {n} | {mean:.0f} | {statistics.median(ms):.0f} | {p95:.0f} | {'yes' if mean < TARGET_MS else 'no'} |")
    (ROOT / "results" / "latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main_()
