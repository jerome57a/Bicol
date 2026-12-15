"""Phase 2 (Task 2.4): check, reload-test and publish the LoRA adapter.

    python scripts/export_adapter.py --direction bcl-eng
    python scripts/export_adapter.py --direction bcl-eng --push yourname/nllb-bikol-caramoan-bcl-eng
    python scripts/export_adapter.py --direction bcl-eng --merge     # optional merged model (~2.5 GB)

What it does (report Table 3.3):
  1. adapter size in MB (spec: ~10-50 MB)
  2. reload test: loads the base model + adapter FRESH from disk and translates a sentence that
     is not in the corpus, to prove the saved files work on their own
  3. --push: uploads the adapter to the Hugging Face Hub (log in first: huggingface_hub.login())
  4. --merge: folds the adapter into the base weights for lower-latency inference
Writes results/adapter_export_<direction>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import BASE_MODEL, NLLB_CODE  # noqa: E402  (one source of truth for model + codes)

# New sentence for the reload test - built from corpus words but not present in any split
RELOAD_TEST = "Maduman si Pedro sa baybayon aban aban."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", default="bcl-eng", choices=["bcl-eng", "bcl-tgl"])
    ap.add_argument("--push", metavar="HF_REPO_ID", help="e.g. yourname/nllb-bikol-caramoan-bcl-eng")
    ap.add_argument("--private", action="store_true", help="create the Hub repo as private")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--text", default=RELOAD_TEST)
    a = ap.parse_args()
    src, tgt = a.direction.split("-")

    adapter = ROOT / "models" / a.direction / "adapter"
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"No adapter at {adapter}. Run: python train.py --direction {a.direction}")
    size_mb = sum(f.stat().st_size for f in adapter.glob("adapter_model*")) / 1e6
    print(f"LoRA adapter size: {size_mb:.1f} MB (spec ~10-50 MB)")

    # ---- reload test, from disk only
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(adapter, src_lang=NLLB_CODE[src])
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base, adapter).to(device).eval()
    enc = tok(a.text, return_tensors="pt").to(device)
    with torch.no_grad():
        ids = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB_CODE[tgt]),
                             num_beams=4, max_new_tokens=64)
    output = tok.decode(ids[0], skip_special_tokens=True)
    print(f"Reload test: {a.text!r} -> {output!r}")

    report = {"direction": a.direction, "adapter_size_mb": round(size_mb, 1), "local_path": str(adapter.relative_to(ROOT)),
              "reload_test_input": a.text, "reload_test_output": output, "hub_url": None}

    if a.push:
        model.push_to_hub(a.push, private=a.private, commit_message=f"LoRA adapter {a.direction}")
        tok.push_to_hub(a.push, private=a.private)
        report["hub_url"] = f"https://huggingface.co/{a.push}"
        print("Pushed to", report["hub_url"])

    if a.merge:
        merged = model.merge_and_unload()
        out = ROOT / "models" / a.direction / "merged"
        merged.save_pretrained(out)
        tok.save_pretrained(out)
        report["merged_path"] = str(out.relative_to(ROOT))
        print("Merged model saved to", out)

    (ROOT / "results" / f"adapter_export_{a.direction}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
