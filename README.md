# Bikol (Caramoran) Neural Machine Translation

Low-resource NMT from **Caramoran Bikol** to **English** and **Tagalog**. The project fine-tunes
`facebook/nllb-200-distilled-600M` with **LoRA** and serves it through a **FastAPI** service with a
Bootstrap 5 web interface. CSTRACKC2 Data Mining capstone.

```
Bikol text ──► FastAPI  POST /api/v1/translate ──► NLLB-200-600M + LoRA adapter ──► English / Tagalog
                     │                                                    (+ confidence, latency)
                     └── "Report Inaccurate Translation" ──► SQLite feedback.db (for retraining)
```

## Quick start: Google Colab (recommended, T4 GPU)

1. Open `notebooks/Bikol_NMT_Colab.ipynb` in Colab (File → Upload notebook, or open it from GitHub).
2. Runtime → Change runtime type → **T4 GPU**.
3. Part 2 already clones https://github.com/jerome57a/Bicol. In Part 7, add a Colab secret `HF_TOKEN` (adapters are pushed to huggingface.co/jerome57a).
4. Run all cells from top to bottom. The notebook installs everything and runs every phase.

Uploading new or corrected sentence data: see Part 3 of the notebook (from Google Drive or from your computer).

## Run the steps by hand

```bash
pip install -r requirements.txt

# Phase 1 - corpus (CPU is fine)
python scripts/clean_data.py         # Tasks 1.1/1.2 -> data/processed/corpus_clean.csv, results/cleaning_log.json
python scripts/split_data.py         # Task 1.3 -> train/val/test (70/15/15, seed 42)
python scripts/check_leakage.py      # Task 1.3 -> must print "LEAKAGE CHECK PASSED"
python scripts/analyze_corpus.py     # Task 1.4 -> results/corpus_stats.md + figures

# Phase 2 - training (GPU)
python train.py --direction bcl-eng --smoke     # 2-epoch sanity check
python train.py --direction bcl-eng             # Bikol -> English
python train.py --direction bcl-tgl             # Bikol -> Tagalog
python scripts/export_adapter.py --direction bcl-eng --push <hf-user>/nllb-bikol-caramoan-bcl-eng

# Phase 3 - API + web UI
uvicorn main:app --host 0.0.0.0 --port 8000     # open http://127.0.0.1:8000
python scripts/latency.py                       # latency for 10/25/50-token inputs

# Phase 4 - evaluation (held-out test set, run once at the end)
python scripts/evaluate.py --direction bcl-eng
python scripts/evaluate.py --direction bcl-tgl
python scripts/error_analysis.py --direction bcl-eng --n 40
```

**No GPU or no trained adapter yet?** You can still run the web UI with placeholder output:
`BIKOL_MOCK=1 uvicorn main:app` (PowerShell: `$env:BIKOL_MOCK="1"; uvicorn main:app`).

**Using the published adapters instead of training:**
`ADAPTER_BCL_ENG=<hf-user>/nllb-bikol-caramoan-bcl-eng ADAPTER_BCL_TGL=<hf-user>/nllb-bikol-caramoan-bcl-tgl uvicorn main:app`

## API

`POST /api/v1/translate`
```json
{ "source_text": "Maduman si Lola sa bukid ngunyan.", "source_lang": "bcl_North", "target_lang": "eng_Latn" }
```
```json
{ "status": "success", "translated_text": "...", "confidence_score": 0.0, "inference_latency_ms": 0, "mode": "fine-tuned" }
```
- `target_lang`: `eng_Latn` or `tgl_Latn`. `source_lang`: `bcl_North` (the code from the project spec; the data is Caramoran Bikol).
- `confidence_score` is `exp()` of the beam's length-normalised log-probability (the geometric-mean token probability, 0-1).
- `inference_latency_ms` times generation only. The model is loaded once at startup.
- `POST /api/v1/feedback` stores a report in SQLite (`feedback.db`); `GET /api/v1/feedback` lists them; `GET /api/v1/health` shows the mode and loaded adapters.

## Method in brief

| Item | Value |
|---|---|
| Base model | `facebook/nllb-200-distilled-600M`, frozen |
| LoRA | `q_proj`, `v_proj`; r = 16, alpha = 32, dropout = 0.05 |
| Training | AdamW, lr 3e-4, linear decay, 50 warm-up steps, batch 16, 20 epochs, fp16, seed 42; best validation-loss epoch kept |
| Bikol language tag | NLLB-200 has no Bikol code, so Bikol is tagged `tgl_Latn` (Tagalog, the closest supported language) |
| Metrics | sacreBLEU BLEU, chrF++ (`word_order=2`), TER |
| Baseline | the same NLLB model, zero-shot (no adapter) |

## Data

1,500 aligned Bikol / Tagalog / English sentence triples in `data/raw/`. The sentences are **AI-generated
(synthetic)** from a 277-row seed file and are being checked by a native Caramoran speaker.
See **[SOURCES.md](SOURCES.md)** for provenance, cleaning steps, the leakage-safe split and known limitations.
The corpus contains no personal information.

## Repository layout

| Path | Purpose |
|---|---|
| `README.md`, `SOURCES.md` | Setup and run steps; data provenance and cleaning |
| `train.py` | LoRA fine-tuning script (Phase 2) |
| `main.py`, `static/index.html` | FastAPI service and web UI (Phase 3) |
| `scripts/` | Data cleaning, split, leakage check, analysis, adapter export, evaluation, error analysis, latency |
| `data/raw/` | Original workbooks (never modified by code) |
| `data/processed/` | Cleaned corpus and train/val/test splits (CSV + JSON) |
| `results/` | Cleaning log, corpus statistics, loss curves, metrics, latency, error analysis |
| `notebooks/Bikol_NMT_Colab.ipynb` | End-to-end Colab notebook (report Appendix C) |

Trained adapters are written to `models/` (not committed, because they are too large for git). They are published on Hugging Face Hub.

## Reproducibility

- One seed (42) for the split, training and data order: `scripts/common.py` (`SEED`) and `train.py` (`SEED`).
- Hyperparameters were chosen on the validation set only. The test set is read only by `scripts/evaluate.py`.
- Every run writes its settings and results to `results/` (`train_config_*.json`, `metrics_*.json`).
