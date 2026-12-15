"""Phase 2 (Tasks 2.1-2.3): LoRA fine-tuning of NLLB-200-distilled-600M on Caramoran Bikol.

Usage (Google Colab, T4 GPU):
    python train.py --direction bcl-eng --smoke     # 2-epoch sanity run on 64 rows (~1 min)
    python train.py --direction bcl-eng             # Bikol -> English
    python train.py --direction bcl-tgl             # Bikol -> Tagalog

Task 2.1  base model : facebook/nllb-200-distilled-600M, all base weights frozen
Task 2.2  LoRA       : q_proj, v_proj ; r=16, alpha=32, dropout=0.05, lr=3e-4
Task 2.3  training   : AdamW, linear decay after warmup, 20 epochs (spec range 15-30).
                       Train and validation loss are logged every epoch. The checkpoint with the
                       lowest VALIDATION loss is restored at the end, so a late rise in val loss
                       (overfitting) does not reach the saved adapter. The test set is never read here.

Outputs:
    models/<direction>/adapter/           LoRA weights (~10 MB) + tokenizer  -> Task 2.4
    results/loss_history_<direction>.json per-epoch train/val loss
    results/loss_curve_<direction>.png    report Figure 1 (stopping point marked)
    results/train_config_<direction>.json every setting + best epoch (report Table 3.2)

LANGUAGE CODE NOTE: NLLB-200 has no Bikol code. Bikol input is tagged tgl_Latn (Tagalog,
the closest supported language: 41% of Bikol word types also occur in our Tagalog side).
The LoRA adapter learns the Bikol-specific mapping; the tag only selects the starting point.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
BASE_MODEL = "facebook/nllb-200-distilled-600M"
NLLB_CODE = {"bcl": "tgl_Latn", "tgl": "tgl_Latn", "eng": "eng_Latn"}  # Bikol proxied by Tagalog
SEED = 42  # same seed as the data split (scripts/common.py)


def load_split(name, src, tgt):
    # keep_default_na=False: a Bikol word like "NA" must stay text, not become NaN
    df = pd.read_csv(DATA / f"{name}.csv", keep_default_na=False)
    return Dataset.from_dict({"src": df[src].tolist(), "tgt": df[tgt].tolist()})


def epoch_losses(history):
    """Split Trainer log history into per-epoch train and validation loss."""
    train = [(round(h["epoch"]), h["loss"]) for h in history if "loss" in h and "eval_loss" not in h]
    val = [(round(h["epoch"]), h["eval_loss"]) for h in history if "eval_loss" in h]
    return train, val


def plot_losses(train, val, best_epoch, direction, path):
    """Report Figure 1: train vs validation loss per epoch, stopping point marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*train), marker="o", label="Training loss")
    ax.plot(*zip(*val), marker="s", label="Validation loss")
    ax.axvline(best_epoch, color="grey", linestyle="--", label=f"Best val loss (epoch {best_epoch}) - kept")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=f"LoRA fine-tuning, {direction}")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", default="bcl-eng", choices=["bcl-eng", "bcl-tgl"])
    ap.add_argument("--epochs", type=int, default=20, help="spec range 15-30")
    ap.add_argument("--rank", type=int, default=16, help="spec range 8-16")
    ap.add_argument("--alpha", type=int, default=32, help="spec range 16-32")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=64, help="longest sentence is 9 words (~20 subwords)")
    ap.add_argument("--patience", type=int, default=0,
                    help="early-stopping patience in epochs; 0 = off (all epochs run, best one restored)")
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 64 rows, to test the setup")
    a = ap.parse_args()

    set_seed(SEED)
    src, tgt = a.direction.split("-")
    # smoke runs go to their own folder so they can never overwrite a real adapter
    out = ROOT / "models" / (a.direction + ("-smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # ---- Task 2.1: pre-trained multilingual model, weights frozen by PEFT below
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, src_lang=NLLB_CODE[src], tgt_lang=NLLB_CODE[tgt])
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

    # ---- Task 2.2: LoRA on the attention query/value projections only.
    # r=16 / alpha=32 (scale 2.0) is the top of the spec range: the corpus is tiny, but Bikol is
    # unseen by NLLB, so the adapter needs enough capacity to learn new word mappings.
    lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=a.rank, lora_alpha=a.alpha,
                      lora_dropout=a.dropout, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    # ---- data: train + validation only (test set is reserved for scripts/evaluate.py)
    def encode(batch):
        return tok(batch["src"], text_target=batch["tgt"], max_length=a.max_len, truncation=True)

    splits = {}
    for name in ("train", "val"):
        ds = load_split(name, src, tgt)
        if a.smoke:
            ds = ds.select(range(64))
        splits[name] = ds.map(encode, batched=True, remove_columns=["src", "tgt"])

    # ---- Task 2.3: AdamW + linear decay with warmup; evaluate and checkpoint every epoch
    args = Seq2SeqTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=2 if a.smoke else a.epochs,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        learning_rate=a.lr,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_steps=10 if a.smoke else a.warmup_steps,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,       # restore the lowest-validation-loss epoch
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="epoch",
        fp16=torch.cuda.is_available(),    # T4 supports fp16; halves memory and time
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )
    callbacks = [EarlyStoppingCallback(early_stopping_patience=a.patience)] if a.patience > 0 else []
    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=splits["train"], eval_dataset=splits["val"],
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        processing_class=tok,
        callbacks=callbacks,
    )
    t0 = time.time()
    trainer.train()
    minutes = round((time.time() - t0) / 60, 1)

    # ---- save adapter + loss curve + config (Task 2.4 export continues in scripts/export_adapter.py)
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")

    train_l, val_l = epoch_losses(trainer.state.log_history)
    best_epoch, best_val = min(val_l, key=lambda x: x[1])
    tag = f"{a.direction}{'_smoke' if a.smoke else ''}"
    (RESULTS / f"loss_history_{tag}.json").write_text(json.dumps(
        {"train": train_l, "val": val_l, "best_epoch": best_epoch, "best_val_loss": best_val}, indent=2))
    plot_losses(train_l, val_l, best_epoch, a.direction, RESULTS / f"loss_curve_{tag}.png")

    config = vars(a) | {"epochs": args.num_train_epochs,
        "base_model": BASE_MODEL, "target_modules": ["q_proj", "v_proj"], "optimizer": "AdamW (adamw_torch)",
        "schedule": "linear decay after warmup", "seed": SEED, "src_code": NLLB_CODE[src], "tgt_code": NLLB_CODE[tgt],
        "train_rows": len(splits["train"]), "val_rows": len(splits["val"]),
        "trainable_params": trainable, "total_params": total,
        "epochs_run": train_l[-1][0] if train_l else 0, "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 4), "training_minutes": minutes,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (RESULTS / f"train_config_{tag}.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))
    print(f"Adapter saved to {out / 'adapter'}; loss curve -> results/loss_curve_{tag}.png")


if __name__ == "__main__":
    main()
