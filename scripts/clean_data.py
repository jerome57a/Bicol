"""Phase 1 - Tasks 1.1 / 1.2: load the raw Caramoran Bikol workbooks, clean, normalize, deduplicate.

Input : data/raw/*.xlsx  (Sheet1 columns: BICOL (Caramoan) or BICOL (Caramoran), TAGALOG, ENGLISH; the 'Paalala' notes sheet is skipped)
Output: data/processed/corpus_clean.csv / .json
        results/cleaning_log.json   - rows before/after and rows modified for every step (report Table 2.2)
        results/removed_rows.csv    - every dropped row with the reason
Run   : python scripts/clean_data.py
"""
import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from common import match_key

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
RES = ROOT / "results"
NORM_MAP = ROOT / "data" / "normalization_map.json"

# the workbooks label the Bikol column "BICOL (Caramoan)" (sic); the corrected spelling is accepted too
COLS = {"BICOL (Caramoan)": "bcl", "BICOL (Caramoran)": "bcl", "TAGALOG": "tgl", "ENGLISH": "eng"}
TEXT_COLS = ("bcl", "tgl", "eng")

# Step 1 patterns: markup, invisible characters and typographic variants that break tokenization
TAGS = re.compile(r"<[^>]+>")
ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", " ": " "})
# anything that is not a letter, digit, space or ordinary sentence punctuation
ODD_CHARS = re.compile(r"[^\w\s.,?!;:'\"()\-]", re.UNICODE)

MAX_WORDS = 50          # longer rows are almost always two sentences glued together
MAX_LEN_RATIO = 3.0     # words(bcl) / words(eng) outside [1/3, 3] -> probably misaligned


def strip_markup(s: str) -> str:
    """Step 1: remove HTML entities/tags, invisible and control characters, odd symbols."""
    s = html.unescape(s)
    s = TAGS.sub(" ", s)
    s = ZERO_WIDTH.sub("", s)
    s = CONTROL.sub(" ", s)
    s = s.translate(QUOTES)
    s = ODD_CHARS.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+([.,?!;:])", r"\1", s)   # no space before punctuation


def standardize_diacritics(s: str) -> str:
    """Step 2: one Unicode form (NFC) so 'á' typed two different ways is the same character.

    Bikol orthography marks stress/glottal stops optionally (e.g. 'maráy' vs 'maray'); NFC
    makes the composed and decomposed forms identical. Accents themselves are kept because
    removing them could merge different words."""
    return unicodedata.normalize("NFC", s)


def load_norm_map() -> dict:
    if NORM_MAP.exists():
        m = json.loads(NORM_MAP.read_text(encoding="utf-8"))
        return {k.lower(): v for k, v in m.get("variants", {}).items()}
    return {}


def standardize_spelling(s: str, variants: dict) -> str:
    """Step 3: whole-word spelling variants -> one standard form (Bikol side only).

    The map lives in data/normalization_map.json and only holds pairs a native speaker confirmed."""
    if not variants:
        return s

    def sub(m):
        w = m.group(0)
        rep = variants.get(w.lower())
        if rep is None:
            return w
        return rep.capitalize() if w[0].isupper() else rep

    return re.sub(r"[\w'-]+", sub, s)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    frames = []
    for f in sorted(RAW.glob("*.xlsx")):
        df = pd.read_excel(f, sheet_name="Sheet1")
        df = df.rename(columns=COLS)[list(TEXT_COLS)]
        df.insert(0, "source_file", f.name)
        df.insert(1, "source_row", range(2, len(df) + 2))  # Excel row number, for traceability
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for c in TEXT_COLS:
        df[c] = df[c].fillna("").astype(str)

    log = {"raw_rows": len(df), "raw_rows_per_file": df.source_file.value_counts().to_dict(), "steps": []}
    removed = []

    def transform(step, fn, cols=TEXT_COLS):
        """Apply a text transform; log how many rows it actually changed."""
        nonlocal df
        before = df[list(cols)].copy()
        for c in cols:
            df[c] = df[c].map(fn)
        changed = int((before != df[list(cols)]).any(axis=1).sum())
        log["steps"].append({"step": step, "rows_before": len(df), "rows_after": len(df), "rows_modified": changed})

    def drop(step, mask):
        """Remove rows; keep them in removed_rows.csv with the reason."""
        nonlocal df
        n0 = len(df)
        if mask.any():
            r = df[mask].copy()
            r["reason"] = step
            removed.append(r)
            df = df[~mask]
        log["steps"].append({"step": step, "rows_before": n0, "rows_after": len(df), "rows_removed": int(mask.sum())})

    # ---- Task 1.2 cleaning steps, in order (report Table 2.2)
    transform("1_strip_html_special_chars", strip_markup)
    transform("2_standardize_diacritics_nfc", standardize_diacritics)
    variants = load_norm_map()
    transform("3_standardize_spelling_variants", lambda s: standardize_spelling(s, variants), cols=("bcl",))

    drop("4a_empty_field", (df.bcl == "") | (df.tgl == "") | (df.eng == ""))
    words = lambda s: s.str.split().str.len()
    drop("4b_too_long", (words(df.bcl) > MAX_WORDS) | (words(df.eng) > MAX_WORDS))
    ratio = words(df.bcl) / words(df.eng)
    drop("4c_length_ratio_misaligned", (ratio > MAX_LEN_RATIO) | (ratio < 1 / MAX_LEN_RATIO))
    # duplicates are checked per language, ignoring case/punctuation/spacing (match_key)
    for col in TEXT_COLS:
        drop(f"5_remove_duplicates_{col}", df[col].map(match_key).duplicated(keep="first"))

    # ---- final columns
    df = df.reset_index(drop=True)
    df.insert(0, "id", [f"bcl{i:05d}" for i in range(len(df))])
    df.insert(3, "source_lang", "bcl_North")   # API code from the project spec; dialect = Caramoran (see SOURCES.md)
    df["origin"] = "synthetic_from_seed_277"   # AI-generated from the 277-row seed file - see SOURCES.md
    df["verified_by_native_speaker"] = False   # set to True per row once a Caramoran speaker has checked it

    df.to_csv(OUT / "corpus_clean.csv", index=False, encoding="utf-8")
    df.to_json(OUT / "corpus_clean.json", orient="records", force_ascii=False, indent=1)
    if removed:
        pd.concat(removed).to_csv(RES / "removed_rows.csv", index=False, encoding="utf-8")
    log["clean_rows"] = len(df)
    (RES / "cleaning_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(log, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
