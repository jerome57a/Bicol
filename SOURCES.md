# Data sources and cleaning documentation

Required by the deliverables checklist ("documentation on sourcing and cleaning steps") and
report Section 2.1 / 2.2.

## 1. Where the sentences come from

| File (data/raw/) | Rows | How it was made | Date | Permission |
|---|---|---|---|---|
| `caramoan_1000.xlsx` | 1,000 | **AI-generated (synthetic)** from the words and sentence patterns of a 277-row seed file (`project.xlsx`) | 2026-11-27 (file date - confirm) | Own data. No third-party text. |
| `caramoan_500.xlsx` | 500 | **AI-generated (synthetic)**; new topics (colours, numbers, greetings, weather, market, sea, school, church, animals, places) | 2026-11-27 (file date - confirm) | Own data. No third-party text. |
| **Total** | **1,500** | | | |

Each row is a Caramoran Bikol sentence with a Tagalog and an English translation.

**Important, from the workbooks' own notes sheet ("Paalala"):**
- None of the 1,500 sentences repeat the 277 seed rows or each other (checked on the Bikol column).
- Some vocabulary (e.g. *kamot, likod, dughan, ngipon, ngunyan, aban aban, marhay na aga, Dios mabalos,
  mangisda, magsimba*) was taken from **general Bikol** and is **not guaranteed to be exact Caramoran usage**.
- The sentences must be **checked by a native Caramoran speaker** before they count as formal data. Corrections go
  in column A (Bikol) of the raw workbook; then re-run `scripts/clean_data.py`.

### Native-speaker verification (fill in)

| Verifier (initials only) | Relationship / role | Date | Rows checked | Rows corrected | Written permission kept? |
|---|---|---|---|---|---|
| [initials] | [e.g. Caramoran resident, teacher] | [YYYY-MM-DD] | [n] | [n] | [yes/no] |

After checking, set `verified_by_native_speaker` to `True` for the checked rows (or note the verified range here).

### Dialect label
The data is **Caramoran Bikol**, from Caramoran in northern Catanduanes. It is therefore labelled with the
project specification's code for the northern variant, `bcl_North` (Northern Catanduanes Bikol).
The raw workbooks spell the town "Caramoan" in their file names and column header; that is a misspelling
of Caramoran, kept unchanged so the raw files stay as received. `scripts/clean_data.py` accepts either spelling.
The published Hugging Face adapters keep their original names (`nllb-bikol-caramoan-*`).

## 2. Personal information
No real people are named. The only names are generic placeholder subjects and kinship terms
(Nanay, Tatay, Lolo, Lola, Kuya, Ate, Tito, Tita, Maria, Juan, Pedro, Ana), used as interchangeable
sentence subjects. There are no phone numbers, addresses or other identifying details.

## 3. Cleaning steps (`scripts/clean_data.py`)
Counts come from `results/cleaning_log.json` and are regenerated on every run.

| Step | What it does | Function |
|---|---|---|
| 1 | Unescape HTML entities, remove tags, zero-width/control characters and unusual symbols; standardize curly quotes/dashes; fix spacing before punctuation | `strip_markup` |
| 2 | Unicode NFC so accented letters typed in different ways become the same character (accents are kept) | `standardize_diacritics` |
| 3 | Replace confirmed spelling variants with one standard form, using `data/normalization_map.json` (Bikol side only) | `standardize_spelling` |
| 4 | Drop rows with an empty field, more than 50 words, or a Bikol/English length ratio above 3 (likely misaligned) | `drop(...)` in `main` |
| 5 | Drop duplicates per language, ignoring case, punctuation and spacing | `drop(...)` with `match_key` |

Result on the current data: 1,500 rows in, 1,500 out. The generated text was already clean, so steps 1–5
changed or removed nothing. The steps stay in the pipeline for future data (e.g. from feedback or field collection).
`data/normalization_map.json` is empty on purpose: add a variant only after a native speaker confirms both spellings are the same word.

## 4. Split (`scripts/split_data.py`, `scripts/check_leakage.py`)
- 70 / 15 / 15, seed 42 (`scripts/common.py: SEED`).
- **Template-aware:** sentences that differ only by the person named (*Nagkakan si Maria.* / *Nagkakan si Juan.*)
  share a "skeleton" and are kept in the same split, so a test sentence is never a one-word swap of a training sentence.
- `check_leakage.py` fails if any id, Bikol/Tagalog/English sentence, or skeleton appears in two splits.

**Known limitation:** the corpus is small and built from patterns. Sentences that differ in a *noun*
(*Mae na kitang kamatis / asukar*) can still fall in different splits. Test scores therefore measure
generalisation to new combinations of known patterns, not to free-form Bikol text.
