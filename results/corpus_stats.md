# Phase 1 - Baseline corpus statistics

## Split sizes

| Split | Rows |
|---|---|
| train | 1050 |
| val | 225 |
| test | 225 |
| all | 1500 |

## Sentence length (words)

| Language | Mean | Median | Std | Min | Max | P95 |
|---|---|---|---|---|---|---|
| Bikol (Caramoan) | 4.6 | 5.0 | 1.04 | 2 | 9 | 7.0 |
| Tagalog | 4.49 | 4.0 | 0.95 | 2 | 8 | 6.0 |
| English | 4.3 | 4.0 | 1.31 | 2 | 9 | 7.0 |

## Type-token ratio (full corpus)

| Language | Tokens | Types | TTR |
|---|---|---|---|
| Bikol (Caramoan) | 6902 | 200 | 0.029 |
| Tagalog | 6730 | 208 | 0.0309 |
| English | 6451 | 245 | 0.038 |

## Vocabulary overlap

| Pair | Shared types | Jaccard |
|---|---|---|
| bcl_vs_tgl | 82 | 0.2515 |
| bcl_vs_eng | 10 | 0.023 |
| tgl_vs_eng | 9 | 0.0203 |

Bikol running words found in the Tagalog vocabulary: 49.2%

## Bikol vs reference corpus (report Table 2.4): Tagalog side of this parallel corpus (no external file found)

| Measure | Bikol corpus | Reference |
|---|---|---|
| Mean sentence length (words) | 4.6 | 4.49 |
| TTR on 6730 tokens (size-matched) | 0.0296 | 0.0309 |
| Bikol word types found in reference (%) | 41.0 | n/a |
| Bikol running words found in reference (%) | 49.2 | n/a |

## OOV rate vs training vocabulary (%)

| Split | Bikol | Tagalog | English |
|---|---|---|---|
| val | 2.31 | 2.54 | 3.16 |
| test | 2.0 | 2.25 | 2.73 |

## NLLB tokenizer fragmentation

{"bcl": {"subwords_per_word": 1.625, "unk_rate_pct": 0.0}, "tgl": {"subwords_per_word": 1.585, "unk_rate_pct": 0.0}, "eng": {"subwords_per_word": 1.546, "unk_rate_pct": 0.0}}
