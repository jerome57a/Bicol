# Benchmark on the held-out test set (report Table 5.2)

| Direction | Model | BLEU | chrF++ | TER (lower is better) | Exact match % |
|---|---|---|---|---|---|
| bcl-eng | Zero-shot base model (un-tuned) | 20.33 | 38.06 | 76.46 | 6.67 |
| bcl-eng | LoRA fine-tuned model | 91.13 | 94.84 | 4.49 | 85.33 |
| bcl-eng | **Difference** | +70.80 | +56.78 | -71.97 | +78.66 |
| bcl-tgl | Zero-shot base model (un-tuned) | 11.24 | 37.49 | 105.35 | 4.44 |
| bcl-tgl | LoRA fine-tuned model | 95.34 | 97.15 | 3.21 | 92.89 |
| bcl-tgl | **Difference** | +84.10 | +59.66 | -102.14 | +88.45 |

Test sentences per direction: 225. sacreBLEU 2.6.0.

- BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- chrF++: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
- TER: `nrefs:1|case:lc|tok:tercom|norm:no|punct:yes|asian:no|version:2.6.0`
