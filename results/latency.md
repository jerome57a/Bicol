# Latency per input length (report Table 4.4)

Hardware: Tesla T4; precision: fp16; beams: 4; mode: fine-tuned; 20 runs per row after 1 warm-up call; model loading (9.5 s) not included.

| Direction | Input length (tokens) | Mean ms | Median ms | P95 ms | Within 300 ms target? |
|---|---|---|---|---|---|
| bcl-eng | 10 | 251 | 264 | 319 | yes |
| bcl-eng | 25 | 518 | 500 | 628 | no |
| bcl-eng | 50 | 1032 | 962 | 1233 | no |
| bcl-tgl | 10 | 302 | 291 | 370 | no |
| bcl-tgl | 25 | 754 | 673 | 1368 | no |
| bcl-tgl | 50 | 1222 | 1145 | 1500 | no |
