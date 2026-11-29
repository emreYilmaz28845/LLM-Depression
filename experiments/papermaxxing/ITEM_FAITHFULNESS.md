# PHQ-8 item faithfulness, DAIC train+dev (true item scores available only there)

## Opus 5.5 zero-shot v4 (n=141 of 142; total-score Spearman 0.727)

| Item | Spearman | weighted κ | exact | bias | true ≥2 caught |
|---|---|---|---|---|---|
| NoInterest | 0.58 | 0.51 | 0.63 | -0.18 | 0.19 (n=21) |
| Depressed | 0.62 | 0.58 | 0.57 | +0.08 | 0.54 (n=26) |
| Sleep | 0.62 | 0.59 | 0.47 | +0.10 | 0.65 (n=43) |
| Tired | 0.53 | 0.51 | 0.52 | -0.09 | 0.49 (n=41) |
| Appetite | 0.34 | 0.20 | 0.47 | -0.73 | 0.10 (n=39) |
| Failure | 0.44 | 0.40 | 0.36 | +0.04 | 0.29 (n=35) |
| Concentrating | 0.48 | 0.43 | 0.60 | -0.26 | 0.24 (n=25) |
| Moving | 0.22 | 0.19 | 0.72 | -0.18 | 0.00 (n=12) |

## Qwen3.8 zero-shot v4 (n=141 of 142; total-score Spearman 0.754)

| Item | Spearman | weighted κ | exact | bias | true ≥2 caught |
|---|---|---|---|---|---|
| NoInterest | 0.53 | 0.42 | 0.62 | -0.26 | 0.05 (n=21) |
| Depressed | 0.62 | 0.62 | 0.47 | +0.07 | 0.65 (n=26) |
| Sleep | 0.58 | 0.59 | 0.55 | -0.06 | 0.65 (n=43) |
| Tired | 0.51 | 0.51 | 0.43 | -0.10 | 0.49 (n=41) |
| Appetite | 0.31 | 0.15 | 0.45 | -0.84 | 0.10 (n=39) |
| Failure | 0.56 | 0.53 | 0.53 | -0.11 | 0.37 (n=35) |
| Concentrating | 0.53 | 0.51 | 0.60 | -0.23 | 0.36 (n=25) |
| Moving | 0.28 | 0.27 | 0.72 | -0.11 | 0.17 (n=12) |
