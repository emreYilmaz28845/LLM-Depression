# Qwen3.8 explanations by shot count (DAIC official test, n=47 subjects in every run)

Same prompt family, greedy decoding; only the number of labelled examples changes. Reference run for flips and similarity: `n0`. p-values are exact two-sided paired tests (McNemar for decisions, Wilcoxon signed-rank for per-subject features), uncorrected.

## 1. Decisions

| Run | correct | flips vs base | flips that fix an error | flips that add an error | McNemar p |
|---|---|---|---|---|---|
| n0 | 36/47 | 0 | 0 | 0 | – |
| n1 | 35/47 | 3 | 1 | 2 | 1.000 |
| n16 | 37/47 | 1 | 1 | 0 | 1.000 |
| n64 | 35/47 | 3 | 1 | 2 | 1.000 |
| n142 | 39/47 | 5 | 4 | 1 | 0.375 |

## 2. How much the explanation changes (TF-IDF cosine to the base run)

Same subject = the base run's explanation for the same person. Different subject = mean cosine to the base run's explanations of all other people (what 'unrelated' looks like).

| Run | same subject, median [IQR] | different subject, median | same-label decision, median | flipped decision, median |
|---|---|---|---|---|
| n1 | 0.38 [0.30, 0.47] | 0.09 | 0.38 | 0.33 (n=3) |
| n16 | 0.34 [0.28, 0.40] | 0.09 | 0.34 | 0.17 (n=1) |
| n64 | 0.32 [0.26, 0.42] | 0.08 | 0.34 | 0.26 (n=3) |
| n142 | 0.30 [0.27, 0.41] | 0.08 | 0.31 | 0.24 (n=5) |

## 3. What the explanations contain (per-subject mean; p = paired Wilcoxon vs base)

| Run | words | PHQ-8 domains named | transcript quotes | examples cited |
|---|---|---|---|---|
| n0 | 95.3 | 2.8 | 2.8 | 0.0 |
| n1 | 105.2 (p <0.001) | 2.9 (p 0.733) | 4.3 (p <0.001) | 0.4 (p <0.001) |
| n16 | 107.4 (p <0.001) | 3.1 (p 0.213) | 4.2 (p <0.001) | 1.8 (p <0.001) |
| n64 | 106.1 (p <0.001) | 2.9 (p 0.460) | 4.0 (p <0.001) | 2.1 (p <0.001) |
| n142 | 104.1 (p 0.006) | 2.6 (p 0.112) | 3.8 (p 0.006) | 1.9 (p <0.001) |

## 4. Share of explanations that name each theme

| Theme | n0 | n1 | n16 | n64 | n142 |
|---|---|---|---|---|---|
| anhedonia | 55% | 55% | 64% | 68% | 55% |
| low mood | 68% | 68% | 79% | 79% | 70% |
| sleep | 74% | 70% | 74% | 66% | 64% |
| fatigue | 30% | 38% | 34% | 30% | 32% |
| appetite | 9% | 19% | 9% | 11% | 11% |
| worthlessness | 34% | 26% | 34% | 21% | 11% |
| concentration | 11% | 11% | 9% | 17% | 13% |
| psychomotor | 0% | 0% | 4% | 2% | 0% |
| diagnosis/therapy history | 43% | 32% | 49% | 45% | 49% |
| protective factors | 77% | 74% | 81% | 79% | 74% |
