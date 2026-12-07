# Qwen3.8 explanations by shot count (Turkish LOPO-120, n=120 subjects in every run)

Same prompt family, greedy decoding; only the number of labelled examples changes. Reference run for flips and similarity: `n0`. p-values are exact two-sided paired tests (McNemar for decisions, Wilcoxon signed-rank for per-subject features), uncorrected.

## 1. Decisions

| Run | correct | flips vs base | flips that fix an error | flips that add an error | McNemar p |
|---|---|---|---|---|---|
| n0 | 85/120 | 0 | 0 | 0 | – |
| n1 | 85/120 | 48 | 24 | 24 | 1.000 |
| n16 | 85/120 | 12 | 6 | 6 | 1.000 |
| n119 | 89/120 | 18 | 11 | 7 | 0.481 |

## 2. How much the explanation changes (TF-IDF cosine to the base run)

Same subject = the base run's explanation for the same person. Different subject = mean cosine to the base run's explanations of all other people (what 'unrelated' looks like).

| Run | same subject, median [IQR] | different subject, median | same-label decision, median | flipped decision, median |
|---|---|---|---|---|
| n1 | 0.29 [0.22, 0.36] | 0.09 | 0.34 | 0.20 (n=48) |
| n16 | 0.33 [0.24, 0.39] | 0.08 | 0.34 | 0.19 (n=12) |
| n119 | 0.32 [0.23, 0.41] | 0.08 | 0.33 | 0.20 (n=18) |

## 3. What the explanations contain (per-subject mean; p = paired Wilcoxon vs base)

| Run | words | PHQ-8 domains named | transcript quotes | examples cited |
|---|---|---|---|---|
| n0 | 111.3 | 2.6 | 1.4 | 0.0 |
| n1 | 116.6 (p 0.006) | 2.9 (p 0.095) | 2.5 (p <0.001) | 0.7 (p <0.001) |
| n16 | 123.6 (p <0.001) | 2.7 (p 0.624) | 3.4 (p <0.001) | 1.6 (p <0.001) |
| n119 | 118.6 (p <0.001) | 2.5 (p 0.279) | 3.1 (p <0.001) | 1.8 (p <0.001) |

## 4. Share of explanations that name each theme

| Theme | n0 | n1 | n16 | n119 |
|---|---|---|---|---|
| anhedonia | 72% | 92% | 84% | 79% |
| low mood | 76% | 80% | 76% | 69% |
| sleep | 17% | 18% | 18% | 16% |
| fatigue | 42% | 52% | 43% | 44% |
| appetite | 4% | 6% | 7% | 6% |
| worthlessness | 34% | 25% | 27% | 22% |
| concentration | 8% | 8% | 5% | 6% |
| psychomotor | 11% | 4% | 7% | 8% |
| diagnosis/therapy history | 13% | 8% | 15% | 13% |
| protective factors | 52% | 67% | 58% | 52% |
