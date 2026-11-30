# Blind Claude Opus 5.5 judgement of Qwen3.8 explanations (DAIC official test)

Judge sees transcript + two anonymous explanations (with the label each argues), never the gold label or shot count; each pair judged in both orders. Scores 1-5 (unsupported_claims = count, lower is better).

## n0 vs n16 (n=47 subjects)

Preferred in both orders: **n16 20**, n0 17, tie/split 10; sign test p 0.743. Both orders agreed on 37/47 subjects.

Judge also saw the transcripts + labels of the cited examples.

| Criterion | n0 | n16 | diff (n16 − n0) | Wilcoxon p |
|---|---|---|---|---|
| grounding | 4.02 | 3.97 | -0.05 | 0.845 |
| clinical_relevance | 3.98 | 3.96 | -0.02 | 0.686 |
| specificity | 3.74 | 3.89 | +0.15 | 0.091 |
| coherence | 4.16 | 4.02 | -0.14 | 0.094 |
| unsupported_claims | 0.73 | 0.66 | -0.07 | 0.483 |

Citation validity (n16, 34 answers that cite): mean 2.85, share <= 2 (not really similar) 18%, distribution 1-5 [0, 6, 22, 6, 0]; Spearman with mean cited list position +0.01 (p 0.951).

## n0 vs n142 (n=47 subjects)

Preferred in both orders: **n142 14**, n0 19, tie/split 14; sign test p 0.487. Both orders agreed on 33/47 subjects.

Judge also saw the transcripts + labels of the cited examples.

| Criterion | n0 | n142 | diff (n142 − n0) | Wilcoxon p |
|---|---|---|---|---|
| grounding | 4.06 | 3.97 | -0.10 | 0.536 |
| clinical_relevance | 3.98 | 3.83 | -0.15 | 0.130 |
| specificity | 3.82 | 3.69 | -0.13 | 0.175 |
| coherence | 4.15 | 3.78 | -0.37 | <0.001 |
| unsupported_claims | 0.72 | 0.65 | -0.07 | 0.535 |

Citation validity (n142, 41 answers that cite): mean 2.87, share <= 2 (not really similar) 17%, distribution 1-5 [0, 7, 28, 6, 0]; Spearman with mean cited list position +0.20 (p 0.215).

