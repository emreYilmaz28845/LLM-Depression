# Blind Claude Opus 5.5 judgement of Qwen3.8 explanations (DAIC official test)

Judge sees transcript + two anonymous explanations (with the label each argues), never the gold label or shot count; each pair judged in both orders. Scores 1-5 (unsupported_claims = count, lower is better).

## n0 vs n1 (n=47 subjects)

Preferred in both orders: **n1 19**, n0 15, tie/split 13; sign test p 0.608. Both orders agreed on 34/47 subjects.

| Criterion | n0 | n1 | diff (n1 − n0) | Wilcoxon p |
|---|---|---|---|---|
| grounding | 3.96 | 3.91 | -0.04 | 0.775 |
| clinical_relevance | 3.84 | 3.82 | -0.02 | 0.700 |
| specificity | 3.68 | 3.93 | +0.24 | 0.020 |
| coherence | 4.07 | 3.99 | -0.09 | 0.222 |
| unsupported_claims | 0.76 | 0.80 | +0.04 | 0.686 |

## n0 vs n16 (n=47 subjects)

Preferred in both orders: **n16 21**, n0 17, tie/split 9; sign test p 0.627. Both orders agreed on 38/47 subjects.

| Criterion | n0 | n16 | diff (n16 − n0) | Wilcoxon p |
|---|---|---|---|---|
| grounding | 3.99 | 4.03 | +0.04 | 0.673 |
| clinical_relevance | 3.91 | 3.88 | -0.03 | 0.610 |
| specificity | 3.77 | 3.93 | +0.16 | 0.071 |
| coherence | 4.14 | 4.10 | -0.04 | 0.446 |
| unsupported_claims | 0.77 | 0.69 | -0.07 | 0.588 |

## n0 vs n142 (n=47 subjects)

Preferred in both orders: **n142 15**, n0 21, tie/split 11; sign test p 0.405. Both orders agreed on 36/47 subjects.

| Criterion | n0 | n142 | diff (n142 − n0) | Wilcoxon p |
|---|---|---|---|---|
| grounding | 3.98 | 4.01 | +0.03 | 0.753 |
| clinical_relevance | 3.88 | 3.63 | -0.26 | 0.018 |
| specificity | 3.81 | 3.68 | -0.13 | 0.318 |
| coherence | 4.11 | 3.84 | -0.27 | 0.003 |
| unsupported_claims | 0.77 | 0.57 | -0.19 | 0.115 |

