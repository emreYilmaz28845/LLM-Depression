# Are cited examples the most similar ones? (Qwen3.8 142-shot, DAIC test 47)

Rank percentile of each cited example among the examples in the prompt: 0 = most similar to the participant, 1 = least similar, 0.5 = what random picking would give. Deterministic, no model calls.

| Measure | Cited examples | Median rank percentile | Share in top 10% | Wilcoxon vs 0.5 (p) |
|---|---|---|---|---|
| TF-IDF cosine (transcript words, all 142 examples) | 89 | 0.34 | 17% | 0.00054 |
| Qwen3.8 embedding cosine (only the 107 train-split examples) | 68 | 0.26 | 19% | 0.00018 |
| List position (0 = first in prompt), for comparison | 89 | 0.10 | 52% | 5.8e-15 |

Most similar example has the same label as the participant (kNN-1): tfidf 28/47, qwen 35/47.
