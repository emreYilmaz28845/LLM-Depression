# DAIC official test (n=47, 14 depressed): bootstrap 95% CIs

Stratified subject bootstrap, 10000 draws, seed 0. Paired column: reference (Qwen3.8 142-shot + explanation (MN5, bf16)) minus the run, same draws; * = CI excludes 0.

| Run | macro-F1 [95% CI] | pos-F1 [95% CI] | UAR [95% CI] | ref − run macro-F1 [95% CI] | disagree |
|---|---|---|---|---|---|
| Qwen3.8 142-shot + explanation (MN5, bf16) | 0.816 [0.704, 0.925] | 0.765 [0.645, 0.897] | 0.858 [0.752, 0.939] | reference | - |
| Qwen3.8 142-shot + explanation (4090, Q4) | 0.652 [0.527, 0.775] | 0.600 [0.474, 0.722] | 0.717 [0.584, 0.833] | +0.164 [+0.066, +0.274] * | 8 |
| Qwen3.8 zero-shot PHQ-8 items, raw total | 0.755 [0.608, 0.888] | 0.640 [0.400, 0.833] | 0.740 [0.603, 0.878] | +0.061 [-0.069, +0.213] | 9 |
| Opus 142-shot, advisor prompt (v3) | 0.743 [0.608, 0.858] | 0.667 [0.500, 0.812] | 0.772 [0.634, 0.888] | +0.072 [-0.020, +0.177] | 5 |
| Opus 142-shot, v2 prompt | 0.763 [0.631, 0.880] | 0.688 [0.516, 0.839] | 0.787 [0.649, 0.904] | +0.053 [-0.051, +0.164] | 6 |
| Opus zero-shot, advisor prompt (v3) | 0.763 [0.631, 0.880] | 0.688 [0.516, 0.839] | 0.787 [0.649, 0.904] | +0.053 [-0.051, +0.164] | 6 |
| Opus zero-shot, original (v1) | 0.724 [0.591, 0.847] | 0.647 [0.485, 0.800] | 0.756 [0.619, 0.879] | +0.092 [-0.021, +0.215] | 8 |
| Opus zero-shot PHQ-8 items v4, raw total (run 1) | 0.776 [0.626, 0.894] | 0.667 [0.421, 0.846] | 0.755 [0.618, 0.883] | +0.040 [-0.095, +0.197] | 10 |
| Opus zero-shot PHQ-8 items v4, calibrated (run 1) | 0.796 [0.662, 0.905] | 0.714 [0.518, 0.875] | 0.796 [0.659, 0.919] | +0.019 [-0.100, +0.151] | 8 |
| Opus zero-shot v5 (history is not evidence) | 0.766 [0.626, 0.894] | 0.667 [0.444, 0.846] | 0.761 [0.618, 0.888] | +0.050 [-0.066, +0.185] | 7 |
