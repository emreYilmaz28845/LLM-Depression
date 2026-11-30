# DAIC official test (n=47, 14 depressed): bootstrap 95% CIs

Stratified subject bootstrap, 10000 draws, seed 0. Paired column: reference (Qwen3.8 142-shot) minus the run, same draws; * = CI excludes 0.

| Run | macro-F1 [95% CI] | pos-F1 [95% CI] | UAR [95% CI] | ref − run macro-F1 [95% CI] | disagree |
|---|---|---|---|---|---|
| Qwen3.8 142-shot | 0.816 [0.704, 0.925] | 0.765 [0.645, 0.897] | 0.858 [0.752, 0.939] | reference | - |
| Qwen3.8 64-shot | 0.716 [0.576, 0.841] | 0.625 [0.439, 0.788] | 0.736 [0.589, 0.868] | +0.100 [+0.024, +0.204] * | 4 |
| Qwen3.8 16-shot | 0.763 [0.631, 0.880] | 0.688 [0.516, 0.839] | 0.787 [0.649, 0.904] | +0.053 [-0.032, +0.152] | 4 |
| Qwen3.8 1-shot | 0.730 [0.603, 0.853] | 0.667 [0.526, 0.800] | 0.777 [0.649, 0.888] | +0.086 [+0.000, +0.192] | 6 |
| Qwen3.8 0-shot (v3 twin) | 0.743 [0.610, 0.862] | 0.667 [0.500, 0.815] | 0.772 [0.634, 0.894] | +0.072 [-0.020, +0.177] | 5 |
