# Turkish LOPO-120 (n=120, 83 depressed): bootstrap 95% CIs

Stratified subject bootstrap, 10000 draws, seed 0. Paired column: reference (Qwen3.8 119-shot) minus the run, same draws; * = CI excludes 0.

| Run | macro-F1 [95% CI] | pos-F1 [95% CI] | UAR [95% CI] | ref − run macro-F1 [95% CI] | disagree |
|---|---|---|---|---|---|
| Qwen3.8 119-shot | 0.634 [0.534, 0.727] | 0.832 [0.793, 0.870] | 0.626 [0.548, 0.706] | reference | - |
| Qwen3.8 16-shot | 0.597 [0.498, 0.689] | 0.809 [0.763, 0.850] | 0.594 [0.515, 0.675] | +0.037 [-0.029, +0.104] | 10 |
| Qwen3.8 1-shot | 0.695 [0.615, 0.773] | 0.759 [0.677, 0.830] | 0.737 [0.653, 0.815] | -0.061 [-0.174, +0.047] | 42 |
| Qwen3.8 0-shot (v3 twin) | 0.551 [0.458, 0.646] | 0.817 [0.783, 0.848] | 0.565 [0.500, 0.637] | +0.083 [-0.024, +0.190] | 18 |
