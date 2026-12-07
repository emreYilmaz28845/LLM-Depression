# OZY-174 — Qwen3.8-27B zero-shot vs many-shot vs text LoRA, all datasets

Macro-F1. Many-shot: shot pool = the fold's train subjects (all of them), same advisor prompt + explanation, folds = `outputs/text_embedding_replication/study/fold_assignments.csv` (LoRA outer folds), metric = mean over 5 folds. Text LoRA = Qwen3.8 LoRA, LLM decision, mean ± sd of 3 seeds (`analysis_20261026/grid2x2_3seed.json`, llm_m). DAIC = official test 47 (earlier runs, RESULTS.md; LoRA from OZY-149).

| Dataset | n | Zero-shot | Many-shot (shots) | Text LoRA |
|---|---|---|---|---|
| DAIC (test 47) | 47 | .743 | .816 (142) | .763 |
| Androids | 116 | .793 | .845 (92-94) | .859 ± .005 |
| CMDC | 78 | .928 | .986 (61-63) | .980 ± .008 |
| D3TEC | 62 | .587 | .646 (49-51) | .634 ± .055 |
| Turkish | 120 | .550 | .672 (95-97) | .743 ± .009 |

All runs complete, 0 invalid answers. Outputs: `outputs/manyshot_folds/<ds>_{0,all}/metrics.json`.

Takeaway: many-shot beats zero-shot on every dataset (+.05 to +.12) and roughly matches LoRA without training; only Turkish stays clearly below LoRA.
