# Qwen3.8-27B with the Opus DAIC rubric (rubric_v1): results

Cenk Hoca (2026-12-05): Opus extracts a rubric from DAIC, Qwen gets it in the prompt. Rubric: `rubric_v1.md`
(Claude Opus 5.5, effort high, from the 142 DAIC train+dev subjects only, `experiments/manyshot_claude/induce_rubric.py`).
Qwen prompt: dataset context + rubric + one transcript, no examples; greedy, thinking off. DAIC only (user decision:
the rubric is not applied to Turkish).

Run: MN5 acc_debug job 49768328, COMPLETED 18:34, deployment
`daic-opus-rubric-20261205-20261205T160244Z-6b1d5b55-2004131e` (commit 6b1d5b5), reference manifest 8d96abc2a411.
Determinism and uncached-prefill checks identical. 0 INVALID, 0 cut answers (max 337 tokens), ~19 s per subject.

## DAIC official test (47 subjects, 14 depressed)

Paired stratified bootstrap, 10000 draws, seed 0 (`experiments/papermaxxing/bootstrap_ci.py`).

| Method | macro-F1 [95% CI] | pos-F1 | UAR | rubric − method macro-F1 [95% CI] |
|---|---|---|---|---|
| **Qwen3.8 + Opus rubric, 0 examples** | **0.776 [0.619, 0.894]** | 0.667 | 0.755 | — |
| Qwen3.8 142-shot + explanation | 0.816 [0.704, 0.925] | 0.765 | 0.858 | −0.040 [−0.199, +0.095] |
| Qwen3.8 0-shot (v3 twin) | 0.743 [0.610, 0.862] | 0.667 | 0.772 | +0.033 [−0.136, +0.184] |
| Opus 5.5 zero-shot (advisor v3) | 0.763 [0.631, 0.880] | 0.688 | 0.787 | +0.013 [−0.153, +0.164] |
| Opus 5.5 many-shot (advisor v3) | 0.743 [0.608, 0.858] | 0.667 | 0.772 | +0.033 [−0.135, +0.184] |

- Confusion: TP 8, FN 6, FP 2, TN 31. The rubric is conservative: 10 predicted depressed of 14.
- The generated label equals the rubric's decision rule on the model's own criterion scores for 47/47, and the
  model's total equals the recomputed total for 47/47: Qwen follows the rubric mechanically.
- Rubric total as a continuous score: AUROC 0.851, Spearman with PHQ-8 0.747. Label-margin AUROC 0.753.
- Errors: 4 of 6 FNs have PHQ-8 10-12 or total 5-6 (near both thresholds); the 2 FPs (PHQ 5 and 9) scored high on
  C8 (recent depression or treatment), the history cue the rubric itself warns about.
- Mean criterion score, depressed vs non-depressed: C1 low mood 1.29 vs 0.33, C8 active condition 1.14 vs 0.36,
  C3 sleep 1.00 vs 0.27, C12 protective -0.14 vs -0.97; C5 appetite and C7 concentration almost never scored.
- No difference is significant at n = 47 (all paired CIs include 0). The threshold (7) was set by Opus from train+dev
  and was not tuned on test.
- Outputs (not in git): `outputs/rubric_daic/` (responses, metrics, bootstrap, logs).

## Cutoff calibrated on train+dev (2026-12-06)

Qwen + rubric_v1 was also run on the 142 official train+dev subjects (MN5 acc_debug job 49794103, 45 min,
0 INVALID). The label `rule_total >= k` was swept on train+dev only, and k = 3 was chosen (max macro-F1, rule fixed
before the run in `rubric_threshold.py`). It was then applied once to the test responses that already existed.
Opus wrote the rubric from these same 142 subjects, so the train+dev numbers are optimistic.

| | split | k | macro-F1 [95% CI] | pos-F1 | UAR | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|---|
| rubric rule (≥7, grey band 5–6) | train+dev | 7 | .724 | .576 | .701 | 19 | 23 | 5 | 95 |
| calibrated cutoff | train+dev | 3 | .784 | .710 | — | 33 | 9 | 18 | 82 |
| rubric rule | test 47 | 7 | .776 [.619, .894] | .667 | .755 | 8 | 6 | 2 | 31 |
| calibrated cutoff | test 47 | 3 | .743 [.613, .862] | .667 | .772 | 11 | 3 | 8 | 25 |

- Train+dev confirms that the rubric's cutoff is too high for Qwen's scores. Qwen scores lower than Opus assumed:
  k = 7 gives 29 FN out of 42.
- On test, the calibrated cutoff does not raise macro-F1 (.776 → .743, CIs overlap). It trades 3 FN for 6 FP, and UAR
  rises slightly. 9 test labels flip.
- The train+dev macro-F1 is flat for k = 2–4 (.779–.784), so the choice among these is not sharp.
- Rubric total AUROC: train+dev .878, test .851. The ranking holds, but no single cutoff beats the rubric rule on test.
