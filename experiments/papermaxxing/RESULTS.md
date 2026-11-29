# Papermaxxing results (2026-11-29)

## Items 2 + 4: Qwen3.8 DAIC shot-count curve (official test 47, 14 depressed)

Same model, prompt (v3_advisor; 0 = the same text with only the example parts removed), greedy decoding,
first N shots of one fixed order (nested). 142 = PR 331 run. MN5 acc_debug jobs 49515326 (N=0), N=16 and
49515706 (N=64), all COMPLETED, 0 INVALID, 0 unfinished answers. Deployment
feat-qwen-shot-curve-20261129-20261129T111419Z-da1be555-4fdc0471.

| Shots | macro-F1 [95% CI] | pos-F1 | UAR | TP FN FP TN | cite examples | 142 − N macro-F1 [95% CI] |
|---|---|---|---|---|---|---|
| 0 | 0.743 [0.610, 0.862] | 0.667 | 0.772 | 11 3 8 25 | – | +0.072 [−0.020, +0.177] |
| 16 | 0.763 [0.631, 0.880] | 0.688 | 0.787 | 11 3 7 26 | 34/47 | +0.053 [−0.032, +0.152] |
| 64 | 0.716 [0.576, 0.841] | 0.625 | 0.736 | 10 4 8 25 | 41/47 | +0.100 [+0.024, +0.204] |
| 142 | 0.816 [0.704, 0.925] | 0.765 | 0.858 | 13 1 7 26 | 41/47 | reference |

**Pre-registered verdict (rule written before results): no clear many-shot gain.** The 142 vs 0 paired CI
includes 0. The curve is not monotonic (64 < 0), and runs differ on only 4-5 of 47 subjects, so the 142-shot
lead is within subject-level noise. Same picture as Opus (zero-shot 0.763 vs many-shot 0.743).
What the examples do change: explanations cite them (34-41/47), i.e. the gain is in the explanation, not the label.

## Item 3: bootstrap CIs for all DAIC test-47 LLM runs — see BOOTSTRAP_CI.md
CI half-width ≈ 0.11. No LLM-vs-LLM difference excludes 0 except the 4090 Q4 llama.cpp run
(0.652; MN5 bf16 minus 4090 = +0.164 [+0.066, +0.274]).

## Item 5: PHQ-8 item faithfulness (train+dev 141) — see ITEM_FAITHFULNESS.md
Mood, sleep, tiredness items track the true scores (Spearman 0.5-0.6); appetite (0.3, scored too low by
~0.8) and psychomotor (0.2-0.3) do not; same pattern for Opus and Qwen. Free-text explanation tagging not done.

## Item 0: literature first pass — see LITERATURE.md

## Item 5 (rest): explanation citations by shot count — see CITATIONS_BY_SHOTS.md
Free-text themes and 142-shot citations were already analysed (LLM-Depression/outputs/explanation_analysis/REPORT.md).
New: across 16/64/142 shots, 36-47% of citations go to the first 10% of the example list (random 10%):
a strong position (primacy) bias, so cited examples reflect list order more than similarity. Cited-example
label matches the model's answer more often with more shots (62% → 67% → 83%). (REPORT.md counts 87% at 142
with a different citation unit.) Caveat for the paper: citations are not evidence of similarity-based reasoning.
