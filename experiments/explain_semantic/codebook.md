# Item #11 — Semantic analysis of explain-first explanations (DAIC only)

Pre-registered before any coding run. Scope, codebook, prompts and analyses below are fixed;
changes after the run must be logged as deviations in the report.

## Question

When and why does explain-first (`v3_advisor`: 3–6 sentence explanation, then label) change the
label relative to decide-only (`v3_decide`), and why does it hurt in some settings but not others?

## Scope

DAIC-WOZ official test split (n = 47), three settings with matched decide-only runs:

| Setting | Explain-first macro-F1 | Decide-only macro-F1 | Breaks | Fixes |
|---|---:|---:|---:|---:|
| Qwen DAIC zero-shot | .743 | .706 | 1 | 2 |
| Qwen DAIC 142-shot | .816 | .763 | 2 | 4 |
| Kimi DAIC zero-shot | .706 | .810 | 4 | 0 |

Turkish settings are excluded: Turkish explanations contain short verbatim quotes and are not
sent to any external model. Only explanation text is used; transcripts are never read.
Test-split gold has total PHQ-8 and binary label only (no item scores).

## Blinding

The coder sees only the explanation text, with a random item id. Hidden: setting, model,
gold label, gold PHQ-8, decide-only label and the model's final label field.
`Example N` references (many-shot) are replaced by `a reference example`. Items are shuffled.

## Pass A — structural coding (full explanation, sentences numbered)

| Field | Values | Definition |
|---|---|---|
| `sentence_stance` | per sentence: `toward_dep` / `toward_non` / `neutral` / `mixed` | Direction of the evidence or argument in that sentence. |
| `verdict_sentence_index` | int or -1 | Sentence that states the final classification, if any. |
| `phq8_present` | subset of 8 domains | PHQ-8 domains asserted as currently present: `anhedonia`, `depressed_mood`, `sleep`, `fatigue`, `appetite`, `worthlessness_guilt`, `concentration`, `psychomotor`. |
| `phq8_absent_cited` | subset of 8 domains | Domains explicitly said to be absent or not clearly reported. |
| `other_present` | subset | `anxiety`, `trauma_ptsd`, `substance_use`, `suicidality`, `irritability_anger`, `social_isolation`, `grief_loss`, `life_stressors`, `physical_health`. |
| `clinical_history` | `none` / `cited_supporting_dep` / `cited_but_discounted` / `absence_cited_supporting_non` | Use of past/current diagnosis, medication or therapy. |
| `temporal_framing` | `current` / `past_resolved` / `mixed` / `unclear` | Whether symptoms are framed as present now or as a past, resolved episode. |
| `situational_attribution` | bool | Distress is attributed to a specific circumstance and used as an argument against depression. |
| `protective_factors` | subset | `relationships`, `work_school`, `interests_hobbies`, `positive_mood_selfreport`, `coping_help_seeking`, `future_goals`. |
| `protective_role` | `none_listed` / `mentioned_not_weighed` / `counterweight_against_dep` / `dismissed` | How protective factors enter the argument. |
| `threshold_rule` | bool | Invokes a PHQ-8 threshold, clinical cutoff, or "insufficient evidence" as a decision rule. |
| `core_symptom_gate` | bool | Argues against depression because depressed mood or anhedonia is not clearly present. |
| `contrastive_pivot` | `none` / `toward_dep` / `toward_non` | A "however / although / while" turn and the direction it turns the argument. |
| `hedging` | 0 / 1 / 2 | 0 = assertive, 1 = some qualification, 2 = explicitly uncertain / mixed. |
| `evidence_quality_comment` | bool | Comments that the transcript is fragmented, limited or ambiguous. |

## Pass B — implied label (verdict removed)

Sentences that state or name the final label (label words, "classification", "PHQ-8
threshold", "score of 10", "at or above"), and sentences that mention depression together with a
conclusion word (consistent, indicates, suggests, aligns, meets, criteria, rather than, clinical,
syndrome, …), are removed by a fixed regex. This is conservative: some evidence sentences are lost. The coder reads the
remaining evidence sentences and returns `implied_label` (`Depressed` / `Non-depressed`),
`confidence` (1–5) and `evidence_balance` (-2 strongly non … +2 strongly depressed).

## Pre-registered analyses

- **H1 (when: borderline).** Flipped items have smaller |PHQ-8 − 10| than non-flipped items.
  Mann–Whitney, pooled over settings and per setting. For Qwen, also decide-only
  `label_logprob_sum` margin, flipped vs non-flipped.
- **H2 (reasoning vs verdict).** Per setting: accuracy of `implied_label` vs explain-first
  prediction vs decide-only prediction (McNemar, paired). Rate of implied ≠ predicted
  (reasoning–verdict inconsistency), breaks vs others.
- **H3 (recency).** Among non-verdict sentences with a direction: does the prediction agree
  more with the last directional sentence or with the majority? Paired comparison per setting.
- **H4 (why: features of errors).** Per setting and pooled with setting strata,
  direction-specific Fisher tests: toward-non features (`threshold_rule`, `core_symptom_gate`,
  `temporal_framing = past_resolved`, `situational_attribution`,
  `protective_role = counterweight_against_dep`, `contrastive_pivot = toward_non`) vs FN among
  gold = 1; toward-dep features (`clinical_history = cited_supporting_dep`,
  `contrastive_pivot = toward_dep`) vs FP among gold = 0.
- **H5 (why Kimi zero-shot is hurt).** Same 47 subjects: Kimi zs vs Qwen zs feature rates,
  McNemar per feature.
- **H6 (clinical-history anchoring).** Among gold = 0: FP rate when `clinical_history =
  cited_supporting_dep` vs otherwise, for both explain-first and decide-only predictions.
- Break / fix / stable feature profiles: descriptive only (n is small).
- Multiple testing: Benjamini–Hochberg FDR at .05 within H4 and within H5.

## Reliability

- Pass A re-run on 30 random items: coder self-agreement (Cohen's kappa per field).
- 30 stratified items (all flips + random stable) exported for manual coding of
  `implied_label`, `threshold_rule`, `core_symptom_gate`, `clinical_history`,
  `protective_role`, `temporal_framing` → human–coder kappa.

## Limitations (fixed in advance)

- No transcript: faithfulness (is a claim true, was evidence omitted) is not assessed.
- n = 47 per setting; 7 breaks and 6 fixes in total.
- The coder is a different LLM from the models that wrote the explanations, but still an LLM.
