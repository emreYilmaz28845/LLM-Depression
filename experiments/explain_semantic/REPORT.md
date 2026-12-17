# Item #11 — When and why explain-first changes the label (DAIC test, n = 47)

Pre-registration: `codebook.md` (commit 72ef10d). Coder: Claude Opus via `claude -p`, no tools,
blinded to setting, model, gold, decide-only label and final label field. Inputs: explanation
text only, never transcripts. Turkish settings out of scope. Coding cost $5.57.
Reproduce: `code_explanations.py prepare|code|rerun`, then `analyze.py` (results in
`outputs/explain_semantic/results.json`).

## Settings

| Setting | Explain-first | Decide-only | Breaks | Fixes |
|---|---:|---:|---:|---:|
| Qwen DAIC zero-shot | .743 | .706 | 1 | 2 |
| Qwen DAIC 142-shot | .816 | .763 | 2 | 4 |
| Kimi DAIC zero-shot | .706 | .810 | 4 | 0 |

## Findings

**1. When: flips happen on borderline cases (H1).**

| | Flipped | Not flipped | p (one-sided) |
|---|---:|---:|---:|
| Median \|PHQ-8 − 10\|, pooled (13 vs 128) | 2 | 7 | .0002 |
| Qwen zs decide margin (summed log-prob) | 1.25 | 5.88 | .003 |
| Qwen 142 decide margin | 0.75 | 3.75 | .001 |

Flipped PHQ-8 scores: 2, 2, 7, 7, 9, 9, 10, 10, 12, 12, 12, 12, 17. Explaining mostly re-decides
cases where the decide-only answer was already uncertain; whether the net effect is positive
depends on which way these borderline cases tip.

**2. The label follows the written reasoning (H2).** With the conclusion sentences removed, the
coder's implied label matches the model's final label in 44/46, 45/47 and 45/47 explanations.
Implied-label accuracy equals explain-first accuracy (.761/.761, .787/.830, .745/.745).
The model does not argue one way and label another; the change happens in how the evidence is
weighed in the text.

**3. Why Kimi zero-shot is hurt: an evidence-sufficiency rule (H5).** Kimi invokes a
"not enough evidence for the PHQ-8 threshold" rule in 20/47 explanations vs 4/47 for Qwen zero-shot
on the same subjects (McNemar p = .0009, FDR q = .009). It also lists more protective factors
(2.9 vs 1.9 per explanation). All 5 Kimi false negatives use this rule vs 13/26 true negatives
(exploratory, p = .058; pooled over settings 5/9 vs 14/77, p = .022). Three of these false negatives
were correct under decide-only. The typical pattern: list symptoms, pivot ("However, …") to work,
hobbies and relationships, note that persistent low mood or anhedonia is "not clearly" present,
conclude "insufficient for the threshold".

**4. Error explanations otherwise look like correct ones.** The pre-registered H4 tests are
strongly significant (e.g. protective factors as counterweight: FN 9/9 vs 0/33 among gold = 1), but
this is circular: an explanation ending in Non-depressed argues against depression by construction.
Comparing errors with correct calls of the same predicted class (exploratory), no feature separates
them except the threshold rule above: correct Non-depressed calls also use protective counterweights
(77/77), core-symptom gating (52/77) and "however" pivots (48/77). The argument template is
generic and does not discriminate.

**5. Main false-positive source in every mode: clinical-history anchoring (H6).** Among gold
non-depressed participants whose explanation cites a diagnosis, medication or therapy as evidence
(6–7 per setting), nearly all are predicted Depressed, under explain-first (7/7, 6/6, 6/7) and
under decide-only (6/7, 5/6, 6/7); without such a mention the FP rate is 0–2 of 26–27. This is not
specific to explaining. Among predicted positives, history is cited about as often in true
positives (26/33) as in false positives (19/22): the models treat history as current depression.

**6. Recency could not be tested (H3).** The last directional sentence and the majority direction
agree in all but 3 explanations (all Kimi; the label followed the last sentence in 3/3).

## Reliability

Coder self-agreement on a 30-item re-run: kappa .72 (temporal framing) to 1.00 (clinical history);
threshold rule .84, core-symptom gate .93, protective role .94, pivot .95.
Human–coder agreement: pending (`outputs/explain_semantic/human_coding_sheet.csv`, 30 items incl.
all 13 flips).

## Deviations from pre-registration

- Verdict-removal regex for pass B was broadened before the run (sentences that mention depression
  together with a conclusion word); one Qwen zero-shot explanation had no evidence sentence left and
  is excluded from H2.
- Within-predicted-class comparison (finding 4) was added after seeing H4; it is exploratory.

## Limitations

- No transcript: whether claims are true or evidence was omitted is not assessed.
- 7 breaks and 6 fixes in total; per-setting tests are underpowered.
- Test-split gold has no PHQ-8 item scores, so symptom coverage could not be checked against items.
- The coder is an LLM; human agreement is still pending.
- Turkish settings (including Qwen TR zero-shot, the largest drop) are not covered.
