# C1 reject option, v3_reject (DAIC official test, 47 subjects)

Prompt: v3_advisor (or its zero-shot twin) plus a third label "Can't tell" and one neutral sentence:
"If the transcript does not give you enough evidence to choose between Depressed and Non-depressed, answer
"Can't tell" instead of guessing." Binary example labels, no PHQ band shown. Qwen3.8-27B, greedy, no thinking.
Code commit ea5c51e (prompt 9fb1263). MN5 jobs: 0-shot 50041350, 142-shot 50043263 (both COMPLETED 0:0).
Local copy: `outputs/reject/test47_{zero,many}/` (gitignored).

| Shots | "Can't tell" | Macro-F1 (reject prompt) | Macro-F1 (binary v3, same 47) | Band subjects (PHQ-8 8-12) abstained |
|---|---|---|---|---|
| 0 | 0 / 47 | 0.763 | 0.743 | 0 / 9 |
| 142 | 0 / 47 | 0.790 | 0.816 | 0 / 9 |

## v3_reject_lf: label before explanation + cost of a wrong label (2026-12-12)

Same as v3_reject, but the label comes first and the prompt adds: "A wrong label is worse than answering "Can't
tell"." Still no band hint (the DAIC context sentence, shared by all prompts, says Depressed means PHQ-8 >= 10).
Code e95702c; MN5 jobs 50046414 (0-shot), 50046635 (142-shot), both COMPLETED 0:0. At 142 shots 5 answers had a
trailing comma after the explanation ('"...",\n}') and were first parsed as invalid; all 5 had a clear label
("Non-depressed", all correct). parse_answer_reject now tolerates the trailing comma; numbers below are rescored
locally (`outputs/reject/*/metrics_rescored.json`); no other answer changed in any reject run.

| Shots | Prompt | "Can't tell" | Coverage | Macro-F1 on decided | Band abstained |
|---|---|---|---|---|---|
| 0 | v3_reject (explanation first) | 0 / 47 | 100% | 0.763 | 0 / 9 |
| 0 | v3_reject_lf (label first + cost) | 2 / 47 | 96% | 0.680 | 0 / 9 |
| 142 | v3_reject (explanation first) | 0 / 47 | 100% | 0.790 | 0 / 9 |
| 142 | v3_reject_lf (label first + cost) | 0 / 47 | 100% | 0.783 | 0 / 9 |

- Label first plus a stated cost still gives almost no abstentions (2/94). The two 0-shot abstentions are true
  Non-depressed subjects outside the band, and the forced decision gets both right.
- Label first costs accuracy at 0 shots (0.763 -> 0.680) but not at 142 shots (0.790 -> 0.783): without examples
  the explanation helps the decision; with 142 examples the label is set by the examples.
- Borderline (PHQ-8 8-12) is not the same as "can't tell": the band is label noise near the cut-off, "can't tell"
  is missing evidence in the transcript. The main reject metric is selective accuracy (risk-coverage); the band is
  a secondary view.

- The model never abstains with a neutral instruction. Summed log-prob of "Can't tell" at the label position:
  median -12.1 (0-shot) and -12.6 (142-shot); highest -3.8 and -6.5.
- The binary label log-prob is also nearly flat after the explanation (see
  `experiments/papermaxxing/CONFIDENCE_BASELINE.md` on the shot-curve branch), so neither the explicit option nor
  the post-hoc log-prob gives a usable reject signal in this setup.
- Macro-F1 changes (+0.02 / -0.03) are within noise for n=47 and come from a changed instruction, not abstention.
- Next options (not run): an instruction that names the cost of a wrong answer or the cut-off; examples labelled
  "Can't tell" for band cases (as in v3_fourclass); or reject from a pre-explanation confidence.
