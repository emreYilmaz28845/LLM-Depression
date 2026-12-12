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

- The model never abstains with a neutral instruction. Summed log-prob of "Can't tell" at the label position:
  median -12.1 (0-shot) and -12.6 (142-shot); highest -3.8 and -6.5.
- The binary label log-prob is also nearly flat after the explanation (see
  `experiments/papermaxxing/CONFIDENCE_BASELINE.md` on the shot-curve branch), so neither the explicit option nor
  the post-hoc log-prob gives a usable reject signal in this setup.
- Macro-F1 changes (+0.02 / -0.03) are within noise for n=47 and come from a changed instruction, not abstention.
- Next options (not run): an instruction that names the cost of a wrong answer or the cut-off; examples labelled
  "Can't tell" for band cases (as in v3_fourclass); or reject from a pre-explanation confidence.
