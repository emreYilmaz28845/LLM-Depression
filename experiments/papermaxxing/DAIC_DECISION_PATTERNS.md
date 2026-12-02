# DAIC decision patterns (OZY-175) and conflicting cases (OZY-176)

DAIC official test, n=47. Qwen3.8-27B, same advisor prompt; zero-shot vs 142-shot. Themes = keyword match on the explanation (same lexicon as explanation_compare.py). Deterministic.

## OZY-175 — themes named, by decision (% of explanations)

| Theme | 0-shot Dep | 0-shot Non-dep | 142-shot Dep | 142-shot Non-dep |
|---|---|---|---|---|
| anhedonia | 21 | 79 | 35 | 70 |
| low mood | 47 | 82 | 50 | 85 |
| sleep | 74 | 75 | 65 | 63 |
| fatigue | 21 | 36 | 25 | 37 |
| appetite | 5 | 11 | 10 | 11 |
| worthlessness | 32 | 36 | 10 | 11 |
| concentration | 5 | 14 | 15 | 11 |
| psychomotor | 0 | 0 | 0 | 0 |
| diagnosis/therapy history | 68 | 25 | 60 | 41 |
| protective factors | 53 | 93 | 55 | 89 |
| n decisions | 19 | 28 | 20 | 27 |

## OZY-176 — conflicting decisions (5 of 47)

| Subject | Gold | 0-shot | 142-shot | Right | Themes only in 0-shot | Themes only in 142-shot | Quotes 0/142 | Citations 142 | Words 0/142 |
|---|---|---|---|---|---|---|---|---|---|
| 300 | 0 | 0 | 1 | 0-shot | – | sleep | 2/7 | 2 | 93/94 |
| 410 | 1 | 0 | 1 | 142-shot | anhedonia, low mood, sleep | – | 1/8 | 2 | 103/126 |
| 424 | 0 | 1 | 0 | 142-shot | – | diagnosis/therapy history | 5/6 | 2 | 90/187 |
| 453 | 1 | 0 | 1 | 142-shot | – | – | 1/1 | 2 | 130/106 |
| 481 | 0 | 1 | 0 | 142-shot | – | protective factors | 1/4 | 2 | 94/99 |

Right in conflicts: 0-shot 1, 142-shot 4. When both agree (42): accuracy 83%.

Caveat: keyword matching does not see negation, so a theme in a Non-dep explanation is often a denial ("no low mood", "sleeps well"). Read the table as "what the model talks about", not "what it found present".

Takeaways:
- OZY-175: Dep decisions lean on diagnosis/therapy history (60-68% vs 25-41%); Non-dep decisions lean on protective factors (89-93%) and on ruling out low mood / anhedonia. Many-shot mostly drops worthlessness (32-36% → 10-11%) and otherwise keeps the same pattern.
- OZY-176: the two runs disagree on 5/47 subjects; 142-shot is right in 4 of them (2 extra true positives, 2 removed false positives, mostly by weighing therapy history and protective factors); 0-shot is right in 1. McNemar on 5 flips is not significant (p .375, EXPLANATION_CHANGE.md).
