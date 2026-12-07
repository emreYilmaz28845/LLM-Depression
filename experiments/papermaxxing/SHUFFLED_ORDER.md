# Shuffled-order many-shot control (DAIC test 47, Qwen3.8-27B, v3_advisor, 142 shots)

Question: are examples cited because they come first in the prompt, or because they are similar to the participant?
Run: same 142 train+dev examples and prompt as full_daic (order seed 0); only the order changed (seed 1).
MN5 acc_debug job 49827216 (4 GPU, 36 min), 47/47 valid answers.

| | seed 0 (reference) | seed 1 (shuffled) |
|---|---|---|
| Macro-F1 | .816 | .743 |
| Decisions identical | | 44/47 |
| Citations in first 10% of the list | 52% | 43% |
| Cited examples, median TF-IDF similarity rank (0 = most similar) | .34 | .32 |

Order comparison (table below):
- The examples that were first in seed 0 get 47% of citations there, but only 5% once moved; seed 1's new first examples get 43% vs 0% before.
- Seed 0's two most cited examples (14 and 13 citations at positions #1 and #2) get 0 and 2 citations at positions #87 and #59.
- Per-participant cited sets barely overlap (4/33 share any example; mean Jaccard .04).

Takeaway: citations follow list position, not the example. Cited examples are also somewhat more similar than chance
(TF-IDF rank .32-.34, p < .001 in both orders), so similarity plays a smaller second role. Decisions are mostly
order-stable (44/47) but macro-F1 moves .816 → .743, so the .816 should be reported with order variance.

Same 142 examples and prompt, only the example order differs. Aggregates only.

- Decisions identical: 44/47
- Citations: seed0 89, seed1 75; distinct examples cited 32 vs 30, cited in both 9
- Spearman of per-EXAMPLE citation counts across orders (content): 0.10
- Spearman of per-SLOT citation counts across orders (position): 0.16
- First-10% slots (14 examples): seed0 head gets 47% of seed0 citations but 5% of seed1 citations once moved; seed1 head gets 43% of seed1 citations vs 0% in seed0
- Targets citing in both runs: 33; share with >=1 common cited example 4/33; mean Jaccard 0.04

| seed0 top-10 example | seed0 pos | seed0 cites | seed1 pos | seed1 cites |
|---|---|---|---|---|
| 1 | #1 | 14 | #87 | 0 |
| 2 | #2 | 13 | #59 | 2 |
| 3 | #47 | 6 | #108 | 1 |
| 4 | #40 | 6 | #22 | 1 |
| 5 | #3 | 5 | #130 | 0 |
| 6 | #44 | 4 | #56 | 0 |
| 7 | #4 | 4 | #89 | 0 |
| 8 | #15 | 4 | #134 | 0 |
| 9 | #31 | 4 | #124 | 0 |
| 10 | #14 | 3 | #138 | 0 |
