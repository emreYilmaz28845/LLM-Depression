"""Shuffled-order control: same 142 shots, two prompt orders (shot_seed 0 vs 1), DAIC test 47.

Does a citation follow the example (content) or its slot in the prompt (position)? Compares per-example citation counts
across orders, per-target cited-set overlap, and decision agreement. Aggregates only (no subject ids).
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import spearmanr

A = Path(os.environ.get("RUN_A", "/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/full_daic"))
B = Path(os.environ.get("RUN_B", "outputs/shuffled_order/shuffled_n142_seed1"))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/shuffled_order/ORDER_COMPARE.md")


def load(run):
    order = json.loads((run / "run_info.json").read_text())["example_subjects"]
    resp = {r["subject_id"]: r for r in map(json.loads, (run / "responses.jsonl").read_text().splitlines())}
    cited = {t: list(dict.fromkeys(c["subject_id"] for c in (r.get("cited_examples") or []) if c.get("subject_id") in order))
             for t, r in resp.items()}
    return order, resp, cited


oa, ra, ca = load(A)
ob, rb, cb = load(B)
assert sorted(oa) == sorted(ob)
pa, pb = {s: i for i, s in enumerate(oa)}, {s: i for i, s in enumerate(ob)}
na = Counter(s for v in ca.values() for s in v)
nb = Counter(s for v in cb.values() for s in v)
ex = oa
rho_ex = spearmanr([na[s] for s in ex], [nb[s] for s in ex]).statistic          # same example, both orders
by_slot_a = [na[oa[i]] for i in range(len(ex))]
by_slot_b = [nb[ob[i]] for i in range(len(ex))]
rho_slot = spearmanr(by_slot_a, by_slot_b).statistic                              # same slot, both orders
# examples that were in the first 10% in A: where are they in B and are they still cited?
k = len(ex) // 10
headA = set(oa[:k]); headB = set(ob[:k])
cit_headA_in_A = sum(na[s] for s in headA); cit_headA_in_B = sum(nb[s] for s in headA)
cit_headB_in_B = sum(nb[s] for s in headB); cit_headB_in_A = sum(na[s] for s in headB)
ta, tb = sum(na.values()), sum(nb.values())
# per-target overlap
both = [t for t in ca if ca[t] and cb.get(t)]
jac = [len(set(ca[t]) & set(cb[t])) / len(set(ca[t]) | set(cb[t])) for t in both]
anyov = sum(bool(set(ca[t]) & set(cb[t])) for t in both)
agree = sum(ra[t].get("pred") == rb[t].get("pred") for t in ra)
topA = [s for s, _ in na.most_common(10)]
L = ["# Shuffled-order control (Qwen3.8 142-shot, DAIC test 47): order seed 0 vs seed 1", "",
     "Same 142 examples and prompt, only the example order differs. Aggregates only.", "",
     f"- Decisions identical: {agree}/47",
     f"- Citations: seed0 {ta}, seed1 {tb}; distinct examples cited {len(na)} vs {len(nb)}, cited in both {len(set(na) & set(nb))}",
     f"- Spearman of per-EXAMPLE citation counts across orders (content): {rho_ex:.2f}",
     f"- Spearman of per-SLOT citation counts across orders (position): {rho_slot:.2f}",
     f"- First-10% slots ({k} examples): seed0 head gets {cit_headA_in_A/ta:.0%} of seed0 citations but {cit_headA_in_B/tb:.0%} of seed1 citations once moved;"
     f" seed1 head gets {cit_headB_in_B/tb:.0%} of seed1 citations vs {cit_headB_in_A/ta:.0%} in seed0",
     f"- Targets citing in both runs: {len(both)}; share with >=1 common cited example {anyov}/{len(both)}; mean Jaccard {sum(jac)/len(jac):.2f}",
     "", "| seed0 top-10 example | seed0 pos | seed0 cites | seed1 pos | seed1 cites |", "|---|---|---|---|---|"]
L += [f"| {i+1} | #{pa[s]+1} | {na[s]} | #{pb[s]+1} | {nb[s]} |" for i, s in enumerate(topA)]
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
