"""Citation distribution for Qwen3.8 142-shot explanations, DAIC test 47.

Which prompt examples get cited, how concentrated, where they sit in the prompt list, and whether the cited
example's label agrees with the model's decision. Deterministic, no model calls. Prints aggregates only (anonymous
list positions, no subject ids).
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

RUN = Path(os.environ.get("RUN", "/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/full_daic"))
MAN = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/explanation_sheet/manifests/daic_manifest.jsonl")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "experiments/papermaxxing/CITATION_DISTRIBUTION.md")

order = json.loads((RUN / "run_info.json").read_text())["example_subjects"]
resp = [json.loads(x) for x in (RUN / "responses.jsonl").read_text().splitlines() if x.strip()]
lab = {}
for line in MAN.read_text().splitlines():
    r = json.loads(line)
    lab.setdefault(str(r["subject_id"]), int(r["label"]))
pos = {s: i for i, s in enumerate(order)}
N = len(order)

cites, per_expl, agree, n_with = [], [], [], 0
for r in resp:
    c = list(dict.fromkeys(x["subject_id"] for x in (r.get("cited_examples") or []) if x.get("subject_id") in pos))
    per_expl.append(len(c))
    n_with += bool(c)
    cites += c
    pred = r.get("pred")
    if pred is not None:
        agree += [lab[s] == int(pred) for s in c]

cnt = Counter(cites)
tot = len(cites)
top = cnt.most_common()
def share(k): return sum(v for _, v in top[:k]) / tot
dec = Counter(min(pos[s] * 10 // N, 9) for s in cites)
cited_lab = Counter(lab[s] for s in cites)
pool_lab = Counter(lab[s] for s in order)

L = ["# Citation distribution (Qwen3.8 142-shot, DAIC test 47)", "",
     f"- Explanations with >=1 citation: {n_with}/47; citations per explanation: mean {tot/47:.2f}, max {max(per_expl)}",
     f"- Total citations {tot}; distinct examples cited {len(cnt)}/{N} ({len(cnt)/N:.0%}); never cited {N-len(cnt)}",
     f"- Top 1 / 3 / 5 / 10 examples take {share(1):.0%} / {share(3):.0%} / {share(5):.0%} / {share(10):.0%} of citations",
     f"- Most cited examples (prompt position 1-based: times cited): " + ", ".join(f"#{pos[s]+1}: {v}" for s, v in top[:10]),
     f"- Cited example label: Depressed {cited_lab[1]}/{tot} ({cited_lab[1]/tot:.0%}) vs prompt pool {pool_lab[1]}/{N} ({pool_lab[1]/N:.0%})",
     (f"- Cited example label = model decision: {sum(agree)}/{len(agree)} ({sum(agree)/len(agree):.0%})" if agree else "- decision field not found"),
     "", "| Prompt position decile | Citations | Share |", "|---|---|---|"]
L += [f"| {d*10}-{d*10+10}% | {dec[d]} | {dec[d]/tot:.0%} |" for d in range(10)]
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
