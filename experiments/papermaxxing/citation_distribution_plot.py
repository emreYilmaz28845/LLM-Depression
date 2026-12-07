"""Plot citation distribution (Qwen3.8 142-shot, DAIC test 47): citations by prompt position + per-example counts.
Prints a uniformity test and per-position counts aggregate. No subject ids in output."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import chisquare, kstest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path("/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/full_daic")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/papermaxxing/citation_distribution.png")
order = json.loads((RUN / "run_info.json").read_text())["example_subjects"]
pos = {s: i for i, s in enumerate(order)}; N = len(order)
cites = []
for l in (RUN / "responses.jsonl").read_text().splitlines():
    if l.strip():
        r = json.loads(l)
        cites += list(dict.fromkeys(x["subject_id"] for x in (r.get("cited_examples") or []) if x.get("subject_id") in pos))
p = np.array([pos[s] for s in cites]); T = len(p)
cnt = Counter(cites)
edges = np.arange(0, N + 10, 10); edges[-1] = N
h, _ = np.histogram(p, bins=edges)
exp = T * np.diff(edges) / N
print("bins", list(h), "chi2 p=%.2g" % chisquare(h, exp).pvalue, "KS vs uniform p=%.2g" % kstest((p + 0.5) / N, "uniform").pvalue)
print("mean pos %.1f median %.1f skew-ish: share first 20 = %.0f%%" % (p.mean() + 1, np.median(p) + 1, 100 * (p < 20).mean()))

INK, BODY, ACC, LINE, BG = "#16233A", "#465264", "#A8481C", "#CFC8B8", "#F7F5EF"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": LINE, "axes.labelcolor": BODY,
                     "xtick.color": BODY, "ytick.color": BODY, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(16, 5.6), dpi=200, facecolor=BG, gridspec_kw={"wspace": 0.28})
for a in ax: a.set_facecolor(BG); a.grid(axis="y", color=LINE, lw=0.8); a.set_axisbelow(True)
a = ax[0]
a.bar(edges[:-1], h, width=np.diff(edges) - 1.2, align="edge", color=ACC)
a.plot([0, N], [exp[0], exp[0]], color=INK, lw=2, ls="--")
a.text(N - 1, exp[0] + 1.2, "if picked at random: %.1f" % exp[0], ha="right", color=INK, fontsize=14)
a.set_xlabel("Position of the example in the prompt (1 = first)"); a.set_ylabel("Citations")
a.set_xticks([0, 20, 40, 60, 80, 100, 120, 142]); a.set_xticklabels(["1", "21", "41", "61", "81", "101", "121", "142"])
a.set_title("Where cited examples sit in the prompt (bins of 10)", color=INK, loc="left", fontsize=17, fontweight="bold")
a = ax[1]
c = sorted(cnt.values(), reverse=True) + [0] * (N - len(cnt))
a.bar(np.arange(1, N + 1), c, width=0.8, color=ACC)
a.set_xlabel("Examples, most cited first (110 of 142 never cited)"); a.set_ylabel("Times cited")
a.set_xlim(0, N + 1)
a.set_title("How often each example is cited", color=INK, loc="left", fontsize=17, fontweight="bold")
fig.savefig(OUT, facecolor=BG, bbox_inches="tight")
print(OUT)
