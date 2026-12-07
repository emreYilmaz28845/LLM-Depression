"""Summarise judge_explanations.py output: per-criterion means, paired tests, and order-robust preferences.

Per subject, each run's score is the mean of the two orders. A subject counts as a win for a run only if both orders
prefer it; disagreeing orders or ties count as tie. p-values: exact sign test on wins, Wilcoxon on per-subject
score differences (two-sided, uncorrected). Prints aggregates only.
Usage: python experiments/papermaxxing/judge_summary.py DIR ... --out OUT.md
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr, wilcoxon

CRITERIA = ("grounding", "clinical_relevance", "specificity", "coherence", "unsupported_claims")
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+", type=Path)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()


def pf(p):
    return "–" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


out = ["# Blind Claude Opus 5.5 judgement of Qwen3.8 explanations (DAIC official test)\n",
       "Judge sees transcript + two anonymous explanations (with the label each argues), never the gold label or shot "
       "count; each pair judged in both orders. Scores 1-5 (unsupported_claims = count, lower is better).\n"]
for d in a.dirs:
    info = json.loads((d / "judge_info.json").read_text())
    ra, rb = info["run_a"].split("=")[0], info["run_b"].split("=")[0]
    by = defaultdict(dict)
    for line in (d / "judgements.jsonl").read_text().splitlines():
        r = json.loads(line)
        by[r["subject_id"]][r["order"]] = r
    subs = sorted(s for s, v in by.items() if len(v) == 2)
    wins = {ra: 0, rb: 0}
    agree = 0
    for s in subs:
        p1, p2 = by[s]["ab"]["preferred"], by[s]["ba"]["preferred"]
        agree += p1 == p2
        if p1 == p2 and p1 in wins:
            wins[p1] += 1
    ties = len(subs) - wins[ra] - wins[rb]
    n = wins[ra] + wins[rb]
    p = binomtest(wins[rb], n, 0.5).pvalue if n else None
    out += [f"## {ra} vs {rb} (n={len(subs)} subjects)\n",
            f"Preferred in both orders: **{rb} {wins[rb]}**, {ra} {wins[ra]}, tie/split {ties}; sign test p {pf(p)}. "
            f"Both orders agreed on {agree}/{len(subs)} subjects.\n",
            f"| Criterion | {ra} | {rb} | diff ({rb} − {ra}) | Wilcoxon p |", "|---|---|---|---|---|"]
    if info.get("show_cited"):
        out.insert(len(out) - 2, "Judge also saw the transcripts + labels of the cited examples.\n")
    for k in CRITERIA:
        va = np.array([np.mean([by[s][o]["scores"][ra][k] for o in ("ab", "ba")]) for s in subs])
        vb = np.array([np.mean([by[s][o]["scores"][rb][k] for o in ("ab", "ba")]) for s in subs])
        wp = float(wilcoxon(va, vb).pvalue) if np.any(vb - va) else None
        out.append(f"| {k} | {va.mean():.2f} | {vb.mean():.2f} | {vb.mean() - va.mean():+.2f} | {pf(wp)} |")
    if info.get("show_cited"):
        resp = {}
        for spec in (info["run_a"], info["run_b"]):
            nm, dd = spec.split("=", 1)
            resp[nm] = {json.loads(x)["subject_id"]: json.loads(x) for x in
                        (Path(dd) / "responses.jsonl").read_text().splitlines() if x.strip()}
        for nm in (ra, rb):
            vals, pos = [], []
            for s in subs:
                cs = resp[nm][s].get("cited_examples") or []
                if not cs:
                    continue
                v = np.mean([by[s][o]["scores"][nm]["citation_validity"] for o in ("ab", "ba")])
                vals.append(v)
                pos.append(np.mean([c["number"] for c in cs]))
            if vals:
                rho, rp = spearmanr(pos, vals) if len(set(pos)) > 1 else (float("nan"), None)
                hist = np.histogram(vals, bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5])[0].tolist()
                out.append(f"\nCitation validity ({nm}, {len(vals)} answers that cite): mean {np.mean(vals):.2f}, "
                           f"share <= 2 (not really similar) {np.mean(np.array(vals) <= 2):.0%}, distribution 1-5 {hist}; "
                           f"Spearman with mean cited list position {rho:+.2f} (p {pf(rp)}).")
    out.append("")
a.out.write_text("\n".join(out) + "\n")
print("\n".join(out))
