"""DAIC 5-fold CV (189): citation-position analysis (R2) + 4-class confidence control (R4).

CPU only, existing outputs, no LLM. Inputs: outputs/daic_cv5_pull/{ms135,four135,zero}/responses.jsonl
(pulled from MN5 experiment_runtime/daic-opus-rubric-20261205/daic_cv5). Writes outputs/daic_cv5_pull/CV_CITATIONS_CONFIDENCE.md.
Bootstrap: 5000 resamples over people, seed 0.
"""
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PULL = ROOT / "outputs" / "daic_cv5_pull"
META = Path("/home/emre/Projects/AudioLLM/LLM-Depression/docs/advisor_metadata_package_20260912/02_source_metadata/DAIC-WOZ")
B = 5000
CUT_LO, CUT_HI = 8, 12  # band the 4-class prompt marks as "not confident" in the examples

phq = {}
for f, bcol in (("train_split_Depression_AVEC2017 (1).csv", "PHQ8_Binary"),
                ("dev_split_Depression_AVEC2017.csv", "PHQ8_Binary"),
                ("full_test_split (1).csv", "PHQ_Binary")):
    for r in csv.DictReader(open(META / f)):
        phq[r["Participant_ID"]] = (int(r["PHQ8_Score"]), int(r[bcol]))


def rd(name):
    return [json.loads(l) for l in open(PULL / name / "responses.jsonl")]


def boot(people, stat, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        s = [rng.choice(people) for _ in people]
        v = stat(s)
        if v is not None:
            vals.append(v)
    vals.sort()
    return vals[int(.025 * len(vals))], vals[int(.975 * len(vals)) - 1]


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else None


def fisher_two_sided(a, b, c, d):
    """2x2 [[a,b],[c,d]] two-sided Fisher exact p."""
    n1, n2, m1, n = a + b, c + d, a + c, a + b + c + d
    def p(x):
        return math.comb(n1, x) * math.comb(n2, m1 - x) / math.comb(n, m1)
    p0 = p(a)
    lo, hi = max(0, m1 - n2), min(n1, m1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def auroc(scores_pos, scores_neg):
    if not scores_pos or not scores_neg:
        return None
    w = 0.0
    for s in scores_pos:
        for t in scores_neg:
            w += 1.0 if s > t else 0.5 if s == t else 0.0
    return w / (len(scores_pos) * len(scores_neg))


L = []
P = L.append
P("# DAIC 5-fold CV (189): citations (R2) + 4-class confidence control (R4)\n")
P("Script: experiments/manyshot_qwen_explain/cv_citations_confidence.py. Qwen3.8-27B, 135 shots, fold-k train order. "
  "95% bootstrap CIs over people (5000, seed 0). No LLM, existing outputs only.\n")

# =============================================================== R2 citations
for run in ("ms135", "four135"):
    recs = rd(run)
    n_shots = 135
    cites = []   # (person, position 1..135)
    per_person = []
    for r in recs:
        order = [str(s) for s in r["example_subjects"]]
        assert len(order) == n_shots, len(order)
        c = r.get("cited_examples") or []
        pos = [x["number"] for x in c if 1 <= x["number"] <= n_shots]
        for p in pos:
            cites.append((r["subject_id"], p))
        if pos:
            tgt_score, tgt_lab = phq[r["subject_id"]]
            pool = [phq[s] for s in order]
            cited = [phq[order[p - 1]] for p in pos]
            pred = int(r["pred"])
            per_person.append(dict(
                sid=r["subject_id"],
                first10=mean(1.0 if p <= n_shots * .1 else 0.0 for p in pos),
                same_c=mean(1.0 if l == tgt_lab else 0.0 for _, l in cited),
                same_p=mean(1.0 if l == tgt_lab else 0.0 for _, l in pool),
                d_c=mean(abs(s - tgt_score) for s, _ in cited),
                d_p=mean(abs(s - tgt_score) for s, _ in pool),
                agree=mean(1.0 if l == pred else 0.0 for _, l in cited),
                fold=r["fold"]))
    n_cit = len(cites)
    dec = Counter(min(9, int((p - 1) / n_shots * 10)) for _, p in cites)
    top = Counter(p for _, p in cites).most_common(5)
    first10 = sum(1 for _, p in cites if p <= n_shots * .1) / n_cit
    ppl = list(range(len(per_person)))
    ci_f10 = boot(ppl, lambda s: mean(per_person[i]["first10"] for i in s))
    P(f"\n## R2 citations — {run}\n")
    P(f"- People citing ≥1 example: {len(per_person)}/{len(recs)}; citations: {n_cit}; "
      f"distinct examples cited (position): {len(set(p for _, p in cites))}/{n_shots}")
    P(f"- Citations from the first 10% of the list (positions 1–13): **{first10:.0%}** (random = 10%); "
      f"per-person mean {mean(x['first10'] for x in per_person):.0%} [{ci_f10[0]:.0%}, {ci_f10[1]:.0%}]")
    P("- By list decile: " + " · ".join(f"{dec.get(i, 0) / n_cit:.0%}" for i in range(10)))
    P("- Most-cited positions: " + ", ".join(f"#{p} ({k})" for p, k in top))
    by_fold = {}
    for pp in per_person:
        by_fold.setdefault(pp["fold"], []).append(pp["first10"])
    P("- First-10% share per fold (per-person mean): " +
      ", ".join(f"fold {k}: {mean(v):.0%} (n={len(v)})" for k, v in sorted(by_fold.items(), key=lambda kv: str(kv[0]))))
    d_same = mean(x["same_c"] - x["same_p"] for x in per_person)
    ci_same = boot(ppl, lambda s: mean(per_person[i]["same_c"] - per_person[i]["same_p"] for i in s))
    d_d = mean(x["d_c"] - x["d_p"] for x in per_person)
    ci_d = boot(ppl, lambda s: mean(per_person[i]["d_c"] - per_person[i]["d_p"] for i in s))
    P(f"- Cited example has the person's gold label: {mean(x['same_c'] for x in per_person):.0%} vs whole list "
      f"{mean(x['same_p'] for x in per_person):.0%} → {d_same:+.0%} [{ci_same[0]:+.0%}, {ci_same[1]:+.0%}]")
    P(f"- |PHQ difference| cited vs whole list: {mean(x['d_c'] for x in per_person):.1f} vs "
      f"{mean(x['d_p'] for x in per_person):.1f} → {d_d:+.1f} [{ci_d[0]:+.1f}, {ci_d[1]:+.1f}] PHQ-8 points")
    P(f"- Cited example's label = model's decision: {mean(x['agree'] for x in per_person):.0%}")

P("\nReference (official test 47, 142 shots): 52% from first 10%; cited same label +10% [−5, +26]; |ΔPHQ| −0.9 [−2.3, +0.5].")

# =============================================================== R4 confidence control
four = rd("four135")
ms = {r["subject_id"]: r for r in rd("ms135")}
rows = []
for r in four:
    sc, lab = phq[r["subject_id"]]
    rows.append(dict(sid=r["subject_id"], phq=sc, gold=lab, pred=int(r["pred"]),
                     unsure=(r["confidence"] == "not confident"),
                     band=(CUT_LO <= sc <= CUT_HI),
                     dist=abs(sc - 9.5),
                     margin=abs(float(ms[r["subject_id"]]["label_margin"])),
                     ms_ok=(int(ms[r["subject_id"]]["pred"]) == lab)))
for x in rows:
    x["ok"] = x["pred"] == x["gold"]

P("\n## R4 4-class confidence — control analysis (four135, 189)\n")
P("How the 4-class prompt works: in the 135 examples, people with PHQ-8 8–12 are labelled 'not confident' "
  "(Depressed/Non-depressed by the usual ≥10 cut), everyone else 'confident'. The model then labels the target "
  "with one of the four classes. It never sees the target's PHQ score. So 'not confident' ≈ 'the model thinks this "
  "person is near the cut-off'.\n")


def acc(sub):
    return (mean(1.0 if x["ok"] else 0.0 for x in sub), len(sub))


c = [x for x in rows if not x["unsure"]]
u = [x for x in rows if x["unsure"]]
a, b = sum(x["ok"] for x in c), sum(not x["ok"] for x in c)
cc, d = sum(x["ok"] for x in u), sum(not x["ok"] for x in u)
P("### 1. Headline\n")
P("| Model says | People | Accuracy |")
P("|---|---|---|")
P(f"| confident | {len(c)} | {acc(c)[0]:.2f} |")
P(f"| not confident | {len(u)} | {acc(u)[0]:.2f} |")
ci = boot(list(range(len(rows))), lambda s: (lambda cs, us: (mean(cs) - mean(us)) if cs and us else None)(
    [1.0 if rows[i]["ok"] else 0.0 for i in s if not rows[i]["unsure"]],
    [1.0 if rows[i]["ok"] else 0.0 for i in s if rows[i]["unsure"]]))
P(f"\nDifference {acc(c)[0] - acc(u)[0]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}], Fisher p = {fisher_two_sided(a, b, cc, d):.2g}. "
  f"Errors: {b + d} total, {d} of them ({d / (b + d):.0%}) in the 'not confident' group ({len(u) / len(rows):.0%} of people).\n")

P("### 2. Is it just 'borderline people are hard'? Split by the true PHQ band\n")
P("If 'not confident' only re-discovered the band, accuracy inside the same band should not differ by confidence.\n")
P("| True PHQ-8 | Model says | People | Accuracy |")
P("|---|---|---|---|")
strata = []
for name, cond in (("8–12 (band)", lambda x: x["band"]), ("outside 8–12", lambda x: not x["band"])):
    for lab, uu in (("confident", False), ("not confident", True)):
        s = [x for x in rows if cond(x) and x["unsure"] == uu]
        strata.append((name, lab, s))
        P(f"| {name} | {lab} | {len(s)} | {acc(s)[0]:.2f} |" if s else f"| {name} | {lab} | 0 | – |")
for name in ("8–12 (band)", "outside 8–12"):
    sc = [s for n, l, s in strata if n == name]
    a1, b1 = sum(x["ok"] for x in sc[0]), sum(not x["ok"] for x in sc[0])
    a2, b2 = sum(x["ok"] for x in sc[1]), sum(not x["ok"] for x in sc[1])
    P(f"\n- {name}: confident vs not confident accuracy, Fisher p = {fisher_two_sided(a1, b1, a2, b2):.2g}")

# finer distance bins
P("\n### 3. Finer: distance of true PHQ-8 from the cut (|PHQ − 9.5|)\n")
P("| Distance | People | share flagged not confident | Acc. confident | Acc. not confident |")
P("|---|---|---|---|---|")
for lo, hi, lab in ((0, 2.5, "≤2.5 (PHQ 7–12)"), (2.5, 5.5, "3–5.5 (PHQ 4–6, 13–15)"), (5.5, 99, ">5.5 (PHQ ≤3, ≥16)")):
    s = [x for x in rows if lo < x["dist"] <= hi] if lo > 0 else [x for x in rows if x["dist"] <= hi]
    sc = [x for x in s if not x["unsure"]]
    su = [x for x in s if x["unsure"]]
    f = lambda v: f"{v[0]:.2f} (n={v[1]})" if v[1] else "–"
    P(f"| {lab} | {len(s)} | {len(su) / len(s):.0%} | {f(acc(sc))} | {f(acc(su))} |")

P("\n### 4. Does the flag beat what we could get for free?\n")
oracle_keep = [x for x in rows if not x["band"]]
P(f"- Oracle (needs the true PHQ, not available at screening): drop the 8–12 band → keep {len(oracle_keep)}, "
  f"accuracy {acc(oracle_keep)[0]:.2f}.")
P(f"- Model's own flag: keep 'confident' {len(c)}, accuracy {acc(c)[0]:.2f}.")
# token-probability selector from the plain many-shot run at the same coverage
k = len(c)
ms_sorted = sorted(rows, key=lambda x: -x["margin"])
keep_ms = ms_sorted[:k]
P(f"- Token probability (plain many-shot run, keep the {k} with the largest |log-odds|): accuracy "
  f"{mean(1.0 if x['ms_ok'] else 0.0 for x in keep_ms):.2f}; overall many-shot accuracy "
  f"{mean(1.0 if x['ms_ok'] else 0.0 for x in rows):.2f}.")
err_u = [1.0 if x["unsure"] else 0.0 for x in rows if not x["ok"]]
ok_u = [1.0 if x["unsure"] else 0.0 for x in rows if x["ok"]]
P(f"- AUROC for spotting the model's own errors: 'not confident' flag {auroc(err_u, ok_u):.2f}; "
  f"token |log-odds| (lower = less sure) "
  f"{auroc([-x['margin'] for x in rows if not x['ms_ok']], [-x['margin'] for x in rows if x['ms_ok']]):.2f}.")
P(f"- Flag vs true band: {sum(x['unsure'] and x['band'] for x in rows)}/{sum(x['band'] for x in rows)} band people "
  f"flagged; {sum(x['unsure'] and not x['band'] for x in rows)}/{sum(not x['band'] for x in rows)} non-band people flagged. "
  f"AUROC of flag for band membership "
  f"{auroc([1.0 if x['unsure'] else 0.0 for x in rows if x['band']], [1.0 if x['unsure'] else 0.0 for x in rows if not x['band']]):.2f}.")

out = PULL / "CV_CITATIONS_CONFIDENCE.md"
out.write_text("\n".join(L) + "\n")
print("\n".join(L))
