"""Item #11: pre-registered analyses (codebook.md H1-H6 + reliability) on blinded Opus codings.

Inputs (outputs/explain_semantic/, git-ignored): raw/*.jsonl, key.jsonl, coded_A.jsonl, coded_B.jsonl,
coded_A_rerun.jsonl. Gold from the DAIC full_test_split.csv. Writes results.json + tables.md.
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, mannwhitneyu
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "explain_semantic"
GOLD = Path("/media/emre/Backup/english-depression-dataset/full_test_split.csv")
SETTINGS = ["qwen_daiczs", "qwen_daic142", "kimi_daiczs"]
NICE = {"qwen_daiczs": "Qwen DAIC zs", "qwen_daic142": "Qwen DAIC 142", "kimi_daiczs": "Kimi DAIC zs"}


def bh(ps):
    """Benjamini-Hochberg q-values."""
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps)
    q = np.minimum.accumulate((ps[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1.0)
    return out


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def mcnemar(a_correct, b_correct):
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def features(a: dict) -> dict:
    st = [s["stance"] for s in sorted(a["sentence_stance"], key=lambda s: s["i"])]
    v = a["verdict_sentence_index"]
    body = [s for i, s in enumerate(st) if i != v]
    dirs = [s for s in body if s in ("toward_dep", "toward_non")]
    nd, nn = dirs.count("toward_dep"), dirs.count("toward_non")
    return {
        "threshold_rule": a["threshold_rule"],
        "core_symptom_gate": a["core_symptom_gate"],
        "past_resolved": a["temporal_framing"] == "past_resolved",
        "situational_attribution": a["situational_attribution"],
        "protective_counterweight": a["protective_role"] == "counterweight_against_dep",
        "pivot_toward_non": a["contrastive_pivot"] == "toward_non",
        "history_supports_dep": a["clinical_history"] == "cited_supporting_dep",
        "history_discounted": a["clinical_history"] in ("cited_but_discounted", "absence_cited_supporting_non"),
        "pivot_toward_dep": a["contrastive_pivot"] == "toward_dep",
        "hedging2": a["hedging"] == 2,
        "n_phq8_present": len(a["phq8_present"]),
        "core_present": bool({"anhedonia", "depressed_mood"} & set(a["phq8_present"])),
        "n_protective": len(a["protective_factors"]),
        "last_dir": dirs[-1] if dirs else None,
        "majority_dir": "toward_dep" if nd > nn else "toward_non" if nn > nd else None,
    }


TOWARD_NON = ["threshold_rule", "core_symptom_gate", "past_resolved", "situational_attribution",
              "protective_counterweight", "pivot_toward_non"]
TOWARD_DEP = ["history_supports_dep", "pivot_toward_dep"]


def main():
    gold = {r["Participant_ID"]: r for r in csv.DictReader(open(GOLD))}
    key = {k["item_id"]: k for k in jl(OUT / "key.jsonl")}
    A = {r["item_id"]: r["coding"] for r in jl(OUT / "coded_A.jsonl")}
    B = {r["item_id"]: r["coding"] for r in jl(OUT / "coded_B.jsonl")}
    cost = sum(r.get("cost_usd") or 0 for f in ("coded_A.jsonl", "coded_B.jsonl", "coded_A_rerun.jsonl")
               for r in jl(OUT / f) if (OUT / f).exists())
    rows = []
    for s in SETTINGS:
        E = {str(r["subject_id"]): r for r in jl(OUT / "raw" / f"{s}_explain.jsonl")}
        D = {str(r["subject_id"]): r for r in jl(OUT / "raw" / f"{s}_decide.jsonl")}
        for iid, k in key.items():
            if k["setting"] != s:
                continue
            sid = k["subject_id"]; y = int(gold[sid]["PHQ_Binary"])
            pe, pd = int(E[sid]["pred"]), int(D[sid]["pred"])
            ls = D[sid].get("label_logprob_sum")
            r = {"setting": s, "sid": sid, "y": y, "phq": int(gold[sid]["PHQ_Score"]), "pe": pe, "pd": pd,
                 "flip": pe != pd, "group": "break" if pd == y and pe != y else "fix" if pd != y and pe == y else "stable",
                 "dec_margin": abs(ls["Depressed"] - ls["Non-depressed"]) if ls else None}
            r.update(features(A[iid]))
            b = B[iid]; r["implied"] = 1 if b["implied_label"] == "Depressed" else 0
            r["b_conf"], r["b_balance"] = b["confidence"], b["evidence_balance"]
            rows.append(r)
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(OUT / "items.jsonl")}
    empty_b = {(key[i]["setting"], key[i]["subject_id"]) for i, it in items.items() if not it["evidence_sentences"]}
    for r in rows:
        r["b_valid"] = (r["setting"], r["sid"]) not in empty_b
    res = {"n_items": len(rows), "coder_cost_usd": round(cost, 2), "excluded_from_H2": sorted(map(list, empty_b))}

    # H1 borderline
    dist = lambda rs: [abs(r["phq"] - 10) for r in rs]
    h1 = {}
    for name, rs in [("pooled", rows)] + [(s, [r for r in rows if r["setting"] == s]) for s in SETTINGS]:
        f, nf = [r for r in rs if r["flip"]], [r for r in rs if not r["flip"]]
        p = mannwhitneyu(dist(f), dist(nf), alternative="less").pvalue if f else None
        h1[name] = {"n_flip": len(f), "flip_phq": sorted(r["phq"] for r in f),
                    "median_dist_flip": float(np.median(dist(f))) if f else None,
                    "median_dist_nonflip": float(np.median(dist(nf))), "p_less": p}
    for s in ("qwen_daiczs", "qwen_daic142"):
        rs = [r for r in rows if r["setting"] == s]
        f = [r["dec_margin"] for r in rs if r["flip"]]; nf = [r["dec_margin"] for r in rs if not r["flip"]]
        h1[s]["decide_margin_median_flip"] = float(np.median(f)); h1[s]["decide_margin_median_nonflip"] = float(np.median(nf))
        h1[s]["decide_margin_p_less"] = mannwhitneyu(f, nf, alternative="less").pvalue
    res["H1"] = h1

    # H2 reasoning vs verdict
    h2 = {}
    for s in SETTINGS:
        rs = [r for r in rows if r["setting"] == s and r["b_valid"]]
        ci = [r["implied"] == r["y"] for r in rs]; ce = [r["pe"] == r["y"] for r in rs]; cd = [r["pd"] == r["y"] for r in rs]
        incons = [r for r in rs if r["implied"] != r["pe"]]
        h2[s] = {"n": len(rs), "acc_implied": round(np.mean(ci), 3), "acc_explain": round(np.mean(ce), 3),
                 "acc_decide": round(np.mean(cd), 3),
                 "implied_vs_explain_mcnemar": mcnemar(ci, ce), "implied_vs_decide_mcnemar": mcnemar(ci, cd),
                 "implied_ne_pred": len(incons),
                 "implied_ne_pred_by_group": dict(Counter(r["group"] for r in incons)),
                 "implied_eq_decide_in_breaks": sum(1 for r in rs if r["group"] == "break" and r["implied"] == r["pd"]),
                 "n_breaks": sum(1 for r in rs if r["group"] == "break")}
    res["H2"] = h2

    # H3 recency
    h3 = {}
    for s in SETTINGS:
        rs = [r for r in rows if r["setting"] == s and r["last_dir"] and r["majority_dir"]
              and r["last_dir"] != r["majority_dir"]]
        tolab = lambda d: 1 if d == "toward_dep" else 0
        last = sum(1 for r in rs if r["pe"] == tolab(r["last_dir"]))
        h3[s] = {"n_disagreeing_last_vs_majority": len(rs), "pred_follows_last": last, "pred_follows_majority": len(rs) - last,
                 "p_binom": binomtest(last, len(rs), 0.5).pvalue if rs else None,
                 "breaks_in_set": sum(1 for r in rs if r["group"] == "break")}
        al = [r for r in rows if r["setting"] == s and r["last_dir"]]
        h3[s]["pred_eq_last_all"] = f"{sum(1 for r in al if r['pe'] == tolab(r['last_dir']))}/{len(al)}"
    res["H3"] = h3

    # H4 feature-error associations
    tests = []
    for s in SETTINGS + ["pooled"]:
        rs = rows if s == "pooled" else [r for r in rows if r["setting"] == s]
        for feat_list, cls in ((TOWARD_NON, 1), (TOWARD_DEP, 0)):
            sub = [r for r in rs if r["y"] == cls]
            for f in feat_list:
                err = lambda r: r["pe"] != r["y"]
                a = sum(1 for r in sub if r[f] and err(r)); b = sum(1 for r in sub if r[f] and not err(r))
                c = sum(1 for r in sub if not r[f] and err(r)); d = sum(1 for r in sub if not r[f] and not err(r))
                orr, p = fisher_exact([[a, b], [c, d]], alternative="greater")
                tests.append({"setting": s, "feature": f, "error": "FN" if cls else "FP",
                              "err_rate_with": f"{a}/{a+b}", "err_rate_without": f"{c}/{c+d}", "OR": orr, "p": p})
    q = bh([t["p"] for t in tests])
    for t, qq in zip(tests, q):
        t["q"] = qq
    res["H4"] = tests

    # H5 Kimi zs vs Qwen zs on same subjects
    by = defaultdict(dict)
    for r in rows:
        by[r["sid"]][r["setting"]] = r
    h5 = []
    for f in TOWARD_NON + TOWARD_DEP + ["hedging2", "core_present"]:
        k = [bool(by[x]["kimi_daiczs"][f]) for x in by]; qw = [bool(by[x]["qwen_daiczs"][f]) for x in by]
        b, c, p = mcnemar(k, qw)
        h5.append({"feature": f, "kimi": sum(k), "qwen": sum(qw), "kimi_only": b, "qwen_only": c, "p": p})
    for f in ("n_phq8_present", "n_protective"):
        h5.append({"feature": f + "_mean", "kimi": round(np.mean([by[x]["kimi_daiczs"][f] for x in by]), 2),
                   "qwen": round(np.mean([by[x]["qwen_daiczs"][f] for x in by]), 2)})
    q = bh([t["p"] for t in h5 if "p" in t])
    for t, qq in zip([t for t in h5 if "p" in t], q):
        t["q"] = qq
    res["H5"] = h5

    # H6 clinical-history anchoring
    h6 = {}
    for s in SETTINGS:
        g0 = [r for r in rows if r["setting"] == s and r["y"] == 0]
        w = [r for r in g0 if r["history_supports_dep"]]; wo = [r for r in g0 if not r["history_supports_dep"]]
        h6[s] = {"gold0_with_history_dep": len(w),
                 "FP_explain_with": sum(r["pe"] for r in w), "FP_explain_without": f"{sum(r['pe'] for r in wo)}/{len(wo)}",
                 "FP_decide_with": sum(r["pd"] for r in w), "FP_decide_without": f"{sum(r['pd'] for r in wo)}/{len(wo)}",
                 "p_explain": fisher_exact([[sum(r["pe"] for r in w), len(w) - sum(r["pe"] for r in w)],
                                            [sum(r["pe"] for r in wo), len(wo) - sum(r["pe"] for r in wo)]], alternative="greater")[1]}
    res["H6"] = h6

    # Exploratory (deviation, added after the run): H4 is partly circular because an explanation that ends in
    # a wrong Non-depressed call argues against depression by construction. Compare errors with correct calls
    # of the SAME predicted class: FN vs TN among pred = 0, FP vs TP among pred = 1.
    expl = []
    for s in SETTINGS + ["pooled"]:
        rs = rows if s == "pooled" else [r for r in rows if r["setting"] == s]
        for pred, err_y, ok_y, feats in ((0, 1, 0, TOWARD_NON), (1, 0, 1, TOWARD_DEP + ["core_present"])):
            e = [r for r in rs if r["pe"] == pred and r["y"] == err_y]; o = [r for r in rs if r["pe"] == pred and r["y"] == ok_y]
            for f in feats:
                a = sum(bool(r[f]) for r in e); c = sum(bool(r[f]) for r in o)
                expl.append({"setting": s, "pred": pred, "feature": f, "error": f"{a}/{len(e)}", "correct": f"{c}/{len(o)}",
                             "p": fisher_exact([[a, len(e) - a], [c, len(o) - c]])[1]})
    res["exploratory_within_pred"] = expl

    # Group profiles (descriptive)
    prof = {}
    for g in ("break", "fix", "stable"):
        rs = [r for r in rows if r["group"] == g]
        prof[g] = {"n": len(rs), **{f: sum(bool(r[f]) for r in rs) for f in TOWARD_NON + TOWARD_DEP},
                   "cases": [(NICE[r["setting"]], r["sid"], r["phq"], f"{r['pd']}->{r['pe']}") for r in rs] if g != "stable" else None}
    res["profiles"] = prof

    # Reliability (self-agreement)
    if (OUT / "coded_A_rerun.jsonl").exists():
        R = {r["item_id"]: r["coding"] for r in jl(OUT / "coded_A_rerun.jsonl")}
        rel = {}
        for f in ("threshold_rule", "core_symptom_gate", "temporal_framing", "situational_attribution", "protective_role",
                  "clinical_history", "contrastive_pivot", "hedging"):
            a = [str(A[i][f]) for i in R]; b = [str(R[i][f]) for i in R]
            rel[f] = {"agree": f"{sum(x == y for x, y in zip(a, b))}/{len(a)}", "kappa": round(cohen_kappa_score(a, b), 2)}
        res["self_agreement"] = rel

    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    rows_out = OUT / "rows.jsonl"
    rows_out.write_text("\n".join(json.dumps(r) for r in rows))
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
