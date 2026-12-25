#!/usr/bin/env python3
"""Todo #44 analysis: Turkish direct PHQ-8 total score vs item-by-item PHQ-8 sum.

Compares Qwen3.8-27B zero-shot (`zeroshot_phq8_total`) and 5-fold many-shot
(`manyshot_phq8_total`, seeds 0-2) against item-by-item PHQ-8 (`zeroshot_phq8`
and `manyshot_phq8`, seeds 0-2) on the canonical Turkish 5-fold dataset
(n=120 subjects, leakage-safe by subject_id via `fold_assignments.csv`).

Ground-truth note:
- Turkish ground-truth labels come from the Beck Depression Inventory (BDI),
  NOT PHQ-8. The canonical Turkish manifest (`turkish_manifest.jsonl`, sha256
  `a0daf665...`) uses `BDI >= 17` (83 Depressed / 37 Non-depressed), matching
  all prior Turkish PHQ-8 item-by-item runs (`tr_03`, `manyshot_phq8`).
- The model is prompted for a PHQ-8 total score (0-24) with fixed label rule
  `phq8_total >= 10` (no threshold tuning), mirroring the English ablation.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

OUT_ROOT = Path("/home/emre/Projects/AudioLLM/LLM-Depression/outputs/manyshot_phq8_total_turkish_20261224")
FOLDS_CSV = Path("/home/emre/Projects/AudioLLM/LLM-Depression/outputs/text_embedding_replication/study/fold_assignments.csv")


def load_folds(path: Path) -> dict[str, int]:
    folds: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "turkish" and r["role"] == "test":
                folds[str(r["subject_id"])] = int(r["fold"])
    assert len(folds) == 120, f"Expected 120 Turkish fold test subjects, got {len(folds)}"
    return folds


def load_responses(path: Path) -> dict[str, dict[str, Any]]:
    recs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        recs[str(r["subject_id"])] = r
    assert len(recs) == 120, f"Expected 120 records in {path}, got {len(recs)}"
    return recs


def strict_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fn = fp = tn = inv = 0
    for r in records:
        y = int(r["label"])
        p = r["pred"]
        if p is None:
            inv += 1
            if y == 1:
                fn += 1
            else:
                fp += 1
        elif y == 1 and p == 1:
            tp += 1
        elif y == 1 and p == 0:
            fn += 1
        elif y == 0 and p == 1:
            fp += 1
        else:
            tn += 1

    def f1(t: int, f_p: int, f_n: int) -> float:
        d = 2 * t + f_p + f_n
        return (2 * t / d) if d else 0.0

    pos_f1 = f1(tp, fp, fn)
    neg_f1 = f1(tn, fn, fp)
    macro_f1 = (pos_f1 + neg_f1) / 2.0
    rec_pos = tp / (tp + fn) if (tp + fn) else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) else 0.0
    uar = (rec_pos + rec_neg) / 2.0
    return {
        "n": len(records),
        "invalid": inv,
        "macro_f1": round(macro_f1, 4),
        "positive_f1": round(pos_f1, 4),
        "uar": round(uar, 4),
        "predicted_positive": tp + fp - (inv if False else 0),
        "raw_pred_pos": sum(1 for r in records if r["pred"] == 1),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def fold_mean_metrics(recs_by_sid: dict[str, dict[str, Any]], folds: dict[str, int]) -> dict[str, Any]:
    by_fold: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for sid, r in recs_by_sid.items():
        by_fold[folds[sid]].append(r)
    per_fold = {str(k): strict_metrics(by_fold[k]) for k in sorted(by_fold)}
    return {
        "macro_f1": round(float(np.mean([v["macro_f1"] for v in per_fold.values()])), 4),
        "positive_f1": round(float(np.mean([v["positive_f1"] for v in per_fold.values()])), 4),
        "uar": round(float(np.mean([v["uar"] for v in per_fold.values()])), 4),
        "per_fold": per_fold,
    }


def auroc(y: list[int], s: list[float]) -> float:
    pos = [si for yi, si in zip(y, s) if yi == 1]
    neg = [si for yi, si in zip(y, s) if yi == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def rankdata(a: list[float]) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    order = np.argsort(arr)
    ranks = np.empty_like(arr)
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(x: list[float], y: list[float]) -> float:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    xa -= xa.mean()
    ya -= ya.mean()
    denom = float(np.sqrt((xa * xa).sum() * (ya * ya).sum()))
    return float((xa * ya).sum() / denom) if denom else 0.0


def spearman_rho(x: list[float], y: list[float]) -> float:
    return pearson_r(rankdata(x).tolist(), rankdata(y).tolist())


def score_diagnostics(recs_by_sid: dict[str, dict[str, Any]], folds: dict[str, int]) -> dict[str, Any]:
    sids = sorted(recs_by_sid)
    valid = [recs_by_sid[s] for s in sids if recs_by_sid[s].get("phq8_total") is not None]
    totals = [int(r["phq8_total"]) for r in valid]
    bdis = [float(r["score"]) for r in valid]
    labels = [int(r["label"]) for r in valid]
    labels_21 = [int(b >= 21.0) for b in bdis]

    even_cnt = sum(t % 2 == 0 for t in totals)
    in_6_11 = sum(6 <= t <= 11 for t in totals)
    in_8_9 = sum(t in (8, 9) for t in totals)

    # Reject band [8, 9]: exclude subjects with phq8_total in {8, 9}
    decided = [recs_by_sid[s] for s in sids if recs_by_sid[s].get("phq8_total") not in (8, 9)]
    band_m = strict_metrics(decided) if decided else None

    # Oracle threshold scan on phq8_total (diagnostic only — not headline!)
    best_t, best_f1 = None, -1.0
    for thr in range(0, 25):
        tmp = [{**recs_by_sid[s], "pred": (int(recs_by_sid[s]["phq8_total"] >= thr)
                                           if recs_by_sid[s].get("phq8_total") is not None else None)}
               for s in sids]
        f1_val = strict_metrics(tmp)["macro_f1"]
        if f1_val > best_f1:
            best_f1, best_t = f1_val, thr

    return {
        "n_valid_score": len(valid),
        "auroc_bdi17": round(auroc(labels, totals), 4),
        "auroc_bdi21_aux": round(auroc(labels_21, totals), 4),
        "spearman_bdi": round(spearman_rho(totals, bdis), 4),
        "pearson_bdi": round(pearson_r(totals, bdis), 4),
        "mean_total": round(float(np.mean(totals)), 2),
        "sd_total": round(float(np.std(totals, ddof=1)), 2),
        "median_total": round(float(np.median(totals)), 2),
        "min_total": min(totals),
        "max_total": max(totals),
        "n_distinct": len(set(totals)),
        "distinct_values": sorted(set(totals)),
        "even_count": even_cnt,
        "even_pct": round(100.0 * even_cnt / len(totals), 1),
        "in_6_11": in_6_11,
        "in_8_9": in_8_9,
        "band_8_9_coverage": f"{len(decided)}/120",
        "band_8_9_pooled_macro_f1": band_m["macro_f1"] if band_m else None,
        "band_8_9_pooled_pos_f1": band_m["positive_f1"] if band_m else None,
        "oracle_thr_diagnostic": {"threshold": best_t, "pooled_macro_f1": best_f1},
    }


def majority_vote(seed_runs: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    sids = sorted(seed_runs[0])
    out = {}
    for s in sids:
        preds = [r[s]["pred"] for r in seed_runs]
        c = Counter(p for p in preds if p is not None)
        if not c:
            mv = None
        else:
            top = c.most_common()
            mv = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None
        tots = [r[s]["phq8_total"] for r in seed_runs if r[s].get("phq8_total") is not None]
        out[s] = {
            "subject_id": s,
            "label": seed_runs[0][s]["label"],
            "score": seed_runs[0][s]["score"],
            "pred": mv,
            "phq8_total": float(np.mean(tots)) if tots else None,
        }
    return out


def paired_bootstrap_macro_f1(
    run_a: dict[str, dict[str, Any]],
    run_b: dict[str, dict[str, Any]],
    folds: dict[str, int],
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap of (run_a - run_b) Macro-F1 (pooled and fold-mean)."""
    sids = sorted(run_a)
    rng = np.random.default_rng(seed)
    n = len(sids)
    a_list = [run_a[s] for s in sids]
    b_list = [run_b[s] for s in sids]
    point_pooled = strict_metrics(a_list)["macro_f1"] - strict_metrics(b_list)["macro_f1"]
    point_fm = fold_mean_metrics(run_a, folds)["macro_f1"] - fold_mean_metrics(run_b, folds)["macro_f1"]

    diffs_pooled = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sa = [a_list[j] for j in idx]
        sb = [b_list[j] for j in idx]
        diffs_pooled[i] = strict_metrics(sa)["macro_f1"] - strict_metrics(sb)["macro_f1"]
    lo, hi = np.percentile(diffs_pooled, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs_pooled <= 0.0), np.mean(diffs_pooled >= 0.0)))
    return {
        "delta_pooled_macro_f1": round(point_pooled, 4),
        "ci95_pooled": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided_pooled": round(min(p_two, 1.0), 4),
        "delta_fold_mean_macro_f1": round(point_fm, 4),
    }


def seed_stability(seed_runs: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    sids = sorted(seed_runs[0])
    k = len(seed_runs)
    unanimous = sum(len({r[s]["pred"] for r in seed_runs}) == 1 for s in sids)
    pair_agrees = []
    for i in range(k):
        for j in range(i + 1, k):
            pair_agrees.append(sum(seed_runs[i][s]["pred"] == seed_runs[j][s]["pred"] for s in sids) / len(sids))
    return {
        "k_seeds": k,
        "unanimous": unanimous,
        "n_subjects": len(sids),
        "flip_rate_pct": round(100.0 * (len(sids) - unanimous) / len(sids), 1),
        "mean_pairwise_agreement_pct": round(100.0 * float(np.mean(pair_agrees)), 1),
    }


def summarize_run(recs: dict[str, dict[str, Any]], folds: dict[str, int]) -> dict[str, Any]:
    pooled = strict_metrics([recs[s] for s in sorted(recs)])
    fm = fold_mean_metrics(recs, folds)
    diag = score_diagnostics(recs, folds)
    return {"pooled": pooled, "fold_mean": {k: v for k, v in fm.items() if k != "per_fold"}, "diag": diag}


def main() -> None:
    folds = load_folds(FOLDS_CSV)

    # Load all runs
    zs_item = load_responses(OUT_ROOT / "baselines_item_phq8/zeroshot_phq8/responses.jsonl")
    zs_direct = load_responses(OUT_ROOT / "zeroshot_phq8_total/responses.jsonl")
    ms_item = [load_responses(OUT_ROOT / f"baselines_item_phq8/manyshot_phq8/seed_{i}/responses.jsonl") for i in range(3)]
    ms_direct = [load_responses(OUT_ROOT / f"manyshot_phq8_total/seed_{i}/responses.jsonl") for i in range(3)]

    mv_item = majority_vote(ms_item)
    mv_direct = majority_vote(ms_direct)

    res: dict[str, Any] = {
        "dataset": "turkish",
        "n_subjects": 120,
        "ground_truth_note": (
            "Turkish ground-truth label is BDI (Beck Depression Inventory), canonical threshold BDI >= 17 "
            "(83 Depressed / 37 Non-depressed). Auxiliary BDI >= 21 AUROC is also reported; BDI >= 21 has "
            f"{sum(r['score'] >= 21.0 for r in zs_direct.values())} Depressed / "
            f"{sum(r['score'] < 21.0 for r in zs_direct.values())} Non-depressed."
        ),
        "runs": {
            "zeroshot_phq8_item": summarize_run(zs_item, folds),
            "zeroshot_phq8_total_direct": summarize_run(zs_direct, folds),
            "manyshot_phq8_item": {
                f"seed_{i}": summarize_run(ms_item[i], folds) for i in range(3)
            },
            "manyshot_phq8_total_direct": {
                f"seed_{i}": summarize_run(ms_direct[i], folds) for i in range(3)
            },
        },
        "k3_aggregates": {},
        "stability": {
            "manyshot_phq8_item_k3": seed_stability(ms_item),
            "manyshot_phq8_total_direct_k3": seed_stability(ms_direct),
        },
        "paired_bootstrap_b5000": {
            "zs_direct_vs_zs_item": paired_bootstrap_macro_f1(zs_direct, zs_item, folds),
            "ms_direct_vs_ms_item_seed0": paired_bootstrap_macro_f1(ms_direct[0], ms_item[0], folds),
            "ms_direct_vs_ms_item_seed1": paired_bootstrap_macro_f1(ms_direct[1], ms_item[1], folds),
            "ms_direct_vs_ms_item_seed2": paired_bootstrap_macro_f1(ms_direct[2], ms_item[2], folds),
            "ms_direct_mv_vs_ms_item_mv": paired_bootstrap_macro_f1(mv_direct, mv_item, folds),
            "ms_direct_mv_vs_zs_direct": paired_bootstrap_macro_f1(mv_direct, zs_direct, folds),
            "ms_direct_mv_vs_zs_item": paired_bootstrap_macro_f1(mv_direct, zs_item, folds),
        },
    }

    for name, runs, mv in [
        ("manyshot_phq8_item", ms_item, mv_item),
        ("manyshot_phq8_total_direct", ms_direct, mv_direct),
    ]:
        sums = [summarize_run(r, folds) for r in runs]
        res["k3_aggregates"][name] = {
            "fold_mean_macro_f1_mean": round(float(np.mean([s["fold_mean"]["macro_f1"] for s in sums])), 4),
            "fold_mean_macro_f1_sd": round(float(np.std([s["fold_mean"]["macro_f1"] for s in sums], ddof=1)), 4),
            "fold_mean_pos_f1_mean": round(float(np.mean([s["fold_mean"]["positive_f1"] for s in sums])), 4),
            "fold_mean_uar_mean": round(float(np.mean([s["fold_mean"]["uar"] for s in sums])), 4),
            "pooled_macro_f1_mean": round(float(np.mean([s["pooled"]["macro_f1"] for s in sums])), 4),
            "auroc_bdi17_mean": round(float(np.mean([s["diag"]["auroc_bdi17"] for s in sums])), 4),
            "auroc_bdi21_aux_mean": round(float(np.mean([s["diag"]["auroc_bdi21_aux"] for s in sums])), 4),
            "spearman_bdi_mean": round(float(np.mean([s["diag"]["spearman_bdi"] for s in sums])), 4),
            "pearson_bdi_mean": round(float(np.mean([s["diag"]["pearson_bdi"] for s in sums])), 4),
            "majvote_fold_mean": {k: v for k, v in fold_mean_metrics(mv, folds).items() if k != "per_fold"},
            "majvote_pooled": strict_metrics([mv[s] for s in sorted(mv)]),
        }

    # Check even-number collapse across all 4 direct runs (4 x 120 = 480)
    all_direct_totals = [int(r["phq8_total"]) for run in ([zs_direct] + ms_direct) for r in run.values()]
    res["direct_all4_even_pct"] = round(100.0 * sum(t % 2 == 0 for t in all_direct_totals) / len(all_direct_totals), 1)
    res["direct_all4_value_counts"] = dict(sorted(Counter(all_direct_totals).items()))

    (OUT_ROOT / "analysis_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
