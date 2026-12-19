"""Todo #34: Shot-order permutation citation stability & shared K=5 baseline evaluation.

Read-only local CPU analysis over K shot-order runs (--shot-seed 0..K-1) produced by
experiments/manyshot_qwen_explain/run_qwen_manyshot_explain.py (flags only, no model calls).

Supports both:
  - DAIC official test (n=47, 142 train+dev shots; example order in run_info.json)
  - Turkish 5-fold CV (n=120, fold_assignments.csv; per-record example_subjects & fold)

Computes:
  1. Shared K-order baseline metrics (per-seed headline/binary_strict_*, mean +/- SD,
     subject-level majority vote, label flip rate, Fleiss' kappa, stratified bootstrap 95% CIs).
  2. Citation stability across all C(K, 2) order pairs (per-target Jaccard, >=1 overlap,
     Spearman rho by example vs by prompt slot, first-10% slot share) and consensus-cited
     example sets at >=2/K and >=3/K thresholds.
  3. External semantic similarity validation (generalizing experiments/papermaxxing/citation_cosine.py):
     TF-IDF cosine (English stopwords for DAIC, no English stopwords for Turkish) and frozen
     Qwen3.8-27B embedding cosine, comparing consensus-cited vs seed-0-cited vs single-order-only
     citations, plus continuous citation-count correlation with cosine similarity.
  4. Exports consensus_citations.json for blind pairwise judging (judge_consensus_citations.py).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------------------- loading


def _infer_seed(run_dir: Path, run_info: dict[str, Any]) -> int:
    if "shot_seed" in run_info and run_info["shot_seed"] is not None:
        return int(run_info["shot_seed"])
    m = re.search(r"seed[_-]?(\d+)", run_dir.name)
    if m:
        return int(m.group(1))
    return 0


def load_run(run_dir: Path, dataset: str) -> dict[str, Any]:
    """Load one many-shot run directory (responses*.jsonl + run_info*.json)."""
    run_dir = Path(run_dir)
    info_paths = sorted(run_dir.glob("run_info*.json"))
    run_info: dict[str, Any] = json.loads(info_paths[0].read_text()) if info_paths else {}
    resp_paths = sorted(run_dir.glob("responses*.jsonl"))
    if not resp_paths:
        raise FileNotFoundError(f"No responses*.jsonl found in {run_dir}")

    records: dict[str, dict[str, Any]] = {}
    global_order = run_info.get("example_subjects")
    for path in resp_paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r["subject_id"])
            if sid in records:
                raise ValueError(f"Duplicate subject {sid} in {run_dir}")
            order = [str(x) for x in (r.get("example_subjects") or global_order or [])]
            if not order:
                raise ValueError(f"Missing example_subjects for {sid} in {run_dir}")
            order_set = set(order)
            raw_cited = [
                str(c["subject_id"])
                for c in (r.get("cited_examples") or [])
                if c.get("subject_id") is not None and str(c["subject_id"]) in order_set
            ]
            cited = list(dict.fromkeys(raw_cited))
            label = int(r["label"])
            pred = r.get("pred")
            strict_pred = int(pred) if pred in (0, 1) else 1 - label
            phq8_items = r.get("phq8_items")
            if isinstance(phq8_items, list) and len(phq8_items) == 8 and all(isinstance(v, (int, float)) for v in phq8_items):
                phq8_total: int | None = int(sum(phq8_items))
            elif r.get("phq8_total") is not None:
                phq8_total = int(r["phq8_total"])
            elif r.get("phq8_sum") is not None:
                phq8_total = int(r["phq8_sum"])
            else:
                phq8_total = None
            records[sid] = {
                "subject_id": sid,
                "label": label,
                "pred": int(pred) if pred in (0, 1) else None,
                "strict_pred": strict_pred,
                "fold": int(r["fold"]) if r.get("fold") is not None else None,
                "label_margin": float(r["label_margin"]) if r.get("label_margin") is not None else None,
                "phq8_total": phq8_total,
                "example_subjects": order,
                "cited_ids": cited,
                "explanation": r.get("explanation") or "",
            }

    return {
        "dir": str(run_dir),
        "dataset": dataset,
        "shot_seed": _infer_seed(run_dir, run_info),
        "manifest_sha256": run_info.get("manifest_sha256"),
        "folds_sha256": run_info.get("folds_sha256"),
        "records": records,
    }


def load_zeroshot_run(run_dir: Path) -> dict[str, Any]:
    """Load a zero-shot reference run directory (no example_subjects required)."""
    run_dir = Path(run_dir)
    resp_paths = sorted(run_dir.glob("responses*.jsonl"))
    if not resp_paths:
        raise FileNotFoundError(f"No responses*.jsonl found in {run_dir}")
    records: dict[str, dict[str, Any]] = {}
    for path in resp_paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r["subject_id"])
            if sid in records:
                raise ValueError(f"Duplicate subject {sid} in {run_dir}")
            label = int(r["label"])
            pred = r.get("pred")
            strict_pred = int(pred) if pred in (0, 1) else 1 - label
            records[sid] = {
                "subject_id": sid,
                "label": label,
                "pred": int(pred) if pred in (0, 1) else None,
                "strict_pred": strict_pred,
                "fold": int(r["fold"]) if r.get("fold") is not None else None,
            }
    return {"dir": str(run_dir), "records": records}


def load_k_runs(run_dirs: list[Path], dataset: str) -> list[dict[str, Any]]:
    """Load K >= 2 shot-order runs and validate identical subjects, labels, folds, and shot sets."""
    if len(run_dirs) < 2:
        raise ValueError("Need at least 2 run directories to compare shot orders.")
    runs = [load_run(Path(d), dataset) for d in run_dirs]
    runs.sort(key=lambda r: r["shot_seed"])

    ref = runs[0]["records"]
    ref_ids = sorted(ref)
    for run in runs[1:]:
        recs = run["records"]
        if sorted(recs) != ref_ids:
            raise ValueError(f"Subject set mismatch in {run['dir']}")
        for sid in ref_ids:
            if recs[sid]["label"] != ref[sid]["label"]:
                raise ValueError(f"Gold label mismatch for {sid} in {run['dir']}")
            if recs[sid]["fold"] != ref[sid]["fold"]:
                raise ValueError(f"Fold mismatch for {sid} in {run['dir']}")
            if sorted(recs[sid]["example_subjects"]) != sorted(ref[sid]["example_subjects"]):
                raise ValueError(f"Shot set mismatch for {sid} in {run['dir']} (only order may differ)")
    return runs


# --------------------------------------------------------------------------- metrics & bootstrap


def binary_strict_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Canonical binary_strict metrics (Macro-F1, Positive-F1, UAR)."""
    tp = int(((p == 1) & (y == 1)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    rec_p = tp / (tp + fn) if (tp + fn) else 0.0
    rec_n = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "macro_f1": round((f1p + f1n) / 2, 4),
        "positive_f1": round(f1p, 4),
        "uar": round((rec_p + rec_n) / 2, 4),
    }


def _metrics_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Vectorized (..., n) -> (..., 3) [macro_f1, positive_f1, uar]."""
    tp = ((p == 1) & (y == 1)).sum(-1)
    fn = ((p == 0) & (y == 1)).sum(-1)
    fp = ((p == 1) & (y == 0)).sum(-1)
    tn = ((p == 0) & (y == 0)).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1p = np.nan_to_num(2 * tp / (2 * tp + fp + fn))
        f1n = np.nan_to_num(2 * tn / (2 * tn + fn + fp))
        uar = (np.nan_to_num(tp / (tp + fn)) + np.nan_to_num(tn / (tn + fp))) / 2
    return np.stack([(f1p + f1n) / 2, f1p, uar], -1)


def fold_mean_strict_metrics(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    per_fold = {}
    for f in sorted(set(int(x) for x in folds)):
        mask = folds == f
        per_fold[str(f)] = binary_strict_metrics(y[mask], p[mask])
    keys = ("macro_f1", "positive_f1", "uar")
    return {
        "n_folds": len(per_fold),
        **{f"fold_mean_{k}": round(sum(m[k] for m in per_fold.values()) / len(per_fold), 4) for k in keys},
        "per_fold": per_fold,
    }


def _stratified_boot_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, (n_boot, len(pos))), rng.choice(neg, (n_boot, len(neg)))], axis=1)


def paired_bootstrap_diff(
    y: np.ndarray,
    p_method: np.ndarray,
    p_ref: np.ndarray,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired stratified bootstrap 95% CI of (method - ref) for Accuracy Guard checks."""
    idx = _stratified_boot_indices(y, n_boot, seed)
    yb = y[idx]
    bm = _metrics_vec(yb, p_method[idx])
    br = _metrics_vec(yb, p_ref[idx])
    pt_m = _metrics_vec(y, p_method)
    pt_r = _metrics_vec(y, p_ref)
    out = {}
    for k, name in enumerate(("macro_f1", "positive_f1", "uar")):
        diff = bm[:, k] - br[:, k]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p_two = float(min(1.0, 2.0 * min(np.mean(diff <= 0), np.mean(diff >= 0))))
        out[name] = {
            "point_diff": round(float(pt_m[k] - pt_r[k]), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_value": round(p_two, 4),
            "strictly_below_zero": bool(hi < 0),
            "excludes_zero": bool(lo > 0 or hi < 0),
        }
    return out


def fleiss_kappa_binary(pred_matrix: np.ndarray) -> float:
    """Fleiss' kappa for N subjects x K binary raters (0/1)."""
    n, k = pred_matrix.shape
    if k < 2 or n == 0:
        return float("nan")
    n1 = pred_matrix.sum(axis=1)
    n0 = k - n1
    p_i = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (k * (k - 1))
    p_bar = float(p_i.mean())
    p1 = float(n1.sum()) / (n * k)
    p0 = 1.0 - p1
    pe = p1 * p1 + p0 * p0
    if math.isclose(1.0 - pe, 0.0):
        return 1.0 if math.isclose(p_bar, 1.0) else 0.0
    return (p_bar - pe) / (1.0 - pe)


def compute_k5_baseline_metrics(
    runs: list[dict[str, Any]],
    dataset: str,
    n_boot: int = 5000,
    boot_seed: int = 0,
) -> dict[str, Any]:
    """Compute per-seed strict metrics, K-order mean +/- SD, majority vote, flip rate, and CIs."""
    sids = sorted(runs[0]["records"], key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    y = np.array([runs[0]["records"][s]["label"] for s in sids], dtype=int)
    has_folds = all(runs[0]["records"][s]["fold"] is not None for s in sids)
    folds = np.array([runs[0]["records"][s]["fold"] for s in sids], dtype=int) if has_folds else None

    per_seed = []
    pred_rows = []
    for run in runs:
        recs = run["records"]
        p = np.array([recs[s]["strict_pred"] for s in sids], dtype=int)
        inv = sum(recs[s]["pred"] is None for s in sids)
        pooled = binary_strict_metrics(y, p)
        entry: dict[str, Any] = {
            "shot_seed": run["shot_seed"],
            "dir": run["dir"],
            "invalid": inv,
            "pooled": pooled,
        }
        if has_folds and folds is not None:
            fm = fold_mean_strict_metrics(y, p, folds)
            entry["fold_mean"] = {
                "macro_f1": fm["fold_mean_macro_f1"],
                "positive_f1": fm["fold_mean_positive_f1"],
                "uar": fm["fold_mean_uar"],
            }
            entry["per_fold"] = fm["per_fold"]
        per_seed.append(entry)
        pred_rows.append(p)

    P = np.stack(pred_rows, axis=1)  # (N, K)
    k_runs = P.shape[1]

    # Subject-level majority vote (if K is even and tied, break by mean label_margin if available, else 1-y strict)
    maj = np.zeros(len(sids), dtype=int)
    n_ties = 0
    for i, sid in enumerate(sids):
        votes = int(P[i].sum())
        if votes * 2 > k_runs:
            maj[i] = 1
        elif votes * 2 < k_runs:
            maj[i] = 0
        else:
            n_ties += 1
            margins = [r["records"][sid]["label_margin"] for r in runs if r["records"][sid]["label_margin"] is not None]
            if margins:
                maj[i] = int(sum(margins) > 0)
            else:
                maj[i] = 1 - int(y[i])

    # Decision stability across K orders
    unanimous = (P.sum(axis=1) == 0) | (P.sum(axis=1) == k_runs)
    n_flipped = int((~unanimous).sum())
    pair_agrees = [
        float((P[:, i] == P[:, j]).mean())
        for i, j in itertools.combinations(range(k_runs), 2)
    ]

    # Mean +/- SD across K seeds
    primary_key = "fold_mean" if has_folds else "pooled"
    summary_stats = {}
    for view in (("fold_mean", "pooled") if has_folds else ("pooled",)):
        summary_stats[view] = {}
        for m in ("macro_f1", "positive_f1", "uar"):
            vals = [e[view][m] for e in per_seed]
            summary_stats[view][m] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }

    # Bootstrap 95% CIs (pooled) for majority vote and seed-mean
    idx = _stratified_boot_indices(y, n_boot, boot_seed)
    yb = y[idx]
    boot_maj = _metrics_vec(yb, maj[idx])
    boot_seeds = np.stack([_metrics_vec(yb, P[:, j][idx]) for j in range(k_runs)], axis=0)  # (K, B, 3)
    boot_mean_seeds = boot_seeds.mean(axis=0)  # (B, 3)

    maj_pooled = binary_strict_metrics(y, maj)
    maj_entry: dict[str, Any] = {"pooled": maj_pooled, "n_ties": n_ties, "pooled_ci95": {}}
    mean_ci95: dict[str, list[float]] = {}
    for k_idx, m in enumerate(("macro_f1", "positive_f1", "uar")):
        lo, hi = np.percentile(boot_maj[:, k_idx], [2.5, 97.5])
        maj_entry["pooled_ci95"][m] = [round(float(lo), 4), round(float(hi), 4)]
        mlo, mhi = np.percentile(boot_mean_seeds[:, k_idx], [2.5, 97.5])
        mean_ci95[m] = [round(float(mlo), 4), round(float(mhi), 4)]
    if has_folds and folds is not None:
        fm = fold_mean_strict_metrics(y, maj, folds)
        maj_entry["fold_mean"] = {
            "macro_f1": fm["fold_mean_macro_f1"],
            "positive_f1": fm["fold_mean_positive_f1"],
            "uar": fm["fold_mean_uar"],
        }

    return {
        "dataset": dataset,
        "n_subjects": len(sids),
        "n_positive": int(y.sum()),
        "k_orders": k_runs,
        "seeds": [r["shot_seed"] for r in runs],
        "primary_aggregation": primary_key,
        "per_seed": per_seed,
        "k_order_mean": summary_stats,
        "k_order_pooled_mean_ci95": mean_ci95,
        "majority_vote": maj_entry,
        "decision_stability": {
            "n_unanimous": int(unanimous.sum()),
            "n_flipped": n_flipped,
            "flip_rate": round(n_flipped / len(sids), 4),
            "pairwise_agreement_mean": round(float(np.mean(pair_agrees)), 4),
            "pairwise_agreement_min": round(float(np.min(pair_agrees)), 4),
            "fleiss_kappa": round(float(fleiss_kappa_binary(P)), 4),
        },
        "bootstrap": {"n_boot": n_boot, "seed": boot_seed, "stratified_by_gold_class": True},
    }


def compute_vs_zeroshot(
    runs: list[dict[str, Any]],
    zs_run: dict[str, Any],
    n_boot: int = 5000,
    boot_seed: int = 0,
) -> dict[str, Any]:
    """Compare each shot-order seed and majority vote against a 0-shot reference (paired bootstrap)."""
    sids = sorted(runs[0]["records"], key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    zs_recs = zs_run["records"]
    missing = set(sids) - set(zs_recs)
    if missing:
        raise ValueError(f"Zero-shot run {zs_run['dir']} missing {len(missing)} subjects.")
    y = np.array([runs[0]["records"][s]["label"] for s in sids], dtype=int)
    for s in sids:
        if zs_recs[s]["label"] != runs[0]["records"][s]["label"]:
            raise ValueError(f"Zero-shot label mismatch on subject {s}.")
    has_folds = all(runs[0]["records"][s]["fold"] is not None for s in sids)
    folds = np.array([runs[0]["records"][s]["fold"] for s in sids], dtype=int) if has_folds else None
    p_zs = np.array([zs_recs[s]["strict_pred"] for s in sids], dtype=int)
    zs_inv = sum(zs_recs[s]["pred"] is None for s in sids)
    zs_pooled = binary_strict_metrics(y, p_zs)
    zs_entry: dict[str, Any] = {"dir": zs_run["dir"], "invalid": zs_inv, "pooled": zs_pooled}
    if has_folds and folds is not None:
        fm = fold_mean_strict_metrics(y, p_zs, folds)
        zs_entry["fold_mean"] = {
            "macro_f1": fm["fold_mean_macro_f1"],
            "positive_f1": fm["fold_mean_positive_f1"],
            "uar": fm["fold_mean_uar"],
        }

    per_seed = []
    pred_rows = []
    for run in runs:
        p = np.array([run["records"][s]["strict_pred"] for s in sids], dtype=int)
        pred_rows.append(p)
        pb = paired_bootstrap_diff(y, p, p_zs, n_boot=n_boot, seed=boot_seed)
        row: dict[str, Any] = {
            "shot_seed": run["shot_seed"],
            "pooled_vs_zeroshot": pb,
        }
        if has_folds and folds is not None:
            fm = fold_mean_strict_metrics(y, p, folds)
            row["fold_mean_diff_macro_f1"] = round(
                fm["fold_mean_macro_f1"] - zs_entry["fold_mean"]["macro_f1"], 4
            )
        per_seed.append(row)

    P = np.stack(pred_rows, axis=1)
    k_runs = P.shape[1]
    maj = np.zeros(len(sids), dtype=int)
    for i, sid in enumerate(sids):
        votes = int(P[i].sum())
        if votes * 2 > k_runs:
            maj[i] = 1
        elif votes * 2 < k_runs:
            maj[i] = 0
        else:
            maj[i] = 1 - int(y[i])

    # Paired bootstrap of K-order mean pooled Macro-F1 minus 0-shot pooled Macro-F1
    idx = _stratified_boot_indices(y, n_boot, boot_seed)
    yb = y[idx]
    br = _metrics_vec(yb, p_zs[idx])
    bm_mean = np.stack([_metrics_vec(yb, P[:, j][idx]) for j in range(k_runs)], axis=0).mean(axis=0)
    pt_r = _metrics_vec(y, p_zs)
    pt_m_mean = np.stack([_metrics_vec(y, P[:, j]) for j in range(k_runs)], axis=0).mean(axis=0)
    k_mean_pb = {}
    for k_idx, name in enumerate(("macro_f1", "positive_f1", "uar")):
        diff = bm_mean[:, k_idx] - br[:, k_idx]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p_two = float(min(1.0, 2.0 * min(np.mean(diff <= 0), np.mean(diff >= 0))))
        k_mean_pb[name] = {
            "point_diff": round(float(pt_m_mean[k_idx] - pt_r[k_idx]), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_value": round(p_two, 4),
            "strictly_below_zero": bool(hi < 0),
            "excludes_zero": bool(lo > 0 or hi < 0),
        }

    return {
        "zeroshot": zs_entry,
        "per_seed": per_seed,
        "k_order_mean_vs_zeroshot_pooled": k_mean_pb,
        "majority_vote_vs_zeroshot_pooled": paired_bootstrap_diff(y, maj, p_zs, n_boot=n_boot, seed=boot_seed),
        "bootstrap": {"n_boot": n_boot, "seed": boot_seed, "stratified_by_gold_class": True},
    }


def compute_phq8_band_stability(
    runs: list[dict[str, Any]],
    band_lo: int,
    band_hi: int,
    n_boot: int = 5000,
    boot_seed: int = 0,
) -> dict[str, Any]:
    """Apply a fixed integer PHQ-8 reject band [band_lo, band_hi] across K shot-order seeds."""
    sids = sorted(runs[0]["records"], key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    y = np.array([runs[0]["records"][s]["label"] for s in sids], dtype=int)
    n = len(sids)

    per_seed = []
    states = []  # -1 = abstained, 0 = Non-depressed, 1 = Depressed
    for run in runs:
        recs = run["records"]
        totals = [recs[s]["phq8_total"] for s in sids]
        if any(t is None for t in totals):
            raise ValueError(f"Run {run['dir']} missing phq8_total/phq8_items for --phq8-band.")
        t_arr = np.array(totals, dtype=int)
        p_full = np.array([recs[s]["strict_pred"] for s in sids], dtype=int)
        decided = (t_arr < band_lo) | (t_arr > band_hi)
        n_dec = int(decided.sum())
        dec_m = binary_strict_metrics(y[decided], p_full[decided]) if n_dec > 0 else {
            "macro_f1": 0.0, "positive_f1": 0.0, "uar": 0.0
        }
        n_err = int((p_full[decided] != y[decided]).sum()) if n_dec > 0 else 0
        sel_risk = round(n_err / n_dec, 4) if n_dec > 0 else 0.0
        cov = round(n_dec / n, 4)

        # Paired bootstrap: decided Macro-F1 minus full t>=10 Macro-F1
        idx = _stratified_boot_indices(y, n_boot, boot_seed)
        yb = y[idx]
        pb_full = _metrics_vec(yb, p_full[idx])[:, 0]
        diffs = []
        for b in range(n_boot):
            bi = idx[b]
            dmask = decided[bi]
            if dmask.sum() > 0:
                dm = binary_strict_metrics(y[bi][dmask], p_full[bi][dmask])["macro_f1"]
            else:
                dm = 0.0
            diffs.append(dm - float(pb_full[b]))
        diffs_arr = np.array(diffs)
        lo, hi = np.percentile(diffs_arr, [2.5, 97.5])
        p_two = float(min(1.0, 2.0 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0))))
        full_m = binary_strict_metrics(y, p_full)

        per_seed.append({
            "shot_seed": run["shot_seed"],
            "n_decided": n_dec,
            "n_abstained": n - n_dec,
            "coverage": cov,
            "selective_risk": sel_risk,
            "n_errors_decided": n_err,
            "decided": dec_m,
            "full": full_m,
            "delta_vs_full_macro_f1": {
                "point_diff": round(dec_m["macro_f1"] - full_m["macro_f1"], 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "p_value": round(p_two, 4),
            },
        })
        st = np.where(decided, p_full, -1)
        states.append(st)

    S = np.stack(states, axis=1)  # (N, K)
    unanimous_3way = np.all(S == S[:, [0]], axis=1)
    abstain_any = np.any(S == -1, axis=1)
    abstain_all = np.all(S == -1, axis=1)

    def _agg(vals: list[float]) -> dict[str, float]:
        return {
            "mean": round(float(np.mean(vals)), 4),
            "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    return {
        "band": [band_lo, band_hi],
        "n_subjects": n,
        "k_orders": len(runs),
        "per_seed": per_seed,
        "k_order_mean": {
            "decided_macro_f1": _agg([e["decided"]["macro_f1"] for e in per_seed]),
            "decided_positive_f1": _agg([e["decided"]["positive_f1"] for e in per_seed]),
            "decided_uar": _agg([e["decided"]["uar"] for e in per_seed]),
            "coverage": _agg([e["coverage"] for e in per_seed]),
            "selective_risk": _agg([e["selective_risk"] for e in per_seed]),
        },
        "band_stability": {
            "n_unanimous_3way": int(unanimous_3way.sum()),
            "flip_rate_3way": round(1.0 - float(unanimous_3way.mean()), 4),
            "n_abstained_any_seed": int(abstain_any.sum()),
            "n_abstained_all_seeds": int(abstain_all.sum()),
        },
    }


# --------------------------------------------------------------------------- citation stability


def _first_10pct_share(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    total = 0
    in_head_slot = 0
    in_head_pct = 0
    pos_percentiles = []
    for rec in records.values():
        order = rec["example_subjects"]
        pos_map = {s: i for i, s in enumerate(order)}
        k_head = max(1, len(order) // 10)
        denom = max(1, len(order) - 1)
        for c in rec["cited_ids"]:
            idx = pos_map[c]
            pct = idx / denom
            total += 1
            if idx < k_head:
                in_head_slot += 1
            if pct <= 0.10:
                in_head_pct += 1
            pos_percentiles.append(pct)
    return {
        "total_citations": total,
        "targets_citing": sum(bool(r["cited_ids"]) for r in records.values()),
        "distinct_examples_cited": len({c for r in records.values() for c in r["cited_ids"]}),
        "first_10pct_slot_share": round(in_head_slot / total, 4) if total else float("nan"),
        "first_10pct_percentile_share": round(in_head_pct / total, 4) if total else float("nan"),
        "median_position_percentile": round(float(np.median(pos_percentiles)), 4) if pos_percentiles else float("nan"),
    }


def _pairwise_order_compare(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, Any]:
    ra, rb = run_a["records"], run_b["records"]
    both = [s for s in ra if ra[s]["cited_ids"] and rb[s]["cited_ids"]]
    jaccards = [
        len(set(ra[s]["cited_ids"]) & set(rb[s]["cited_ids"]))
        / len(set(ra[s]["cited_ids"]) | set(rb[s]["cited_ids"]))
        for s in both
    ]
    any_overlap = sum(bool(set(ra[s]["cited_ids"]) & set(rb[s]["cited_ids"])) for s in both)

    # Example-level counts (content)
    all_ex = sorted({e for r in ra.values() for e in r["example_subjects"]})
    na = Counter(c for r in ra.values() for c in r["cited_ids"])
    nb = Counter(c for r in rb.values() for c in r["cited_ids"])
    rho_ex = float(spearmanr([na[e] for e in all_ex], [nb[e] for e in all_ex]).statistic)

    # Slot-level counts (position)
    max_slots = max(len(r["example_subjects"]) for r in ra.values())
    sa = [0] * max_slots
    sb = [0] * max_slots
    for r in ra.values():
        pos = {e: i for i, e in enumerate(r["example_subjects"])}
        for c in r["cited_ids"]:
            sa[pos[c]] += 1
    for r in rb.values():
        pos = {e: i for i, e in enumerate(r["example_subjects"])}
        for c in r["cited_ids"]:
            sb[pos[c]] += 1
    rho_slot = float(spearmanr(sa, sb).statistic)

    return {
        "pair": [run_a["shot_seed"], run_b["shot_seed"]],
        "targets_citing_both": len(both),
        "targets_with_overlap": any_overlap,
        "overlap_share": round(any_overlap / len(both), 4) if both else float("nan"),
        "mean_jaccard": round(float(np.mean(jaccards)), 4) if jaccards else float("nan"),
        "spearman_by_example": round(rho_ex, 4) if not math.isnan(rho_ex) else None,
        "spearman_by_slot": round(rho_slot, 4) if not math.isnan(rho_slot) else None,
    }


def compute_citation_stability(
    runs: list[dict[str, Any]],
    thresholds: tuple[int, ...] = (2, 3),
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compute K-order citation stability metrics and per-target consensus citation map."""
    sids = sorted(runs[0]["records"], key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    k_runs = len(runs)

    per_seed = [
        {"shot_seed": run["shot_seed"], **_first_10pct_share(run["records"])}
        for run in runs
    ]
    pairwise = [
        _pairwise_order_compare(runs[i], runs[j])
        for i, j in itertools.combinations(range(k_runs), 2)
    ]

    # Per-target citation counts & mean prompt-position percentile across all K orders
    per_target: dict[str, dict[str, Any]] = {}
    for sid in sids:
        counts: Counter[str] = Counter()
        pos_by_ex: dict[str, list[float]] = defaultdict(list)
        for run in runs:
            rec = run["records"][sid]
            order = rec["example_subjects"]
            denom = max(1, len(order) - 1)
            for idx, ex in enumerate(order):
                pos_by_ex[ex].append(idx / denom)
            for c in rec["cited_ids"]:
                counts[c] += 1

        seed0_cited = list(runs[0]["records"][sid]["cited_ids"])
        consensus_sets = {}
        for thr in thresholds:
            # Sort deterministically by (-count, mean_pos, example_id)
            cset = sorted(
                [e for e, cnt in counts.items() if cnt >= thr],
                key=lambda e: (-counts[e], float(np.mean(pos_by_ex[e])), e),
            )
            consensus_sets[f"ge{thr}"] = cset

        per_target[sid] = {
            "subject_id": sid,
            "label": runs[0]["records"][sid]["label"],
            "fold": runs[0]["records"][sid]["fold"],
            "seed0_cited": seed0_cited,
            "citation_counts": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "mean_position_percentile": {
                e: round(float(np.mean(pos_by_ex[e])), 4) for e in counts
            },
            "consensus": consensus_sets,
        }

    # Summarize consensus coverage & mean list-position (checks position-bias cancellation)
    consensus_summary: dict[str, Any] = {}
    for thr in thresholds:
        key = f"ge{thr}"
        pos_vals = [
            per_target[s]["mean_position_percentile"][e]
            for s in sids
            for e in per_target[s]["consensus"][key]
        ]
        n_targets = sum(bool(per_target[s]["consensus"][key]) for s in sids)
        consensus_summary[key] = {
            "threshold": thr,
            "k_orders": k_runs,
            "targets_with_consensus": n_targets,
            "target_coverage": round(n_targets / len(sids), 4),
            "total_consensus_citations": len(pos_vals),
            "median_mean_position_across_orders": round(float(np.median(pos_vals)), 4) if pos_vals else None,
            "share_mean_position_le_0_10": round(float(np.mean(np.array(pos_vals) <= 0.10)), 4) if pos_vals else None,
        }

    def _mean_valid(vals: list[Any]) -> float | None:
        clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
        return round(float(np.mean(clean)), 4) if clean else None

    stability = {
        "k_orders": k_runs,
        "per_seed": per_seed,
        "pairwise_summary": {
            "n_pairs": len(pairwise),
            "mean_jaccard": _mean_valid([p["mean_jaccard"] for p in pairwise]),
            "mean_overlap_share": _mean_valid([p["overlap_share"] for p in pairwise]),
            "mean_spearman_by_example": _mean_valid([p["spearman_by_example"] for p in pairwise]),
            "mean_spearman_by_slot": _mean_valid([p["spearman_by_slot"] for p in pairwise]),
        },
        "pairwise": pairwise,
        "consensus": consensus_summary,
    }
    return stability, per_target


# --------------------------------------------------------------------------- semantic similarity


def load_transcripts_and_embeddings(
    dataset: str,
    manifest: Path,
    emb_cache: Path | None = None,
) -> tuple[dict[str, str], dict[str, int], dict[str, np.ndarray]]:
    """Load full participant transcripts (identical to run_qwen_manyshot_explain.py) + optional Qwen3.8 embeddings."""
    if dataset == "daic":
        tx, lab = {}, {}
        for line in Path(manifest).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            s = str(r["subject_id"])
            tx.setdefault(s, str(r["full_participant_transcript"]).strip())
            lab.setdefault(s, int(r["label"]))
    else:
        from experiments.manyshot_qwen_explain.run_qwen_manyshot_explain import load_subjects  # noqa: PLC0415

        subjects = load_subjects(dataset, Path(manifest))
        tx = {sid: rec["text"] for sid, rec in subjects.items()}
        lab = {sid: rec["label"] for sid, rec in subjects.items()}

    emb: dict[str, np.ndarray] = {}
    if emb_cache is not None and Path(emb_cache).exists():
        c = Path(emb_cache)
        for part in ("outer_train", "final_eval"):
            npz_path = c / f"{part}.npz"
            rows_path = c / f"{part}_rows.jsonl"
            if not (npz_path.exists() and rows_path.exists()):
                continue
            vecs = np.load(npz_path)["vectors"]
            rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
            for r, v in zip(rows, vecs):
                norm = float(np.linalg.norm(v))
                if norm > 0:
                    emb[str(r["subject_id"])] = v / norm
    return tx, lab, emb


def _rank_percentiles(sim: dict[str, float], pool: list[str]) -> dict[str, float]:
    srt = sorted(pool, key=lambda s: (-sim[s], s))
    denom = max(1, len(pool) - 1)
    return {s: i / denom for i, s in enumerate(srt)}


def _summarize_ranks(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "median_rank": None, "top_10pct_share": None, "wilcoxon_p_vs_0_5": None}
    arr = np.array(vals, dtype=float)
    p = float(wilcoxon(arr - 0.5).pvalue) if len(arr) > 5 and not np.allclose(arr, 0.5) else float("nan")
    return {
        "n": int(len(arr)),
        "median_rank": round(float(np.median(arr)), 4),
        "mean_rank": round(float(np.mean(arr)), 4),
        "top_10pct_share": round(float(np.mean(arr <= 0.10)), 4),
        "wilcoxon_p_vs_0_5": round(p, 6) if not math.isnan(p) else None,
    }


def _mwu_better(a: list[float], b: list[float]) -> dict[str, Any]:
    """One-sided & two-sided Mann-Whitney U test: does group a have LOWER (more similar) rank percentiles than b?"""
    if len(a) < 3 or len(b) < 3:
        return {"n_a": len(a), "n_b": len(b), "median_diff_a_minus_b": None, "p_less": None, "p_two_sided": None}
    aa, bb = np.array(a, dtype=float), np.array(b, dtype=float)
    p_less = float(mannwhitneyu(aa, bb, alternative="less").pvalue)
    p_two = float(mannwhitneyu(aa, bb, alternative="two-sided").pvalue)
    return {
        "n_a": int(len(aa)),
        "n_b": int(len(bb)),
        "median_diff_a_minus_b": round(float(np.median(aa) - np.median(bb)), 4),
        "p_less": round(p_less, 6),
        "p_two_sided": round(p_two, 6),
    }


def evaluate_consensus_cosine(
    runs: list[dict[str, Any]],
    per_target: dict[str, dict[str, Any]],
    transcripts: dict[str, str],
    labels: dict[str, int],
    emb: dict[str, np.ndarray],
    dataset: str,
    thresholds: tuple[int, ...] = (2, 3),
) -> dict[str, Any]:
    """Compare cosine similarity ranks of consensus-cited vs seed-0 vs single-order citations + count correlation."""
    all_ids = sorted({
        sid
        for sid, rec in runs[0]["records"].items()
        for sid in [sid, *rec["example_subjects"]]
    })
    stop_words = "english" if dataset == "daic" else None
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words=stop_words).fit_transform(
        [transcripts[s] for s in all_ids]
    ).toarray()
    tf = {s: vec[i] for i, s in enumerate(all_ids)}

    groups = ["seed0", "single_order_only", *(f"consensus_ge{t}" for t in thresholds)]
    ranks_by_rep: dict[str, dict[str, list[float]]] = {
        "tfidf": {g: [] for g in groups},
        "qwen_emb": {g: [] for g in groups},
    }
    cont_counts: dict[str, list[int]] = {"tfidf": [], "qwen_emb": []}
    cont_ranks: dict[str, list[float]] = {"tfidf": [], "qwen_emb": []}
    cont_sims: dict[str, list[float]] = {"tfidf": [], "qwen_emb": []}
    knn1: dict[str, list[bool]] = {"tfidf": [], "qwen_emb": []}

    for sid, rec0 in runs[0]["records"].items():
        pool = list(rec0["example_subjects"])
        tinfo = per_target[sid]
        counts = tinfo["citation_counts"]

        sim_map: dict[str, tuple[list[str], dict[str, float]]] = {
            "tfidf": (pool, {e: float(tf[sid] @ tf[e]) for e in pool}),
        }
        pool_q = [e for e in pool if e in emb]
        if sid in emb and len(pool_q) >= 2:
            sim_map["qwen_emb"] = (pool_q, {e: float(emb[sid] @ emb[e]) for e in pool_q})

        for rep, (rpool, rsim) in sim_map.items():
            rpos = _rank_percentiles(rsim, rpool)
            top_ex = min(rpos, key=rpos.get)
            knn1[rep].append(labels[top_ex] == labels[sid])

            # Group ranks
            for e in tinfo["seed0_cited"]:
                if e in rpos:
                    ranks_by_rep[rep]["seed0"].append(rpos[e])
            for e, cnt in counts.items():
                if e not in rpos:
                    continue
                cont_counts[rep].append(int(cnt))
                cont_ranks[rep].append(float(rpos[e]))
                cont_sims[rep].append(float(rsim[e]))
                if cnt == 1:
                    ranks_by_rep[rep]["single_order_only"].append(rpos[e])
                for thr in thresholds:
                    if cnt >= thr:
                        ranks_by_rep[rep][f"consensus_ge{thr}"].append(rpos[e])

    out: dict[str, Any] = {
        "dataset": dataset,
        "tfidf_stop_words": stop_words,
        "qwen_emb_subjects_loaded": len(emb),
        "representations": {},
    }
    for rep in ("tfidf", "qwen_emb"):
        rep_out: dict[str, Any] = {
            "groups": {g: _summarize_ranks(ranks_by_rep[rep][g]) for g in groups},
            "comparisons": {},
            "knn1_accuracy": (
                {"correct": int(sum(knn1[rep])), "total": len(knn1[rep]),
                 "rate": round(sum(knn1[rep]) / len(knn1[rep]), 4)}
                if knn1[rep] else None
            ),
        }
        for thr in thresholds:
            gk = f"consensus_ge{thr}"
            rep_out["comparisons"][f"{gk}_vs_single_order_only"] = _mwu_better(
                ranks_by_rep[rep][gk], ranks_by_rep[rep]["single_order_only"]
            )
            rep_out["comparisons"][f"{gk}_vs_seed0"] = _mwu_better(
                ranks_by_rep[rep][gk], ranks_by_rep[rep]["seed0"]
            )

        # Continuous citation-count correlation with similarity rank & raw cosine
        if len(cont_counts[rep]) >= 5 and len(set(cont_counts[rep])) > 1:
            r_rank = spearmanr(cont_counts[rep], cont_ranks[rep])
            r_sim = spearmanr(cont_counts[rep], cont_sims[rep])
            rep_out["count_correlation"] = {
                "n_cited_pairs": len(cont_counts[rep]),
                "spearman_count_vs_rank_percentile": round(float(r_rank.statistic), 4),
                "p_rank_percentile": round(float(r_rank.pvalue), 6),
                "spearman_count_vs_cosine": round(float(r_sim.statistic), 4),
                "p_cosine": round(float(r_sim.pvalue), 6),
            }
        else:
            rep_out["count_correlation"] = {"n_cited_pairs": len(cont_counts[rep]), "note": "insufficient variance"}
        out["representations"][rep] = rep_out
    return out


# --------------------------------------------------------------------------- reporting


def format_markdown_report(
    baseline: dict[str, Any],
    stability: dict[str, Any],
    cosine: dict[str, Any] | None,
    vs_zeroshot: dict[str, Any] | None = None,
    phq8_band: dict[str, Any] | None = None,
) -> str:
    ds = baseline["dataset"]
    k = baseline["k_orders"]
    primary = baseline["primary_aggregation"]
    lines = [
        f"# Shot-Order Permutation Citation Stability ({ds.upper()}, K={k})",
        "",
        f"Seeds: `{baseline['seeds']}` | Subjects: `n={baseline['n_subjects']}` (`{baseline['n_positive']}` pos) | "
        f"Primary metric view: `{primary}` (`headline/binary_strict_*`, INVALID=wrong).",
        "",
        "## 1. K-Order Accuracy & Decision Stability (Shared Baseline)",
        "",
        "| Run | Macro-F1 | Pos-F1 | UAR | Invalid |",
        "|---|---|---|---|---|",
    ]
    for e in baseline["per_seed"]:
        m = e[primary]
        lines.append(f"| seed {e['shot_seed']} | {m['macro_f1']:.4f} | {m['positive_f1']:.4f} | {m['uar']:.4f} | {e['invalid']} |")
    km = baseline["k_order_mean"][primary]
    lines.append(
        f"| **K={k} mean ± SD (min–max)** | **{km['macro_f1']['mean']:.4f} ± {km['macro_f1']['sd']:.4f}** "
        f"({km['macro_f1']['min']:.4f}–{km['macro_f1']['max']:.4f}) | "
        f"{km['positive_f1']['mean']:.4f} ± {km['positive_f1']['sd']:.4f} | "
        f"{km['uar']['mean']:.4f} ± {km['uar']['sd']:.4f} | — |"
    )
    mv = baseline["majority_vote"][primary]
    lines.append(
        f"| **Majority vote** | **{mv['macro_f1']:.4f}** | {mv['positive_f1']:.4f} | {mv['uar']:.4f} | — |"
    )
    dst = baseline["decision_stability"]
    lines += [
        "",
        f"- Unanimous decisions: `{dst['n_unanimous']}/{baseline['n_subjects']}` "
        f"(flip rate `{dst['flip_rate']:.1%}`, mean pairwise agreement `{dst['pairwise_agreement_mean']:.1%}`, "
        f"Fleiss' κ `{dst['fleiss_kappa']:.3f}`).",
    ]

    if vs_zeroshot is not None:
        zs = vs_zeroshot["zeroshot"]
        zs_p = zs[primary]
        lines += [
            "",
            f"### Paired Bootstrap vs 0-Shot Reference (`{primary}` Macro-F1 = `{zs_p['macro_f1']:.4f}`, "
            f"pooled = `{zs['pooled']['macro_f1']:.4f}`, invalid = `{zs['invalid']}`, B={vs_zeroshot['bootstrap']['n_boot']})",
            "",
            "| Run | Δ Macro-F1 (pooled) | 95% CI (pooled) | p (two-sided) |"
            + (" Δ Macro-F1 (fold-mean) |" if primary == "fold_mean" else ""),
            "|---|---|---|---|" + ("---|" if primary == "fold_mean" else ""),
        ]
        for row in vs_zeroshot["per_seed"]:
            m = row["pooled_vs_zeroshot"]["macro_f1"]
            fm_col = f" {row['fold_mean_diff_macro_f1']:+.4f} |" if primary == "fold_mean" else ""
            lines.append(
                f"| seed {row['shot_seed']} | {m['point_diff']:+.4f} | "
                f"[{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] | {m['p_value']:.4f} |{fm_col}"
            )
        km_zs = vs_zeroshot["k_order_mean_vs_zeroshot_pooled"]["macro_f1"]
        fm_mean_col = f" {km['macro_f1']['mean'] - zs_p['macro_f1']:+.4f} |" if primary == "fold_mean" else ""
        lines.append(
            f"| **K={k} mean** | **{km_zs['point_diff']:+.4f}** | "
            f"[{km_zs['ci95'][0]:+.4f}, {km_zs['ci95'][1]:+.4f}] | {km_zs['p_value']:.4f} |{fm_mean_col}"
        )
        mv_zs = vs_zeroshot["majority_vote_vs_zeroshot_pooled"]["macro_f1"]
        fm_mv_col = f" {mv['macro_f1'] - zs_p['macro_f1']:+.4f} |" if primary == "fold_mean" else ""
        lines.append(
            f"| **Majority vote** | **{mv_zs['point_diff']:+.4f}** | "
            f"[{mv_zs['ci95'][0]:+.4f}, {mv_zs['ci95'][1]:+.4f}] | {mv_zs['p_value']:.4f} |{fm_mv_col}"
        )

    if phq8_band is not None:
        lo, hi = phq8_band["band"]
        lines += [
            "",
            f"## 1b. Fixed PHQ-8 Reject Band `[{lo}, {hi}]` Across Shot Orders",
            "",
            "| Run | Decided Macro-F1 / Pos-F1 | Decided UAR | Coverage | Selective Risk | Δ vs Full `t>=10` [95% CI] (p) |",
            "|---|---|---|---|---|---|",
        ]
        for e in phq8_band["per_seed"]:
            d = e["decided"]
            dv = e["delta_vs_full_macro_f1"]
            lines.append(
                f"| seed {e['shot_seed']} | {d['macro_f1']:.4f} / {d['positive_f1']:.4f} | {d['uar']:.4f} | "
                f"{e['coverage']:.1%} ({e['n_decided']}/{phq8_band['n_subjects']}) | "
                f"{e['selective_risk']:.4f} ({e['n_errors_decided']}/{e['n_decided']}) | "
                f"{dv['point_diff']:+.4f} [{dv['ci95'][0]:+.4f}, {dv['ci95'][1]:+.4f}] ({dv['p_value']:.4f}) |"
            )
        bm = phq8_band["k_order_mean"]
        lines.append(
            f"| **K={k} mean ± SD (min–max)** | "
            f"**{bm['decided_macro_f1']['mean']:.4f} ± {bm['decided_macro_f1']['sd']:.4f}** "
            f"({bm['decided_macro_f1']['min']:.4f}–{bm['decided_macro_f1']['max']:.4f}) / "
            f"{bm['decided_positive_f1']['mean']:.4f} ± {bm['decided_positive_f1']['sd']:.4f} | "
            f"{bm['decided_uar']['mean']:.4f} ± {bm['decided_uar']['sd']:.4f} | "
            f"{bm['coverage']['mean']:.1%} ± {bm['coverage']['sd']:.1%} | "
            f"{bm['selective_risk']['mean']:.4f} ± {bm['selective_risk']['sd']:.4f} | — |"
        )
        bs = phq8_band["band_stability"]
        lines += [
            "",
            f"- 3-way band state (Depressed / Non-depressed / Abstained) unanimous: "
            f"`{bs['n_unanimous_3way']}/{phq8_band['n_subjects']}` (flip rate `{bs['flip_rate_3way']:.1%}`; "
            f"abstained in ≥1 seed: `{bs['n_abstained_any_seed']}`, all seeds: `{bs['n_abstained_all_seeds']}`).",
        ]

    lines += [
        "",
        "## 2. Citation Stability & Position Bias",
        "",
        f"- Mean pairwise per-target citation Jaccard (`C({k},2)={stability['pairwise_summary']['n_pairs']}` pairs): "
        f"`{stability['pairwise_summary']['mean_jaccard']}` (≥1 overlap share: `{stability['pairwise_summary']['mean_overlap_share']}`).",
        f"- Mean pairwise Spearman ρ: by example (content) `{stability['pairwise_summary']['mean_spearman_by_example']}`, "
        f"by slot (position) `{stability['pairwise_summary']['mean_spearman_by_slot']}`.",
        "",
        "| Seed | Total cites | Targets citing | Distinct examples | First-10% slot share | Median pos pct |",
        "|---|---|---|---|---|---|",
    ]
    for ps in stability["per_seed"]:
        f10 = f"{ps['first_10pct_slot_share']:.1%}" if ps["first_10pct_slot_share"] is not None else "—"
        mp = f"{ps['median_position_percentile']:.4f}" if ps["median_position_percentile"] is not None else "—"
        lines.append(
            f"| seed {ps['shot_seed']} | {ps['total_citations']} | {ps['targets_citing']} | "
            f"{ps['distinct_examples_cited']} | {f10} | {mp} |"
        )
    lines += [
        "",
        "| Threshold | Targets with consensus | Total consensus cites | Median mean-pos across orders | Share mean-pos ≤ 0.10 |",
        "|---|---|---|---|---|",
    ]
    for key, cs in stability["consensus"].items():
        lines.append(
            f"| `{key}` (≥{cs['threshold']}/{k}) | {cs['targets_with_consensus']}/{baseline['n_subjects']} "
            f"({cs['target_coverage']:.1%}) | {cs['total_consensus_citations']} | "
            f"{cs['median_mean_position_across_orders']} | {cs['share_mean_position_le_0_10']} |"
        )

    if cosine is not None:
        lines += [
            "",
            "## 3. External Check — Semantic Similarity (Cosine Rank Percentile, 0 = Most Similar)",
            "",
            "| Representation | Group | n | Median rank | Top-10% share | Wilcoxon vs 0.5 (p) |",
            "|---|---|---|---|---|---|",
        ]
        for rep, rdata in cosine["representations"].items():
            for g, gs in rdata["groups"].items():
                if gs["n"] == 0:
                    continue
                lines.append(
                    f"| `{rep}` | `{g}` | {gs['n']} | {gs['median_rank']} | "
                    f"{gs['top_10pct_share']} | {gs['wilcoxon_p_vs_0_5']} |"
                )
        lines.append("")
        for rep, rdata in cosine["representations"].items():
            cc = rdata["count_correlation"]
            if "spearman_count_vs_rank_percentile" in cc:
                lines.append(
                    f"- Continuous count correlation (`{rep}`, n={cc['n_cited_pairs']}): "
                    f"Spearman(count, rank_pct) = `{cc['spearman_count_vs_rank_percentile']}` (p=`{cc['p_rank_percentile']}`), "
                    f"Spearman(count, cosine) = `{cc['spearman_count_vs_cosine']}` (p=`{cc['p_cosine']}`)."
                )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=("daic", "turkish"))
    ap.add_argument("--run-dirs", required=True, nargs="+", type=Path,
                    help="2+ run directories (--shot-seed 0..K-1) for the same dataset & protocol.")
    ap.add_argument("--manifest", type=Path, help="Reference manifest JSONL (required for cosine similarity).")
    ap.add_argument("--emb-cache", type=Path, help="Optional frozen Qwen3.8 embedding cache directory.")
    ap.add_argument("--zeroshot-dir", type=Path, help="Optional 0-shot reference run directory for paired bootstrap.")
    ap.add_argument("--phq8-band", nargs=2, type=int, metavar=("LO", "HI"),
                    help="Optional fixed PHQ-8 reject band [LO, HI] (e.g. --phq8-band 8 9).")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--thresholds", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--boot-seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    thresholds = tuple(sorted(set(args.thresholds)))
    runs = load_k_runs(args.run_dirs, args.dataset)
    baseline = compute_k5_baseline_metrics(runs, args.dataset, n_boot=args.n_boot, boot_seed=args.boot_seed)
    stability, per_target = compute_citation_stability(runs, thresholds=thresholds)

    vs_zeroshot = None
    if args.zeroshot_dir is not None:
        zs_run = load_zeroshot_run(args.zeroshot_dir)
        vs_zeroshot = compute_vs_zeroshot(runs, zs_run, n_boot=args.n_boot, boot_seed=args.boot_seed)

    phq8_band = None
    if args.phq8_band is not None:
        phq8_band = compute_phq8_band_stability(
            runs, args.phq8_band[0], args.phq8_band[1], n_boot=args.n_boot, boot_seed=args.boot_seed
        )

    cosine = None
    if args.manifest is not None:
        tx, lab, emb = load_transcripts_and_embeddings(args.dataset, args.manifest, args.emb_cache)
        cosine = evaluate_consensus_cosine(
            runs, per_target, tx, lab, emb, args.dataset, thresholds=thresholds
        )

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "k5_baseline_metrics.json").write_text(json.dumps(baseline, indent=2) + "\n")
    (out / "citation_stability.json").write_text(json.dumps(stability, indent=2) + "\n")
    if vs_zeroshot is not None:
        (out / "vs_zeroshot_bootstrap.json").write_text(json.dumps(vs_zeroshot, indent=2) + "\n")
    if phq8_band is not None:
        (out / "phq8_band_stability.json").write_text(json.dumps(phq8_band, indent=2) + "\n")
    (out / "consensus_citations.json").write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "k_orders": len(runs),
                "seeds": [r["shot_seed"] for r in runs],
                "run_dirs": [r["dir"] for r in runs],
                "thresholds": list(thresholds),
                "targets": per_target,
            },
            indent=2,
        )
        + "\n"
    )
    if cosine is not None:
        (out / "consensus_cosine.json").write_text(json.dumps(cosine, indent=2) + "\n")
    report = format_markdown_report(baseline, stability, cosine, vs_zeroshot=vs_zeroshot, phq8_band=phq8_band)
    (out / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
