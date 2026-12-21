#!/usr/bin/env python3
"""SB #12(a): Reject-band [7, 9] baseline comparison, risk-coverage curves, and train-selection audit.

Pure Python stdlib (zero external deps, deterministic, <1s runtime, 0 GPU core-hours). Supports:
  - DAIC official test (n=47) + train+dev (n=142) band-selection audit (local)
  - Turkish 5-fold CV (n=120, aggregates only — run on MN5, never prints raw text or subject IDs)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from math import comb
from pathlib import Path
from typing import Any


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[str(r["subject_id"])] = r
    return out


def binary_metrics(y: list[int], p: list[int]) -> tuple[float, float, float, float, int]:
    """Return (macro_f1, pos_f1, uar, risk, errors)."""
    n = len(y)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0, 0)
    tp = fp = fn = tn = 0
    for yi, pi in zip(y, p):
        if yi == 1 and pi == 1:
            tp += 1
        elif yi == 0 and pi == 1:
            fp += 1
        elif yi == 1 and pi == 0:
            fn += 1
        else:
            tn += 1
    f1_1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    f1_0 = (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
    rec_1 = (tp / (tp + fn)) if (tp + fn) else 0.0
    rec_0 = (tn / (tn + fp)) if (tn + fp) else 0.0
    err = fp + fn
    return ((f1_0 + f1_1) / 2.0, f1_1, (rec_0 + rec_1) / 2.0, err / n, err)


def eval_binary(y: list[int], p: list[int]) -> dict[str, Any]:
    n = len(y)
    if n == 0:
        return {"n": 0, "macro_f1": None, "pos_f1": None, "uar": None, "acc": None, "risk": None, "errors": 0}
    mf1, pf1, uar, risk, err = binary_metrics(y, p)
    return {
        "n": n,
        "macro_f1": round(mf1, 4),
        "pos_f1": round(pf1, 4),
        "uar": round(uar, 4),
        "acc": round(1.0 - risk, 4),
        "risk": round(risk, 4),
        "errors": err,
    }


def roc_auc_exact(y_bin: list[int], scores: list[float]) -> float | None:
    """Exact Mann-Whitney U ROC-AUC with mid-ranks for ties."""
    pos = [s for y, s in zip(y_bin, scores) if y == 1]
    neg = [s for y, s in zip(y_bin, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def random_abstention_exact_p(y: list[int], p: list[int], keep_idx: list[int]) -> tuple[float, float]:
    """Exact P(random subset of the same size is at least as good as `keep_idx`).

    Returns (P(macro-F1 >= observed), P(risk <= observed)). Every subset of size
    len(keep_idx) is counted through its confusion cells, and the observed value is
    not rounded, so subsets that tie with it are counted.
    """
    cells = [0, 0, 0, 0]  # tp, fp, fn, tn
    obs = [0, 0, 0, 0]
    keep = set(keep_idx)
    for i, (yi, pi) in enumerate(zip(y, p)):
        c = (0 if yi == 1 else 1) if pi == 1 else (2 if yi == 1 else 3)
        cells[c] += 1
        obs[c] += i in keep

    def score(tp: int, fp: int, fn: int, tn: int) -> tuple[float, float]:
        f1_1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_0 = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
        return (f1_0 + f1_1) / 2.0, (fp + fn) / max(tp + fp + fn + tn, 1)

    obs_mf1, obs_risk = score(*obs)
    k = len(keep)
    n_mf1 = n_risk = 0
    for tp in range(min(k, cells[0]) + 1):
        for fp in range(min(k - tp, cells[1]) + 1):
            for fn in range(min(k - tp - fp, cells[2]) + 1):
                tn = k - tp - fp - fn
                if tn > cells[3]:
                    continue
                ways = comb(cells[0], tp) * comb(cells[1], fp) * comb(cells[2], fn) * comb(cells[3], tn)
                mf1, risk = score(tp, fp, fn, tn)
                n_mf1 += ways * (mf1 >= obs_mf1 - 1e-12)
                n_risk += ways * (risk <= obs_risk + 1e-12)
    total = comb(len(y), k)
    return n_mf1 / total, n_risk / total


def random_abstention_baseline(
    y: list[int], p: list[int], n_keep: int, n_draws: int = 10000, seed: int = 0
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(y)
    indices = list(range(n))
    mf1s: list[float] = []
    pf1s: list[float] = []
    risks: list[float] = []
    for _ in range(n_draws):
        idx = rng.sample(indices, n_keep)
        yk = [y[i] for i in idx]
        pk = [p[i] for i in idx]
        mf1, pf1, _, risk, _ = binary_metrics(yk, pk)
        mf1s.append(mf1)
        pf1s.append(pf1)
        risks.append(risk)
    mf1_sorted = sorted(mf1s)
    risk_sorted = sorted(risks)
    mean_mf1 = sum(mf1s) / n_draws
    var_mf1 = sum((x - mean_mf1) ** 2 for x in mf1s) / n_draws
    return {
        "n_draws": n_draws,
        "n_keep": n_keep,
        "coverage": round(n_keep / n, 4),
        "macro_f1_mean": round(mean_mf1, 4),
        "macro_f1_std": round(math.sqrt(var_mf1), 4),
        "macro_f1_p025": round(percentile(mf1_sorted, 0.025), 4),
        "macro_f1_p975": round(percentile(mf1_sorted, 0.975), 4),
        "pos_f1_mean": round(sum(pf1s) / n_draws, 4),
        "risk_mean": round(sum(risks) / n_draws, 4),
        "risk_p025": round(percentile(risk_sorted, 0.025), 4),
        "risk_p975": round(percentile(risk_sorted, 0.975), 4),
        "_mf1_samples": mf1s,
        "_risk_samples": risks,
    }


def select_topk_tie_averaged(
    y: list[int], p: list[int], conf: list[float], n_keep: int, n_tie_draws: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Select n_keep highest-confidence items; average uniformly over random tie-breaks at boundary."""
    n = len(y)
    if n_keep >= n:
        res = eval_binary(y, p)
        res["tie_boundary"] = False
        return res
    order = sorted(range(n), key=lambda i: (-conf[i], i))
    cutoff_val = conf[order[n_keep - 1]]
    strictly_above = [i for i in range(n) if conf[i] > cutoff_val]
    tied = [i for i in range(n) if conf[i] == cutoff_val]
    need_from_tied = n_keep - len(strictly_above)
    if need_from_tied == len(tied):
        keep_idx = strictly_above + tied
        res = eval_binary([y[i] for i in keep_idx], [p[i] for i in keep_idx])
        res["tie_boundary"] = False
        return res
    rng = random.Random(seed)
    mf1s, pf1s, uars, risks, errs = [], [], [], [], []
    for _ in range(n_tie_draws):
        chosen = rng.sample(tied, need_from_tied)
        keep_idx = strictly_above + chosen
        mf1, pf1, uar, risk, err = binary_metrics([y[i] for i in keep_idx], [p[i] for i in keep_idx])
        mf1s.append(mf1)
        pf1s.append(pf1)
        uars.append(uar)
        risks.append(risk)
        errs.append(err)
    return {
        "n": n_keep,
        "macro_f1": round(sum(mf1s) / n_tie_draws, 4),
        "macro_f1_min": round(min(mf1s), 4),
        "macro_f1_max": round(max(mf1s), 4),
        "pos_f1": round(sum(pf1s) / n_tie_draws, 4),
        "uar": round(sum(uars) / n_tie_draws, 4),
        "risk": round(sum(risks) / n_tie_draws, 4),
        "risk_min": round(min(risks), 4),
        "risk_max": round(max(risks), 4),
        "errors_mean": round(sum(errs) / n_tie_draws, 2),
        "tie_boundary": True,
        "tied_count": len(tied),
        "need_from_tied": need_from_tied,
        "cutoff_conf": round(cutoff_val, 4),
    }


def paired_bootstrap_band_vs_conf(
    y: list[int],
    p_band: list[int],
    keep_band: list[bool],
    p_other: list[int],
    conf_other: list[float],
    n_keep: int,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired subject-level bootstrap of (band - other) at matched coverage n_keep.

    For `other`, if there is a tie at the n_keep confidence cutoff, each bootstrap
    replicate draws one uniform random tie-break mask so tie uncertainty is propagated.
    """
    n = len(y)
    order = sorted(range(n), key=lambda i: (-conf_other[i], i))
    cutoff_val = conf_other[order[n_keep - 1]]
    strictly_above = [i for i in range(n) if conf_other[i] > cutoff_val]
    tied = [i for i in range(n) if conf_other[i] == cutoff_val]
    need_from_tied = n_keep - len(strictly_above)
    has_ties = need_from_tied < len(tied)

    fixed_other_mask = [False] * n
    if not has_ties:
        for i in strictly_above + tied:
            fixed_other_mask[i] = True

    rng = random.Random(seed)
    mf1_diffs: list[float] = []
    risk_diffs: list[float] = []
    for _ in range(n_boot):
        if has_ties:
            chosen = rng.sample(tied, need_from_tied)
            other_mask = [False] * n
            for i in strictly_above:
                other_mask[i] = True
            for i in chosen:
                other_mask[i] = True
        else:
            other_mask = fixed_other_mask

        yb, pb, yo, po = [], [], [], []
        for _ in range(n):
            idx = rng.randrange(n)
            if keep_band[idx]:
                yb.append(y[idx])
                pb.append(p_band[idx])
            if other_mask[idx]:
                yo.append(y[idx])
                po.append(p_other[idx])
        if len(set(yb)) < 2 or len(set(yo)) < 2:
            continue
        mf1_b, _, _, risk_b, _ = binary_metrics(yb, pb)
        mf1_o, _, _, risk_o, _ = binary_metrics(yo, po)
        mf1_diffs.append(mf1_b - mf1_o)
        risk_diffs.append(risk_b - risk_o)

    mf1_diffs.sort()
    risk_diffs.sort()
    m = len(mf1_diffs)
    p_two_mf1 = 2.0 * min(
        sum(1 for d in mf1_diffs if d <= 0.0) / m,
        sum(1 for d in mf1_diffs if d >= 0.0) / m,
    ) if m else 1.0
    return {
        "n_boot_valid": m,
        "delta_mf1_ci95": [round(percentile(mf1_diffs, 0.025), 4), round(percentile(mf1_diffs, 0.975), 4)],
        "delta_mf1_p_two_sided": round(min(1.0, p_two_mf1), 4),
        "delta_risk_ci95": [round(percentile(risk_diffs, 0.025), 4), round(percentile(risk_diffs, 0.975), 4)],
    }


def trapz(ys: list[float], xs: list[float]) -> float:
    return sum(0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i]) for i in range(len(xs) - 1))


def risk_coverage_curve(
    y: list[int], p: list[int], conf: list[float], min_cov: float = 0.40, seed: int = 0
) -> dict[str, Any]:
    n = len(y)
    min_k = max(2, math.ceil(min_cov * n))
    points = []
    for k in range(n, min_k - 1, -1):
        pt = select_topk_tie_averaged(y, p, conf, k, n_tie_draws=500, seed=seed + k)
        points.append({
            "k": k,
            "coverage": round(k / n, 4),
            "risk": pt["risk"],
            "macro_f1": pt["macro_f1"],
            "pos_f1": pt["pos_f1"],
            "tie_boundary": pt.get("tie_boundary", False),
        })
    rev = list(reversed(points))
    covs = [pt["coverage"] for pt in rev]
    risks = [pt["risk"] for pt in rev]
    mf1s = [pt["macro_f1"] for pt in rev]
    span = covs[-1] - covs[0]
    aurc_norm = trapz(risks, covs) / span if span > 0 else risks[0]
    aumf1_norm = trapz(mf1s, covs) / span if span > 0 else mf1s[0]
    return {
        "min_cov": round(min_k / n, 4),
        "aurc_norm_40_100": round(aurc_norm, 4),
        "mean_selective_mf1_40_100": round(aumf1_norm, 4),
        "points": points,
    }


def train_band_selection_audit(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    valid = [r for r in records if r.get("phq8_total") is not None]
    y = [int(r["label"]) for r in valid]
    tot = [float(r["phq8_total"]) for r in valid]
    p10 = [int(t >= 10) for t in tot]
    n = len(valid)
    full = eval_binary(y, p10)

    best_t = None
    for t in range(4, 15):
        pt = [int(v >= t) for v in tot]
        ev = eval_binary(y, pt)
        cand = {"t": t, "macro_f1": ev["macro_f1"], "errors": ev["errors"]}
        if best_t is None or (cand["macro_f1"], -abs(t - 10)) > (best_t["macro_f1"], -abs(best_t["t"] - 10)):
            best_t = cand

    grid_results = {}
    for min_cov in (0.85, 0.80, 0.75, 0.70):
        cands = []
        for lo in range(0, 11):
            for hi in range(9, 25):
                if lo > hi:
                    continue
                keep_idx = [i for i, v in enumerate(tot) if not (lo <= v <= hi)]
                cov = len(keep_idx) / n
                if cov < min_cov:
                    continue
                ev = eval_binary([y[i] for i in keep_idx], [p10[i] for i in keep_idx])
                cands.append({
                    "band": [lo, hi],
                    "width": hi - lo + 1,
                    "coverage": round(cov, 4),
                    "abstained": n - len(keep_idx),
                    "macro_f1": ev["macro_f1"],
                    "pos_f1": ev["pos_f1"],
                    "risk": ev["risk"],
                    "errors": ev["errors"],
                })
        cands.sort(key=lambda c: (c["macro_f1"], -c["width"], c["coverage"]), reverse=True)
        grid_results[f"min_cov_{min_cov:.2f}"] = cands[:5]

    return {
        "name": label,
        "n": n,
        "full_t10": full,
        "best_threshold_full": best_t,
        "top_bands_touching_9_10": grid_results,
    }


def logprob_signals(v3_map: dict[str, dict[str, Any]], sids: list[str]) -> dict[str, Any] | None:
    if not all(s in v3_map and v3_map[s].get("label_logprob") for s in sids):
        return None
    n_tok = {"Depressed": 2, "Non-depressed": 3}
    vpred = [int(v3_map[s]["pred"]) for s in sids]
    mean_margin = [
        abs(float(v3_map[s]["label_logprob"]["Depressed"]) - float(v3_map[s]["label_logprob"]["Non-depressed"]))
        for s in sids
    ]
    sum_margin = [
        abs(
            n_tok["Depressed"] * float(v3_map[s]["label_logprob"]["Depressed"])
            - n_tok["Non-depressed"] * float(v3_map[s]["label_logprob"]["Non-depressed"])
        )
        for s in sids
    ]
    return {"pred": vpred, "abs_mean_logodds": mean_margin, "abs_sum_logodds": sum_margin}


def analyze_run(
    name: str,
    phq_map: dict[str, dict[str, Any]],
    v3_map: dict[str, dict[str, Any]] | None = None,
    band: tuple[int, int] = (7, 9),
    train_best_t: int | None = None,
) -> dict[str, Any]:
    sids = sorted(phq_map.keys())
    y = [int(phq_map[s]["label"]) for s in sids]
    tot = [None if phq_map[s].get("phq8_total") is None else float(phq_map[s]["phq8_total"]) for s in sids]
    invalid = [t is None for t in tot]
    p10 = [1 - yi if inv else int(ti >= 10) for yi, ti, inv in zip(y, tot, invalid)]
    lo, hi = band
    keep_idx = [i for i, (ti, inv) in enumerate(zip(tot, invalid)) if inv or not (lo <= ti <= hi)]
    n = len(sids)
    n_keep = len(keep_idx)
    n_abstain = n - n_keep

    full_ev = eval_binary(y, p10)
    band_ev = eval_binary([y[i] for i in keep_idx], [p10[i] for i in keep_idx])

    rand_raw = random_abstention_baseline(y, p10, n_keep, n_draws=10000, seed=0)
    p_rand_mf1, p_rand_risk = random_abstention_exact_p(y, p10, keep_idx)
    rand_summary = {k: v for k, v in rand_raw.items() if not k.startswith("_")}
    rand_summary["empirical_p_mf1_ge_band"] = round(p_rand_mf1, 4)
    rand_summary["empirical_p_risk_le_band"] = round(p_rand_risk, 4)

    sym_conf = [-1.0 if inv else abs(ti - 9.5) for ti, inv in zip(tot, invalid)]
    sym_matched = select_topk_tie_averaged(y, p10, sym_conf, n_keep, n_tie_draws=2000, seed=0)

    discrete_sym = {}
    for s_lo, s_hi in [(9, 10), (8, 11), (7, 12), (6, 13)]:
        km = [i for i, (ti, inv) in enumerate(zip(tot, invalid)) if inv or not (s_lo <= ti <= s_hi)]
        ev = eval_binary([y[i] for i in km], [p10[i] for i in km])
        ev["coverage"] = round(len(km) / n, 4)
        ev["abstained"] = n - len(km)
        discrete_sym[f"[{s_lo},{s_hi}]"] = ev

    err10 = [int(pi != yi) for yi, pi in zip(y, p10)]
    sym_err_auroc = roc_auc_exact(err10, [-c for c in sym_conf])
    rc_sym = risk_coverage_curve(y, p10, sym_conf, min_cov=0.40, seed=0)

    keep_mask = [inv or not (lo <= ti <= hi) for ti, inv in zip(tot, invalid)]
    sym_boot = paired_bootstrap_band_vs_conf(y, p10, keep_mask, p10, sym_conf, n_keep, n_boot=5000, seed=0)
    band_vs_sym = {
        "delta_macro_f1_band_minus_sym": round(band_ev["macro_f1"] - sym_matched["macro_f1"], 4),
        "delta_macro_f1_ci95": sym_boot["delta_mf1_ci95"],
        "delta_macro_f1_p_two_sided": sym_boot["delta_mf1_p_two_sided"],
        "delta_risk_band_minus_sym": round(band_ev["risk"] - sym_matched["risk"], 4),
        "delta_risk_ci95": sym_boot["delta_risk_ci95"],
        "n_boot_valid": sym_boot["n_boot_valid"],
        "band_better_than_sym_mf1": bool(band_ev["macro_f1"] > sym_matched["macro_f1"]),
        "band_lower_risk_than_sym": bool(band_ev["risk"] < sym_matched["risk"]),
    }

    thresh_ctrl = None
    if train_best_t is not None:
        pt = [1 - yi if inv else int(ti >= train_best_t) for yi, ti, inv in zip(y, tot, invalid)]
        thresh_ctrl = {"t": train_best_t, **eval_binary(y, pt)}

    out: dict[str, Any] = {
        "name": name,
        "n": n,
        "invalid": sum(invalid),
        "band": [lo, hi],
        "abstained": n_abstain,
        "decided": n_keep,
        "coverage": round(n_keep / n, 4),
        "full_t10": full_ev,
        "band_decided": band_ev,
        "threshold_shift_ctrl": thresh_ctrl,
        "random_matched": rand_summary,
        "symmetric_abs_tot_minus_9_5_matched": sym_matched,
        "band_vs_symmetric_at_matched_cov": band_vs_sym,
        "symmetric_discrete_bands": discrete_sym,
        "error_auroc_sym_dist": round(sym_err_auroc, 4) if sym_err_auroc is not None else None,
        "rc_curve_symmetric": rc_sym,
    }

    if v3_map is not None:
        lp = logprob_signals(v3_map, sids)
        if lp is not None:
            v3_full = eval_binary(y, lp["pred"])
            v3_err = [int(pi != yi) for yi, pi in zip(y, lp["pred"])]
            v3_block: dict[str, Any] = {"v3_full": v3_full}
            for sig_name in ("abs_mean_logodds", "abs_sum_logodds"):
                conf = lp[sig_name]
                matched_v3 = select_topk_tie_averaged(y, lp["pred"], conf, n_keep, n_tie_draws=2000, seed=0)
                matched_phq = select_topk_tie_averaged(y, p10, conf, n_keep, n_tie_draws=2000, seed=0)
                eau_v3 = roc_auc_exact(v3_err, [-c for c in conf])
                eau_phq = roc_auc_exact(err10, [-c for c in conf])
                rc_v3 = risk_coverage_curve(y, lp["pred"], conf, min_cov=0.40, seed=100)
                boot_v3 = paired_bootstrap_band_vs_conf(y, p10, keep_mask, lp["pred"], conf, n_keep, n_boot=5000, seed=10)
                boot_phq = paired_bootstrap_band_vs_conf(y, p10, keep_mask, p10, conf, n_keep, n_boot=5000, seed=20)
                v3_block[sig_name] = {
                    "matched_on_v3_pred": matched_v3,
                    "band_minus_v3_pred": {
                        "delta_macro_f1": round(band_ev["macro_f1"] - matched_v3["macro_f1"], 4),
                        "delta_macro_f1_ci95": boot_v3["delta_mf1_ci95"],
                        "delta_macro_f1_p_two_sided": boot_v3["delta_mf1_p_two_sided"],
                        "delta_risk": round(band_ev["risk"] - matched_v3["risk"], 4),
                        "delta_risk_ci95": boot_v3["delta_risk_ci95"],
                    },
                    "matched_on_phq8_pred": matched_phq,
                    "band_minus_phq8_pred": {
                        "delta_macro_f1": round(band_ev["macro_f1"] - matched_phq["macro_f1"], 4),
                        "delta_macro_f1_ci95": boot_phq["delta_mf1_ci95"],
                        "delta_macro_f1_p_two_sided": boot_phq["delta_mf1_p_two_sided"],
                        "delta_risk": round(band_ev["risk"] - matched_phq["risk"], 4),
                        "delta_risk_ci95": boot_phq["delta_risk_ci95"],
                    },
                    "error_auroc_on_v3": round(eau_v3, 4) if eau_v3 is not None else None,
                    "error_auroc_on_phq8": round(eau_phq, 4) if eau_phq is not None else None,
                    "rc_curve_on_v3": {
                        "aurc_norm_40_100": rc_v3["aurc_norm_40_100"],
                        "mean_selective_mf1_40_100": rc_v3["mean_selective_mf1_40_100"],
                        "points": rc_v3["points"],
                    },
                }
            out["v3_logprob_baselines"] = v3_block
        else:
            out["v3_logprob_baselines"] = "unavailable (no label_logprob logged)"
    else:
        out["v3_logprob_baselines"] = "unavailable (no v3 logprob file)"

    return out


def run_daic_local(worktrees_root: Path, out_json: Path | None) -> dict[str, Any]:
    paths = {
        "qwen0_traindev": worktrees_root / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_traindev/responses.jsonl",
        "qwen0_test": worktrees_root / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_test/responses.jsonl",
        "kimi0_traindev": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_traindev/responses.jsonl",
        "kimi0_test": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_daic/kimi_responses.jsonl",
        "qwen142_test": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/manyshot_phq8/daic_test47/responses.jsonl",
        "qwen0_v3_test": worktrees_root / "LLM-Depression-feat-qwen-shot-curve-20261129/outputs/shot_curve/n0/responses.jsonl",
        "qwen142_v3_test": worktrees_root / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/full_daic/responses.jsonl",
    }
    maps = {k: load_jsonl_map(p) for k, p in paths.items()}

    res = {
        "dataset": "DAIC-WOZ",
        "band_selection_audit": {
            "qwen0_traindev_142": train_band_selection_audit(list(maps["qwen0_traindev"].values()), "qwen0_traindev_142"),
            "kimi0_traindev_142": train_band_selection_audit(list(maps["kimi0_traindev"].values()), "kimi0_traindev_142"),
            "qwen142_traindev": "NOT AVAILABLE — Qwen142 PHQ-8 was only run on DAIC test47 (no LOO/traindev). Band [7,9] was selected on Qwen0 train+dev 142 and transferred unchanged to Qwen142 and Kimi0.",
        },
        "test47_runs": {
            "qwen0_phq8": analyze_run("DAIC Qwen0 PHQ-8 (zero-shot)", maps["qwen0_test"], maps["qwen0_v3_test"], (7, 9), train_best_t=8),
            "kimi0_phq8": analyze_run("DAIC Kimi0 PHQ-8 (zero-shot)", maps["kimi0_test"], None, (7, 9), train_best_t=9),
            "qwen142_phq8": analyze_run("DAIC Qwen142 PHQ-8 (many-shot, pending advisor approval)", maps["qwen142_test"], maps["qwen142_v3_test"], (7, 9), train_best_t=8),
        },
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2))
    return res


def run_turkish_mn5(mn5_root: Path, out_json: Path | None) -> dict[str, Any]:
    """Run on MN5 only; computes and prints aggregates only (zero transcript/subject output)."""
    e_rub = mn5_root / "experiment_runtime/daic-opus-rubric-20261205"
    fold_csv = mn5_root / "LLM-Depression/outputs/text_embedding_replication/study/fold_assignments.csv"
    fold_map = {
        r["subject_id"]: int(r["fold"])
        for r in csv.DictReader(fold_csv.open())
        if r["dataset"] == "turkish" and r["role"] == "test"
    }

    qwen0_phq = load_jsonl_map(e_rub / "phq8_yesno/tr_03/responses.jsonl")
    kimi0_phq = load_jsonl_map(e_rub / "kimi_phq8_zeroshot/turkish/responses.jsonl")

    v3_qwen0_path = mn5_root / "experiment_runtime/feat-qwen-shot-curve-20261129/tr_n0/responses.jsonl"
    v3_qwen0 = load_jsonl_map(v3_qwen0_path) if v3_qwen0_path.exists() else None

    qwen_many_phq_path = e_rub / "manyshot_phq8/turkish_cv/responses.jsonl"
    qwen_many_phq = load_jsonl_map(qwen_many_phq_path) if qwen_many_phq_path.exists() else None
    v3_qwen_many_path = mn5_root / "experiment_runtime/feat-qwen-manyshot-explain-20261123/full_turkish/responses.jsonl"
    v3_qwen_many = load_jsonl_map(v3_qwen_many_path) if v3_qwen_many_path.exists() else None

    def tr_cv_audit(pmap: dict[str, dict[str, Any]], label: str) -> dict[str, Any]:
        sids = sorted(pmap.keys())
        folds_summary = {}
        for min_cov in (0.80, 0.70):
            chosen_bands = []
            kept_y, kept_p = [], []
            for k in range(5):
                tr_recs = [pmap[s] for s in sids if fold_map[s] != k]
                te_recs = [pmap[s] for s in sids if fold_map[s] == k]
                audit = train_band_selection_audit(tr_recs, f"{label}_fold{k}")
                b = audit["top_bands_touching_9_10"][f"min_cov_{min_cov:.2f}"][0]["band"]
                chosen_bands.append(b)
                for r in te_recs:
                    t = r.get("phq8_total")
                    if t is not None and b[0] <= t <= b[1]:
                        continue
                    kept_y.append(int(r["label"]))
                    kept_p.append(1 - int(r["label"]) if t is None else int(t >= 10))
            ev = eval_binary(kept_y, kept_p)
            ev["coverage"] = round(len(kept_y) / len(sids), 4)
            ev["chosen_bands_per_fold"] = chosen_bands
            folds_summary[f"cv_min_cov_{min_cov:.2f}"] = ev
        return folds_summary

    runs = {
        "qwen0_phq8": analyze_run("TR Qwen0 PHQ-8 (zero-shot, n=120)", qwen0_phq, v3_qwen0, (7, 9), train_best_t=10),
        "kimi0_phq8": analyze_run("TR Kimi0 PHQ-8 (zero-shot, n=120)", kimi0_phq, None, (7, 9), train_best_t=8),
    }
    if qwen_many_phq is not None:
        runs["qwen_many_phq8"] = analyze_run(
            "TR Qwen many-shot PHQ-8 (CV, n=120, violates 12-14 rule — reference only)",
            qwen_many_phq, v3_qwen_many, (7, 9), train_best_t=None,
        )

    res = {
        "dataset": "Turkish (n=120, MN5 aggregates only)",
        "cv_band_selection_audit": {
            "qwen0_phq8": tr_cv_audit(qwen0_phq, "tr_qwen0"),
            "kimi0_phq8": tr_cv_audit(kimi0_phq, "tr_kimi0"),
        },
        "runs": runs,
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["daic", "turkish"], required=True)
    ap.add_argument("--worktrees-root", type=Path, default=Path("/home/emre/Projects/AudioLLM/worktrees"))
    ap.add_argument("--mn5-root", type=Path, default=Path("/gpfs/projects/etur92/ozu647717/AudioLLM"))
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)
    if a.mode == "daic":
        res = run_daic_local(a.worktrees_root, a.out_json)
    else:
        res = run_turkish_mn5(a.mn5_root, a.out_json)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
