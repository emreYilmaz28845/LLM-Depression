#!/usr/bin/env python3
"""Todo #29: Confidence signal comparison (Rule v2 band-first vs train score-bin acc vs
|pred_total - cutoff| vs token |log-odds|) + AURC paired bootstrap + band stability.

Pure Python stdlib (zero external deps, deterministic, seed=0, 0 GPU core-hours).
Modes:
  - --mode daic    : DAIC train+dev (n=142) -> official test (n=47) + bootstrap band stability (B=2000)
  - --mode d3tec   : D3TEC 5-fold CV (n=62, pid 0-14 & all 27) with fold-calibrated cutoff
  - --mode turkish : Turkish 5-fold CV (n=120, MN5 aggregates only; zero text or subject IDs)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

THRESHOLD = 10
PRIMARY_FLOOR = 0.80
COV_POINTS = (0.70, 0.80, 0.90)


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


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def select_best_threshold(y: list[int], tot: list[float | None], t_min: int = 1, t_max: int = 14) -> int:
    valid = [(yi, float(ti)) for yi, ti in zip(y, tot) if ti is not None]
    yv = [a for a, _ in valid]
    tv = [b for _, b in valid]
    best_t = THRESHOLD
    best_key = (-1.0, -999)
    for t in range(t_min, t_max + 1):
        pt = [int(v >= t) for v in tv]
        mf1, *_ = binary_metrics(yv, pt)
        key = (round(mf1, 12), -abs(t - THRESHOLD))
        if key > best_key:
            best_key = key
            best_t = t
    return best_t


def select_band_rule_v2(
    y: list[int],
    tot: list[float | None],
    min_cov: float = PRIMARY_FLOOR,
    threshold: int = THRESHOLD,
) -> dict[str, Any] | None:
    """Rule v2: single contiguous [lo, hi], 0 <= lo <= hi <= 24, maximizing train Macro-F1 s.t. cov >= min_cov."""
    n = len(y)
    if n == 0:
        return None
    best = None
    for lo in range(0, 25):
        for hi in range(lo, 25):
            keep_y: list[int] = []
            keep_p: list[int] = []
            for yi, ti in zip(y, tot):
                if ti is None:
                    continue
                if lo <= ti <= hi:
                    continue
                keep_y.append(yi)
                keep_p.append(int(ti >= threshold))
            cov = len(keep_y) / n
            if cov + 1e-12 < min_cov or len(keep_y) == 0:
                continue
            mf1, pf1, uar, risk, err = binary_metrics(keep_y, keep_p)
            key = (round(mf1, 12), -(hi - lo), cov, -lo)
            if best is None or key > best["_key"]:
                best = {
                    "band": [lo, hi],
                    "coverage": round(cov, 4),
                    "n_keep": len(keep_y),
                    "macro_f1": round(mf1, 4),
                    "risk": round(risk, 4),
                    "_key": key,
                }
    if best is not None:
        del best["_key"]
    return best


def compute_aurc_exact(errors: list[int], conf: list[float]) -> float:
    """Exact tie-averaged Area Under Risk-Coverage Curve (lower is better).

    For each tie block of size m with e errors, every position j in 1..m inside the block
    has expected cumulative error = cum_err_before + j * (e / m).
    """
    n = len(errors)
    if n == 0:
        return 0.0
    groups: dict[float, list[int]] = {}
    for e, c in zip(errors, conf):
        groups.setdefault(float(c), []).append(int(e))
    cum_err = 0.0
    k = 0
    risk_sum = 0.0
    for c in sorted(groups.keys(), reverse=True):
        errs = groups[c]
        m = len(errs)
        e_block = sum(errs)
        rate = e_block / m
        for j in range(1, m + 1):
            k += 1
            risk_sum += (cum_err + j * rate) / k
        cum_err += e_block
    return risk_sum / n


def compute_oracle_aurc(errors: list[int]) -> float:
    sorted_err = sorted(int(e) for e in errors)
    n = len(sorted_err)
    cum = 0
    risk_sum = 0.0
    for k, e in enumerate(sorted_err, 1):
        cum += e
        risk_sum += cum / k
    return risk_sum / n if n else 0.0


def macro_f1_at_coverage_tie_avg(
    y: list[int],
    p: list[int],
    conf: list[float],
    cov: float,
    n_draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    n = len(y)
    n_keep = max(2, min(n, int(round(cov * n))))
    order = sorted(range(n), key=lambda i: conf[i], reverse=True)
    cutoff_val = conf[order[n_keep - 1]]
    strictly_above = [i for i in range(n) if conf[i] > cutoff_val]
    tied = [i for i in range(n) if conf[i] == cutoff_val]
    need = n_keep - len(strictly_above)

    if need == 0 or need == len(tied):
        idx = strictly_above + (tied if need == len(tied) else [])
        mf1, pf1, uar, risk, err = binary_metrics([y[i] for i in idx], [p[i] for i in idx])
        return {
            "target_cov": cov,
            "n_keep": len(idx),
            "actual_cov": round(len(idx) / n, 4),
            "macro_f1": round(mf1, 4),
            "risk": round(risk, 4),
            "has_ties": False,
        }

    rng = random.Random(seed)
    mf1s: list[float] = []
    risks: list[float] = []
    for _ in range(n_draws):
        idx = strictly_above + rng.sample(tied, need)
        mf1, _, _, risk, _ = binary_metrics([y[i] for i in idx], [p[i] for i in idx])
        mf1s.append(mf1)
        risks.append(risk)
    return {
        "target_cov": cov,
        "n_keep": n_keep,
        "actual_cov": round(n_keep / n, 4),
        "macro_f1": round(sum(mf1s) / len(mf1s), 4),
        "risk": round(sum(risks) / len(risks), 4),
        "has_ties": True,
    }


def paired_bootstrap_delta_aurc(
    err_a: list[int],
    conf_a: list[float],
    err_b: list[int],
    conf_b: list[float],
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap of AURC(A) - AURC(B). Negative delta means A is better (lower risk)."""
    n = len(err_a)
    point_a = compute_aurc_exact(err_a, conf_a)
    point_b = compute_aurc_exact(err_b, conf_b)
    point_diff = point_a - point_b
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        ea = [err_a[i] for i in idxs]
        ca = [conf_a[i] for i in idxs]
        eb = [err_b[i] for i in idxs]
        cb = [conf_b[i] for i in idxs]
        diffs.append(compute_aurc_exact(ea, ca) - compute_aurc_exact(eb, cb))
    diffs.sort()
    m = len(diffs)
    p_two = 2.0 * min(sum(1 for d in diffs if d <= 0.0) / m, sum(1 for d in diffs if d >= 0.0) / m)
    return {
        "aurc_a": round(point_a, 4),
        "aurc_b": round(point_b, 4),
        "delta_aurc_a_minus_b": round(point_diff, 4),
        "ci95": [round(percentile(diffs, 0.025), 4), round(percentile(diffs, 0.975), 4)],
        "p_two_sided": round(min(1.0, p_two), 4),
    }


def build_train_bin_acc_map(
    y_tr: list[int], tot_tr: list[float | None], threshold: int = THRESHOLD, prior_weight: float = 2.0
) -> dict[int, float]:
    """Smoothed empirical accuracy P(correct | pred_total = s) on train split (Beta prior at global acc)."""
    valid = [(yi, int(round(ti))) for yi, ti in zip(y_tr, tot_tr) if ti is not None]
    if not valid:
        return {s: 0.5 for s in range(25)}
    global_acc = sum(int(int(s >= threshold) == yi) for yi, s in valid) / len(valid)
    counts: Counter[int] = Counter()
    correct: Counter[int] = Counter()
    for yi, s in valid:
        counts[s] += 1
        if int(s >= threshold) == yi:
            correct[s] += 1
    out: dict[int, float] = {}
    for s in range(25):
        out[s] = (correct[s] + prior_weight * global_acc) / (counts[s] + prior_weight)
    return out


def make_rule_v2_conf(tot: list[float | None], band: tuple[int, int] | None, cutoff: float = 9.5) -> list[float]:
    out: list[float] = []
    for ti in tot:
        if ti is None:
            out.append(-1e9)
        else:
            d = abs(float(ti) - cutoff)
            if band is not None and band[0] <= ti <= band[1]:
                out.append(d)  # deferred first (0..24)
            else:
                out.append(100.0 + d)  # kept first (100..124)
    return out


def make_bin_acc_conf(tot: list[float | None], bin_acc: dict[int, float], cutoff: float = 9.5) -> list[float]:
    out: list[float] = []
    for ti in tot:
        if ti is None:
            out.append(-1e9)
        else:
            s = max(0, min(24, int(round(ti))))
            out.append(bin_acc[s] + 1e-4 * abs(float(ti) - cutoff))
    return out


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


def evaluate_signals_suite(
    y: list[int],
    p_phq: list[int],
    signals: dict[str, tuple[list[int], list[float]]],
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """signals maps signal_name -> (predictions_used, confidence_scores)."""
    err_phq = [int(pi != yi) for yi, pi in zip(y, p_phq)]
    oracle_phq = compute_oracle_aurc(err_phq)
    random_phq = sum(err_phq) / len(err_phq) if err_phq else 0.0

    sig_results: dict[str, Any] = {}
    for idx, (name, (preds, conf)) in enumerate(signals.items()):
        errs = [int(pi != yi) for yi, pi in zip(y, preds)]
        aurc = compute_aurc_exact(errs, conf)
        ora = compute_oracle_aurc(errs)
        rnd = sum(errs) / len(errs) if errs else 0.0
        cov_table = {
            f"{int(c*100)}%": macro_f1_at_coverage_tie_avg(y, preds, conf, c, n_draws=2000, seed=seed + idx)
            for c in COV_POINTS
        }
        sig_results[name] = {
            "full_risk": round(rnd, 4),
            "full_macro_f1": round(binary_metrics(y, preds)[0], 4),
            "aurc": round(aurc, 4),
            "oracle_aurc": round(ora, 4),
            "e_aurc": round(aurc - ora, 4),
            "aurc_gain_vs_random": round(rnd - aurc, 4),
            "coverage_macro_f1": cov_table,
        }

    # Key paired bootstrap comparisons (negative delta_aurc = first signal is better)
    pairs = [
        ("rule_v2_band_first", "dist_cutoff_95"),
        ("rule_v2_band_first", "train_bin_acc"),
        ("train_bin_acc", "dist_cutoff_95"),
        ("rule_v2_band_first", "token_mean_logodds_on_phq"),
        ("dist_cutoff_95", "token_mean_logodds_on_phq"),
        ("train_bin_acc", "token_mean_logodds_on_phq"),
        ("rule_v2_band_first", "token_mean_logodds_on_v3"),
        ("dist_cutoff_95", "token_mean_logodds_on_v3"),
        ("dist_cutoff_95", "dist_cutoff_10"),
    ]
    comparisons: dict[str, Any] = {}
    for p_idx, (a, b) in enumerate(pairs):
        if a in signals and b in signals:
            pa, ca = signals[a]
            pb, cb = signals[b]
            ea = [int(pi != yi) for yi, pi in zip(y, pa)]
            eb = [int(pi != yi) for yi, pi in zip(y, pb)]
            comparisons[f"{a}_minus_{b}"] = paired_bootstrap_delta_aurc(
                ea, ca, eb, cb, n_boot=n_boot, seed=seed + 100 + p_idx
            )

    # Also test each signal vs random (constant confidence)
    vs_random: dict[str, Any] = {}
    const_conf = [0.0] * len(y)
    for p_idx, (name, (preds, conf)) in enumerate(signals.items()):
        errs = [int(pi != yi) for yi, pi in zip(y, preds)]
        vs_random[name] = paired_bootstrap_delta_aurc(
            errs, conf, errs, const_conf, n_boot=n_boot, seed=seed + 300 + p_idx
        )

    return {
        "n": len(y),
        "phq_oracle_aurc": round(oracle_phq, 4),
        "phq_random_aurc": round(random_phq, 4),
        "signals": sig_results,
        "paired_bootstrap_delta_aurc": comparisons,
        "vs_random_bootstrap_delta_aurc": vs_random,
    }


def bootstrap_band_stability(
    y_tr: list[int],
    tot_tr: list[float | None],
    min_cov: float = PRIMARY_FLOOR,
    threshold: int = THRESHOLD,
    n_draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(y_tr)
    band_counts: Counter[tuple[int, int]] = Counter()
    los: list[int] = []
    his: list[int] = []
    widths: list[int] = []
    for _ in range(n_draws):
        idxs = [rng.randrange(n) for _ in range(n)]
        sel = select_band_rule_v2([y_tr[i] for i in idxs], [tot_tr[i] for i in idxs], min_cov=min_cov, threshold=threshold)
        if sel is None:
            continue
        lo, hi = sel["band"]
        band_counts[(lo, hi)] += 1
        los.append(lo)
        his.append(hi)
        widths.append(hi - lo + 1)
    los.sort()
    his.sort()
    widths.sort()
    m = len(los)
    top = [
        {"band": [b[0], b[1]], "count": c, "frac": round(c / m, 4)}
        for b, c in band_counts.most_common(10)
    ]
    lo_counts = {str(k): v for k, v in sorted(Counter(los).items())}
    hi_counts = {str(k): v for k, v in sorted(Counter(his).items())}
    just_below_cutoff = sum(1 for lo, hi in zip(los, his) if 5 <= lo <= 9 and 7 <= hi <= 10) / m if m else 0.0
    near_cutoff_5_11 = sum(1 for lo, hi in zip(los, his) if 5 <= lo <= 10 and 7 <= hi <= 11) / m if m else 0.0
    strictly_below_10 = sum(1 for hi in his if hi <= 9) / m if m else 0.0
    return {
        "n_draws": n_draws,
        "n_valid": m,
        "top_bands": top,
        "lo_summary": {
            "median": percentile([float(x) for x in los], 0.5),
            "iqr": [percentile([float(x) for x in los], 0.25), percentile([float(x) for x in los], 0.75)],
            "min": los[0] if los else None,
            "max": los[-1] if los else None,
            "counts": lo_counts,
        },
        "hi_summary": {
            "median": percentile([float(x) for x in his], 0.5),
            "iqr": [percentile([float(x) for x in his], 0.25), percentile([float(x) for x in his], 0.75)],
            "min": his[0] if his else None,
            "max": his[-1] if his else None,
            "counts": hi_counts,
        },
        "width_median": percentile([float(x) for x in widths], 0.5),
        "frac_lo_5_9_hi_7_10": round(just_below_cutoff, 4),
        "frac_lo_5_10_hi_7_11": round(near_cutoff_5_11, 4),
        "frac_strictly_below_10_hi_le_9": round(strictly_below_10, 4),
    }


def run_daic(worktrees_root: Path, n_boot: int = 5000) -> dict[str, Any]:
    paths = {
        "qwen0_traindev": worktrees_root / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_traindev/responses.jsonl",
        "qwen0_test": worktrees_root / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_test/responses.jsonl",
        "kimi0_traindev": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_traindev/responses.jsonl",
        "kimi0_test": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_daic/kimi_responses.jsonl",
        "qwen0_v3_test": worktrees_root / "LLM-Depression-feat-qwen-shot-curve-20261129/outputs/shot_curve/n0/responses.jsonl",
    }
    maps = {k: load_jsonl_map(p) for k, p in paths.items()}

    def extract(m: dict[str, dict[str, Any]]) -> tuple[list[str], list[int], list[float | None]]:
        sids = sorted(m.keys())
        y = [int(m[s]["label"]) for s in sids]
        tot = [None if m[s].get("phq8_total") is None else float(m[s]["phq8_total"]) for s in sids]
        return sids, y, tot

    out_models: dict[str, Any] = {}
    for mkey, label, tr_key, te_key, v3_key in [
        ("qwen0_phq8", "DAIC Qwen3.8-27B zero-shot PHQ-8", "qwen0_traindev", "qwen0_test", "qwen0_v3_test"),
        ("kimi0_phq8", "DAIC Kimi K3.1 Pro zero-shot PHQ-8", "kimi0_traindev", "kimi0_test", None),
    ]:
        _, y_tr, tot_tr = extract(maps[tr_key])
        sids_te, y_te, tot_te = extract(maps[te_key])
        p_te = [1 - yi if v is None else int(v >= THRESHOLD) for yi, v in zip(y_te, tot_te)]

        sel = select_band_rule_v2(y_tr, tot_tr, min_cov=PRIMARY_FLOOR, threshold=THRESHOLD)
        band = tuple(sel["band"]) if sel else None
        bin_acc = build_train_bin_acc_map(y_tr, tot_tr, threshold=THRESHOLD)

        signals: dict[str, tuple[list[int], list[float]]] = {
            "rule_v2_band_first": (p_te, make_rule_v2_conf(tot_te, band, cutoff=9.5)),
            "train_bin_acc": (p_te, make_bin_acc_conf(tot_te, bin_acc, cutoff=9.5)),
            "dist_cutoff_95": (p_te, [-1e9 if v is None else abs(v - 9.5) for v in tot_te]),
            "dist_cutoff_10": (p_te, [-1e9 if v is None else abs(v - 10.0) for v in tot_te]),
        }
        if v3_key is not None:
            lp = logprob_signals(maps[v3_key], sids_te)
            if lp is not None:
                signals["token_mean_logodds_on_phq"] = (p_te, lp["abs_mean_logodds"])
                signals["token_sum_logodds_on_phq"] = (p_te, lp["abs_sum_logodds"])
                signals["token_mean_logodds_on_v3"] = (lp["pred"], lp["abs_mean_logodds"])
                signals["token_sum_logodds_on_v3"] = (lp["pred"], lp["abs_sum_logodds"])

        suite = evaluate_signals_suite(y_te, p_te, signals, n_boot=n_boot, seed=0)
        stability = bootstrap_band_stability(y_tr, tot_tr, min_cov=PRIMARY_FLOOR, threshold=THRESHOLD, n_draws=2000, seed=0)

        out_models[mkey] = {
            "label": label,
            "train_source": str(paths[tr_key]),
            "test_source": str(paths[te_key]),
            "rule_v2_band": list(band) if band else None,
            "confidence_comparison": suite,
            "band_stability_bootstrap_2000": stability,
        }

    return {
        "mode": "daic",
        "dataset": "DAIC-WOZ (train+dev n=142 -> official test n=47)",
        "rationale_entropy_status": "skipped (no per-token rationale logprobs saved in responses.jsonl)",
        "models": out_models,
    }


def run_d3tec(worktrees_root: Path, n_boot: int = 5000) -> dict[str, Any]:
    base = worktrees_root / "LLM-Depression-feat-d3tec-band-check-20261216/outputs/d3tec_band_check/mn5_run_50221585"
    out_arms: dict[str, Any] = {}
    for arm in ("d3tec_p0_14", "d3tec_all27"):
        m = load_jsonl_map(base / arm / "responses.jsonl")
        sids = sorted(m.keys())
        y = [int(m[s]["label"]) for s in sids]
        tot = [None if m[s].get("item_total") is None else float(m[s]["item_total"]) for s in sids]
        folds = [int(m[s]["fold"]) for s in sids]

        # Out-of-fold calibrated threshold t*, Rule v2 band, and train bin accuracy
        chosen_ts: list[int] = []
        chosen_bands_80: list[list[int] | None] = []
        p_cal = [0] * len(sids)
        conf_rule_v2 = [0.0] * len(sids)
        conf_bin_acc = [0.0] * len(sids)
        conf_dist = [0.0] * len(sids)

        for k in sorted(set(folds)):
            tr_idx = [i for i, f in enumerate(folds) if f != k]
            te_idx = [i for i, f in enumerate(folds) if f == k]
            y_tr = [y[i] for i in tr_idx]
            tot_tr = [tot[i] for i in tr_idx]
            t_star = select_best_threshold(y_tr, tot_tr, t_min=1, t_max=10)
            chosen_ts.append(t_star)
            sel = select_band_rule_v2(y_tr, tot_tr, min_cov=PRIMARY_FLOOR, threshold=t_star)
            band = tuple(sel["band"]) if sel else None
            chosen_bands_80.append(list(band) if band else None)
            bacc = build_train_bin_acc_map(y_tr, tot_tr, threshold=t_star)
            cut = t_star - 0.5
            for i in te_idx:
                v = tot[i]
                p_cal[i] = 1 - y[i] if v is None else int(v >= t_star)
                if v is None:
                    conf_rule_v2[i] = conf_bin_acc[i] = conf_dist[i] = -1e9
                else:
                    d = abs(v - cut)
                    conf_dist[i] = d
                    conf_rule_v2[i] = d if (band and band[0] <= v <= band[1]) else (100.0 + d)
                    s_int = max(0, min(24, int(round(v))))
                    conf_bin_acc[i] = bacc[s_int] + 1e-4 * d

        signals = {
            "rule_v2_band_first": (p_cal, conf_rule_v2),
            "train_bin_acc": (p_cal, conf_bin_acc),
            "dist_cutoff_95": (p_cal, conf_dist),
        }
        suite = evaluate_signals_suite(y, p_cal, signals, n_boot=n_boot, seed=0)
        out_arms[arm] = {
            "source": str(base / arm / "responses.jsonl"),
            "fold_calibrated_thresholds": chosen_ts,
            "fold_rule_v2_bands_080": chosen_bands_80,
            "confidence_comparison": suite,
        }
    return {
        "mode": "d3tec",
        "dataset": "D3TEC (n=62, 5-fold CV, Qwen3.8-27B zero-shot PHQ-8, fold-calibrated cutoff)",
        "arms": out_arms,
    }


def run_turkish_mn5(mn5_root: Path, n_boot: int = 5000) -> dict[str, Any]:
    """Run on MN5 only; returns aggregate metrics and per-fold bands only (zero text or subject IDs)."""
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

    out_models: dict[str, Any] = {}
    for mkey, label, pmap, v3_map in [
        ("qwen0_phq8", "TR Qwen3.8-27B zero-shot PHQ-8 (n=120, 5-fold CV)", qwen0_phq, v3_qwen0),
        ("kimi0_phq8", "TR Kimi K3.1 Pro zero-shot PHQ-8 (n=120, 5-fold CV)", kimi0_phq, None),
    ]:
        sids = sorted(pmap.keys())
        y = [int(pmap[s]["label"]) for s in sids]
        tot = [None if pmap[s].get("phq8_total") is None else float(pmap[s]["phq8_total"]) for s in sids]
        folds = [fold_map[s] for s in sids]
        p10 = [1 - yi if v is None else int(v >= THRESHOLD) for yi, v in zip(y, tot)]

        bands_by_floor: dict[str, list[list[int] | None]] = {}
        for fl in (0.85, 0.80, 0.75):
            fb: list[list[int] | None] = []
            for k in range(5):
                tr_idx = [i for i, f in enumerate(folds) if f != k]
                sel = select_band_rule_v2([y[i] for i in tr_idx], [tot[i] for i in tr_idx], min_cov=fl, threshold=THRESHOLD)
                fb.append(sel["band"] if sel else None)
            bands_by_floor[f"{fl:.2f}"] = fb

        # Out-of-fold confidence scores for Rule v2 (cov >= 0.80) and train_bin_acc
        conf_rule_v2 = [0.0] * len(sids)
        conf_bin_acc = [0.0] * len(sids)
        for k in range(5):
            tr_idx = [i for i, f in enumerate(folds) if f != k]
            te_idx = [i for i, f in enumerate(folds) if f == k]
            band_list = bands_by_floor["0.80"][k]
            band = (band_list[0], band_list[1]) if band_list else None
            bacc = build_train_bin_acc_map([y[i] for i in tr_idx], [tot[i] for i in tr_idx], threshold=THRESHOLD)
            for i in te_idx:
                v = tot[i]
                if v is None:
                    conf_rule_v2[i] = conf_bin_acc[i] = -1e9
                else:
                    d = abs(v - 9.5)
                    conf_rule_v2[i] = d if (band and band[0] <= v <= band[1]) else (100.0 + d)
                    s_int = max(0, min(24, int(round(v))))
                    conf_bin_acc[i] = bacc[s_int] + 1e-4 * d

        signals: dict[str, tuple[list[int], list[float]]] = {
            "rule_v2_band_first": (p10, conf_rule_v2),
            "train_bin_acc": (p10, conf_bin_acc),
            "dist_cutoff_95": (p10, [-1e9 if v is None else abs(v - 9.5) for v in tot]),
            "dist_cutoff_10": (p10, [-1e9 if v is None else abs(v - 10.0) for v in tot]),
        }
        if v3_map is not None:
            lp = logprob_signals(v3_map, sids)
            if lp is not None:
                signals["token_mean_logodds_on_phq"] = (p10, lp["abs_mean_logodds"])
                signals["token_sum_logodds_on_phq"] = (p10, lp["abs_sum_logodds"])
                signals["token_mean_logodds_on_v3"] = (lp["pred"], lp["abs_mean_logodds"])
                signals["token_sum_logodds_on_v3"] = (lp["pred"], lp["abs_sum_logodds"])

        suite = evaluate_signals_suite(y, p10, signals, n_boot=n_boot, seed=0)
        out_models[mkey] = {
            "label": label,
            "fold_rule_v2_bands_by_floor": bands_by_floor,
            "confidence_comparison": suite,
        }

    return {
        "mode": "turkish",
        "dataset": "Turkish (n=120, 5-fold patient-grouped CV, MN5 aggregates only — zero text or subject IDs)",
        "rationale_entropy_status": "skipped (no per-token rationale logprobs saved in responses.jsonl)",
        "models": out_models,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["daic", "d3tec", "turkish"], required=True)
    ap.add_argument("--worktrees-root", type=Path, default=Path("/home/emre/Projects/AudioLLM/worktrees"))
    ap.add_argument("--mn5-root", type=Path, default=Path("/gpfs/projects/etur92/ozu647717/AudioLLM"))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)
    if a.mode == "daic":
        res = run_daic(a.worktrees_root, n_boot=a.n_boot)
    elif a.mode == "d3tec":
        res = run_d3tec(a.worktrees_root, n_boot=a.n_boot)
    else:
        res = run_turkish_mn5(a.mn5_root, n_boot=a.n_boot)
    txt = json.dumps(res, indent=2)
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
