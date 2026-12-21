#!/usr/bin/env python3
"""SB #14: Own-train reject-band selection (Rule v2 + sensitivities), paired bootstrap CIs,
reselection stability, Wilson intervals, and Turkish 5-fold fold-internal selection.

Pure Python stdlib (zero external deps, deterministic, seed=0, 0 GPU core-hours).
Supports:
  - --mode daic    : DAIC train+dev (n=142) selection -> test (n=47) evaluation + #7a proximity
  - --mode turkish : Turkish 5-fold CV (n=120, MN5 aggregates only; never prints text/IDs)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

THRESHOLD = 10
COVERAGE_FLOORS = (0.90, 0.85, 0.80, 0.75, 0.70)
PRIMARY_FLOOR = 0.80
RISK_TARGETS = (0.05, 0.10, 0.15)
PRIMARY_RISK_TARGET = 0.10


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


def eval_binary_counts(y: list[int], p: list[int]) -> dict[str, Any]:
    n = len(y)
    if n == 0:
        return {
            "n": 0, "macro_f1": None, "pos_f1": None, "uar": None,
            "acc": None, "risk": None, "errors": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
        }
    tp = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 1)
    fp = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 1)
    fn = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 0)
    tn = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 0)
    mf1, pf1, uar, risk, err = binary_metrics(y, p)
    return {
        "n": n,
        "macro_f1": round(mf1, 4),
        "pos_f1": round(pf1, 4),
        "uar": round(uar, 4),
        "acc": round(1.0 - risk, 4),
        "risk": round(risk, 4),
        "errors": err,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """95% Wilson score binomial confidence interval for k / n."""
    if n <= 0:
        return None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def roc_auc_exact(y_bin: list[int], scores: list[float]) -> float | None:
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


def mannwhitney_less_p(xs: list[float], ys: list[float]) -> float | None:
    """One-sided Mann-Whitney U p-value for H1: xs < ys (normal approx with tie correction)."""
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return None
    # Try scipy for exact consistency with #7 if installed, else pure-stdlib tie-corrected normal approx.
    try:
        from scipy.stats import mannwhitneyu  # type: ignore
        return round(float(mannwhitneyu(xs, ys, alternative="less").pvalue), 6)
    except Exception:
        pass
    combined = [(v, 0) for v in xs] + [(v, 1) for v in ys]
    combined.sort(key=lambda t: t[0])
    n = n1 + n2
    ranks = [0.0] * n
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_sum += t * (t * t - 1)
        i = j + 1
    r1 = sum(r for r, (_, grp) in zip(ranks, combined) if grp == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = (n1 * n2 / 12.0) * ((n + 1) - tie_sum / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0.0:
        return 1.0
    z = (u1 - mu + 0.5) / math.sqrt(var)
    p = 0.5 * math.erfc(-z / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p)), 6)


def select_best_threshold(y: list[int], tot: list[float | None]) -> dict[str, Any]:
    """Select full-coverage binary threshold t in 4..14 maximizing train Macro-F1."""
    valid_idx = [i for i, v in enumerate(tot) if v is not None]
    yv = [y[i] for i in valid_idx]
    tv = [float(tot[i]) for i in valid_idx]
    best = None
    for t in range(4, 15):
        pt = [int(v >= t) for v in tv]
        mf1, pf1, uar, risk, err = binary_metrics(yv, pt)
        cand = {
            "t": t,
            "macro_f1": round(mf1, 4),
            "pos_f1": round(pf1, 4),
            "uar": round(uar, 4),
            "risk": round(risk, 4),
            "errors": err,
            "_key": (round(mf1, 12), -abs(t - THRESHOLD)),
        }
        if best is None or cand["_key"] > best["_key"]:
            best = cand
    assert best is not None
    del best["_key"]
    return best


def select_band_max_f1(
    y: list[int],
    tot: list[float | None],
    min_cov: float,
    family: str = "free",
    allow_empty_deferral: bool = False,
) -> dict[str, Any] | None:
    """Select a single contiguous band [lo, hi] maximizing train Macro-F1 s.t. cov >= min_cov.

    Families:
      - "free"        : 0 <= lo <= hi <= 24 (Rule v2, primary)
      - "touch_9_10"  : 0 <= lo <= 10 and 9 <= hi <= 24 (Rule v1, sensitivity)
      - "symmetric"   : discrete symmetric bands [9,10], [8,11], [7,12], [6,13]
    Tie-breakers: higher macro_f1, narrower width, higher coverage, smaller lo.
    """
    n = len(y)
    if n == 0:
        return None
    valid_n = sum(1 for v in tot if v is not None)

    if family == "free":
        pairs = [(lo, hi) for lo in range(0, 25) for hi in range(lo, 25)]
    elif family == "touch_9_10":
        pairs = [(lo, hi) for lo in range(0, 11) for hi in range(max(lo, 9), 25)]
    elif family == "symmetric":
        pairs = [(9, 10), (8, 11), (7, 12), (6, 13)]
    else:
        raise ValueError(f"Unknown band family: {family}")

    best = None
    best_key = None
    for lo, hi in pairs:
        keep_idx = [i for i, v in enumerate(tot) if v is not None and not (lo <= v <= hi)]
        n_keep = len(keep_idx)
        if n_keep == 0:
            continue
        if not allow_empty_deferral and n_keep == valid_n:
            continue
        cov = n_keep / n
        if cov + 1e-12 < min_cov:
            continue
        yk = [y[i] for i in keep_idx]
        pk = [int(float(tot[i]) >= THRESHOLD) for i in keep_idx]
        mf1, pf1, uar, risk, err = binary_metrics(yk, pk)
        key = (round(mf1, 12), -(hi - lo + 1), round(cov, 12), -lo)
        if best_key is None or key > best_key:
            best_key = key
            best = {
                "band": [lo, hi],
                "width": hi - lo + 1,
                "n_total": n,
                "n_kept": n_keep,
                "abstained": n - n_keep,
                "coverage": round(cov, 4),
                "macro_f1": round(mf1, 4),
                "pos_f1": round(pf1, 4),
                "uar": round(uar, 4),
                "risk": round(risk, 4),
                "errors": err,
            }
    return best


def select_band_risk_target(
    y: list[int],
    tot: list[float | None],
    target: float,
) -> dict[str, Any] | None:
    """Rule from commit 1e07e46 (sensitivity): max coverage s.t. train risk <= target."""
    n = len(y)
    valid_idx = [i for i, v in enumerate(tot) if v is not None]
    yv = [y[i] for i in valid_idx]
    pv = [int(float(tot[i]) >= THRESHOLD) for i in valid_idx]
    mf1, pf1, uar, risk, err = binary_metrics(yv, pv)
    if risk <= target:
        return {
            "band": None,
            "width": 0,
            "n_total": n,
            "n_kept": len(valid_idx),
            "abstained": n - len(valid_idx),
            "coverage": round(len(valid_idx) / n, 4),
            "macro_f1": round(mf1, 4),
            "pos_f1": round(pf1, 4),
            "uar": round(uar, 4),
            "risk": round(risk, 4),
            "errors": err,
        }
    best = None
    best_key = None
    for lo in range(0, 25):
        for hi in range(lo, 25):
            keep_idx = [i for i, v in enumerate(tot) if v is not None and not (lo <= v <= hi)]
            n_keep = len(keep_idx)
            if n_keep in (0, len(valid_idx)):
                continue
            yk = [y[i] for i in keep_idx]
            pk = [int(float(tot[i]) >= THRESHOLD) for i in keep_idx]
            mf1, pf1, uar, risk, err = binary_metrics(yk, pk)
            if risk > target:
                continue
            cov = n_keep / n
            key = (-round(cov, 12), round(risk, 12), hi - lo, lo)
            if best_key is None or key < best_key:
                best_key = key
                best = {
                    "band": [lo, hi],
                    "width": hi - lo + 1,
                    "n_total": n,
                    "n_kept": n_keep,
                    "abstained": n - n_keep,
                    "coverage": round(cov, 4),
                    "macro_f1": round(mf1, 4),
                    "pos_f1": round(pf1, 4),
                    "uar": round(uar, 4),
                    "risk": round(risk, 4),
                    "errors": err,
                }
    return best


def eval_band_on_split(y: list[int], tot: list[float | None], band: tuple[int, int] | None) -> dict[str, Any]:
    n = len(y)
    keep_idx = [
        i for i, v in enumerate(tot)
        if v is not None and (band is None or not (band[0] <= v <= band[1]))
    ]
    yk = [y[i] for i in keep_idx]
    pk = [int(float(tot[i]) >= THRESHOLD) for i in keep_idx]
    ev = eval_binary_counts(yk, pk)
    n_keep = len(keep_idx)
    ev["n_total"] = n
    ev["n_missing_total"] = sum(1 for v in tot if v is None)
    ev["band"] = list(band) if band is not None else None
    ev["abstained"] = n - n_keep
    ev["coverage"] = round(n_keep / n, 4) if n else None
    ev["coverage_wilson95"] = wilson_ci(n_keep, n)
    ev["risk_wilson95"] = wilson_ci(ev["errors"], n_keep) if n_keep else None
    return ev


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
    n = len(y)
    if n_keep >= n:
        res = eval_binary_counts(y, p)
        res["tie_boundary"] = False
        return res
    order = sorted(range(n), key=lambda i: (-conf[i], i))
    cutoff_val = conf[order[n_keep - 1]]
    strictly_above = [i for i in range(n) if conf[i] > cutoff_val]
    tied = [i for i in range(n) if conf[i] == cutoff_val]
    need_from_tied = n_keep - len(strictly_above)
    if need_from_tied == len(tied):
        keep_idx = strictly_above + tied
        res = eval_binary_counts([y[i] for i in keep_idx], [p[i] for i in keep_idx])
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
        "errors_mean": round(sum(errs) / n_tie_draws, 2),
        "tie_boundary": True,
        "tied_count": len(tied),
        "need_from_tied": need_from_tied,
    }


def paired_bootstrap_masks(
    y: list[int],
    p_a: list[int],
    mask_a: list[bool],
    p_b: list[int],
    mask_b: list[bool] | None = None,
    conf_b: list[float] | None = None,
    n_keep_b: int | None = None,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired subject-level bootstrap of (A - B).

    Either pass a fixed `mask_b` (e.g. full-coverage threshold shift or no-band)
    OR pass `(conf_b, n_keep_b)` so boundary tie-break uncertainty is propagated.
    """
    n = len(y)
    has_ties = False
    strictly_above: list[int] = []
    tied: list[int] = []
    need_from_tied = 0
    fixed_b = [True] * n

    if mask_b is not None:
        fixed_b = mask_b
    elif conf_b is not None and n_keep_b is not None:
        if n_keep_b >= n:
            fixed_b = [True] * n
        else:
            order = sorted(range(n), key=lambda i: (-conf_b[i], i))
            cutoff_val = conf_b[order[n_keep_b - 1]]
            strictly_above = [i for i in range(n) if conf_b[i] > cutoff_val]
            tied = [i for i in range(n) if conf_b[i] == cutoff_val]
            need_from_tied = n_keep_b - len(strictly_above)
            has_ties = need_from_tied < len(tied)
            if not has_ties:
                fixed_b = [False] * n
                for i in strictly_above + tied:
                    fixed_b[i] = True
    else:
        raise ValueError("Provide either mask_b or (conf_b, n_keep_b)")

    rng = random.Random(seed)
    mf1_diffs: list[float] = []
    risk_diffs: list[float] = []
    for _ in range(n_boot):
        if has_ties:
            chosen = rng.sample(tied, need_from_tied)
            mb = [False] * n
            for i in strictly_above:
                mb[i] = True
            for i in chosen:
                mb[i] = True
        else:
            mb = fixed_b

        ya, pa, yb, pb = [], [], [], []
        for _ in range(n):
            idx = rng.randrange(n)
            if mask_a[idx]:
                ya.append(y[idx])
                pa.append(p_a[idx])
            if mb[idx]:
                yb.append(y[idx])
                pb.append(p_b[idx])
        if len(set(ya)) < 2 or len(set(yb)) < 2:
            continue
        mf1_a, _, _, risk_a, _ = binary_metrics(ya, pa)
        mf1_b, _, _, risk_b, _ = binary_metrics(yb, pb)
        mf1_diffs.append(mf1_a - mf1_b)
        risk_diffs.append(risk_a - risk_b)

    mf1_diffs.sort()
    risk_diffs.sort()
    m = len(mf1_diffs)
    p_two_mf1 = (
        2.0 * min(sum(1 for d in mf1_diffs if d <= 0.0) / m, sum(1 for d in mf1_diffs if d >= 0.0) / m)
        if m else 1.0
    )
    p_two_risk = (
        2.0 * min(sum(1 for d in risk_diffs if d <= 0.0) / m, sum(1 for d in risk_diffs if d >= 0.0) / m)
        if m else 1.0
    )
    return {
        "n_boot": n_boot,
        "n_boot_valid": m,
        "delta_mf1_ci95": [round(percentile(mf1_diffs, 0.025), 4), round(percentile(mf1_diffs, 0.975), 4)],
        "delta_mf1_p_two_sided": round(min(1.0, p_two_mf1), 4),
        "delta_risk_ci95": [round(percentile(risk_diffs, 0.025), 4), round(percentile(risk_diffs, 0.975), 4)],
        "delta_risk_p_two_sided": round(min(1.0, p_two_risk), 4),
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


def compare_mask_against_baselines(
    name: str,
    sids: list[str],
    y: list[int],
    tot: list[float | None],
    keep_mask: list[bool],
    p_thresh_ctrl: list[int] | None,
    thresh_ctrl_label: str | None,
    v3_map: dict[str, dict[str, Any]] | None = None,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare a decided subset (`keep_mask`) on PHQ-8 predictions against all baselines."""
    n = len(sids)
    invalid = [v is None for v in tot]
    p10 = [1 - yi if inv else int(float(ti) >= THRESHOLD) for yi, ti, inv in zip(y, tot, invalid)]
    keep_idx = [i for i, k in enumerate(keep_mask) if k]
    n_keep = len(keep_idx)

    full_ev = eval_binary_counts(y, p10)
    band_ev = eval_binary_counts([y[i] for i in keep_idx], [p10[i] for i in keep_idx])
    band_ev["n_total"] = n
    band_ev["abstained"] = n - n_keep
    band_ev["coverage"] = round(n_keep / n, 4)
    band_ev["coverage_wilson95"] = wilson_ci(n_keep, n)
    band_ev["risk_wilson95"] = wilson_ci(band_ev["errors"], n_keep) if n_keep else None

    # 1. Band vs full (no abstention)
    boot_full = paired_bootstrap_masks(y, p10, keep_mask, p10, mask_b=[True] * n, n_boot=n_boot, seed=seed)
    vs_full = {
        "delta_macro_f1": round(band_ev["macro_f1"] - full_ev["macro_f1"], 4),
        "delta_macro_f1_ci95": boot_full["delta_mf1_ci95"],
        "delta_macro_f1_p_two_sided": boot_full["delta_mf1_p_two_sided"],
        "delta_risk": round(band_ev["risk"] - full_ev["risk"], 4),
        "delta_risk_ci95": boot_full["delta_risk_ci95"],
    }

    # 2. Random abstention at matched coverage
    rand_raw = random_abstention_baseline(y, p10, n_keep, n_draws=10000, seed=seed)
    p_rand_mf1, p_rand_risk = random_abstention_exact_p(y, p10, keep_idx)
    rand_summary = {k: v for k, v in rand_raw.items() if not k.startswith("_")}
    rand_summary["delta_macro_f1_band_minus_rand"] = round(band_ev["macro_f1"] - rand_summary["macro_f1_mean"], 4)
    rand_summary["empirical_p_mf1_ge_band"] = round(p_rand_mf1, 4)
    rand_summary["empirical_p_risk_le_band"] = round(p_rand_risk, 4)

    # 3. Symmetric |tot - 9.5| at matched coverage
    sym_conf = [-1.0 if inv else abs(float(ti) - 9.5) for ti, inv in zip(tot, invalid)]
    sym_matched = select_topk_tie_averaged(y, p10, sym_conf, n_keep, n_tie_draws=2000, seed=seed)
    boot_sym = paired_bootstrap_masks(
        y, p10, keep_mask, p10, conf_b=sym_conf, n_keep_b=n_keep, n_boot=n_boot, seed=seed + 1
    )
    vs_sym = {
        "matched_sym": sym_matched,
        "delta_macro_f1": round(band_ev["macro_f1"] - sym_matched["macro_f1"], 4),
        "delta_macro_f1_ci95": boot_sym["delta_mf1_ci95"],
        "delta_macro_f1_p_two_sided": boot_sym["delta_mf1_p_two_sided"],
        "delta_risk": round(band_ev["risk"] - sym_matched["risk"], 4),
        "delta_risk_ci95": boot_sym["delta_risk_ci95"],
    }

    # 4. Threshold-shift control (100% coverage)
    vs_thresh = None
    if p_thresh_ctrl is not None:
        t_ev = eval_binary_counts(y, p_thresh_ctrl)
        boot_t = paired_bootstrap_masks(y, p10, keep_mask, p_thresh_ctrl, mask_b=[True] * n, n_boot=n_boot, seed=seed + 2)
        vs_thresh = {
            "label": thresh_ctrl_label,
            "full_thresh_ctrl": t_ev,
            "delta_macro_f1": round(band_ev["macro_f1"] - t_ev["macro_f1"], 4),
            "delta_macro_f1_ci95": boot_t["delta_mf1_ci95"],
            "delta_macro_f1_p_two_sided": boot_t["delta_mf1_p_two_sided"],
            "delta_risk": round(band_ev["risk"] - t_ev["risk"], 4),
            "delta_risk_ci95": boot_t["delta_risk_ci95"],
        }

    # 5. Single-label v3 |log-odds| at matched coverage (where available)
    vs_v3: Any = "unavailable"
    if v3_map is not None:
        lp = logprob_signals(v3_map, sids)
        if lp is not None:
            v3_block: dict[str, Any] = {"v3_full": eval_binary_counts(y, lp["pred"])}
            for off, sig_name in enumerate(("abs_mean_logodds", "abs_sum_logodds")):
                conf = lp[sig_name]
                matched_v3 = select_topk_tie_averaged(y, lp["pred"], conf, n_keep, n_tie_draws=2000, seed=seed)
                matched_phq = select_topk_tie_averaged(y, p10, conf, n_keep, n_tie_draws=2000, seed=seed)
                boot_v3 = paired_bootstrap_masks(
                    y, p10, keep_mask, lp["pred"], conf_b=conf, n_keep_b=n_keep, n_boot=n_boot, seed=seed + 10 + off
                )
                boot_phq = paired_bootstrap_masks(
                    y, p10, keep_mask, p10, conf_b=conf, n_keep_b=n_keep, n_boot=n_boot, seed=seed + 20 + off
                )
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
                }
            vs_v3 = v3_block

    return {
        "name": name,
        "n": n,
        "full_t10": full_ev,
        "band_decided": band_ev,
        "vs_full_t10": vs_full,
        "vs_random_matched": rand_summary,
        "vs_symmetric_matched": vs_sym,
        "vs_threshold_shift_ctrl": vs_thresh,
        "vs_v3_logprob_matched": vs_v3,
    }


def bootstrap_reselection_stability(
    y_tr: list[int],
    tot_tr: list[float | None],
    y_te: list[int],
    tot_te: list[float | None],
    min_cov: float = PRIMARY_FLOOR,
    family: str = "free",
    n_draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap train+dev participants and rerun the exact band search in each draw (#15 recommendation)."""
    rng = random.Random(seed)
    n_tr = len(y_tr)
    band_counts: Counter[str] = Counter()
    infeasible = 0
    te_mf1s: list[float] = []
    te_covs: list[float] = []
    te_risks: list[float] = []

    for _ in range(n_draws):
        idx = [rng.randrange(n_tr) for _ in range(n_tr)]
        yb = [y_tr[i] for i in idx]
        tb = [tot_tr[i] for i in idx]
        sel = select_band_max_f1(yb, tb, min_cov=min_cov, family=family)
        if sel is None:
            infeasible += 1
            band_counts["NONE"] += 1
            continue
        b = tuple(sel["band"])
        band_counts[f"[{b[0]},{b[1]}]"] += 1
        ev = eval_band_on_split(y_te, tot_te, b)
        if ev["macro_f1"] is not None:
            te_mf1s.append(ev["macro_f1"])
            te_covs.append(ev["coverage"])
            te_risks.append(ev["risk"])

    te_mf1s.sort()
    te_covs.sort()
    te_risks.sort()
    top_bands = [
        {"band": k, "count": v, "frac": round(v / n_draws, 4)}
        for k, v in band_counts.most_common(10)
    ]
    return {
        "n_draws": n_draws,
        "family": family,
        "min_cov": min_cov,
        "infeasible_count": infeasible,
        "infeasible_frac": round(infeasible / n_draws, 4),
        "unique_bands": len(band_counts),
        "top_bands": top_bands,
        "test_macro_f1_mean": round(sum(te_mf1s) / len(te_mf1s), 4) if te_mf1s else None,
        "test_macro_f1_p025_p975": [round(percentile(te_mf1s, 0.025), 4), round(percentile(te_mf1s, 0.975), 4)] if te_mf1s else None,
        "test_coverage_mean": round(sum(te_covs) / len(te_covs), 4) if te_covs else None,
        "test_risk_mean": round(sum(te_risks) / len(te_risks), 4) if te_risks else None,
    }


def load_daic_test_gold(csv_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            out[str(r["Participant_ID"]).strip()] = {
                "score": float(r["PHQ_Score"]),
                "y": int(float(r["PHQ_Binary"])),
            }
    return out


def gold_proximity_7a(
    gold: dict[str, dict[str, Any]],
    pred_map: dict[str, dict[str, Any]],
    band: tuple[int, int],
    cutoff: float = 10.0,
    border_lo: float = 7.0,
    border_hi: float = 12.0,
) -> dict[str, Any]:
    """Recompute #7a gold proximity to cutoff 10 for a given own band."""
    sids = sorted(set(gold) & set(pred_map))
    lo, hi = band
    ab = [s for s in sids if pred_map[s].get("phq8_total") is not None and lo <= pred_map[s]["phq8_total"] <= hi]
    de = [s for s in sids if s not in ab]
    ab_dist = [abs(gold[s]["score"] - cutoff) for s in ab]
    de_dist = [abs(gold[s]["score"] - cutoff) for s in de]
    ab_err = sum(int(pred_map[s]["phq8_total"] >= 10) != gold[s]["y"] for s in ab)
    de_err = sum(int(pred_map[s]["phq8_total"] >= 10) != gold[s]["y"] for s in de)
    return {
        "n": len(sids),
        "band": [lo, hi],
        "abstained": len(ab),
        "decided": len(de),
        "coverage": round(len(de) / len(sids), 4),
        "dist_to_cutoff_abstained_mean": round(sum(ab_dist) / len(ab_dist), 4) if ab_dist else None,
        "dist_to_cutoff_decided_mean": round(sum(de_dist) / len(de_dist), 4) if de_dist else None,
        "mannwhitney_p_less": mannwhitney_less_p(ab_dist, de_dist),
        "in_gold_7_12_abstained": sum(border_lo <= gold[s]["score"] <= border_hi for s in ab),
        "in_gold_7_12_abstained_pct": round(100.0 * sum(border_lo <= gold[s]["score"] <= border_hi for s in ab) / len(ab), 1) if ab else None,
        "in_gold_7_12_decided": sum(border_lo <= gold[s]["score"] <= border_hi for s in de),
        "in_gold_7_12_decided_pct": round(100.0 * sum(border_lo <= gold[s]["score"] <= border_hi for s in de) / len(de), 1) if de else None,
        "error_rate_abstained": round(ab_err / len(ab), 4) if ab else None,
        "error_rate_decided": round(de_err / len(de), 4) if de else None,
        "errors_abstained": ab_err,
        "errors_decided": de_err,
    }


def run_daic_local(worktrees_root: Path, gold_csv: Path | None, out_json: Path | None, n_boot: int = 5000) -> dict[str, Any]:
    paths = {
        "qwen0_traindev": worktrees_root / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_traindev/responses.jsonl",
        "qwen0_test": worktrees_root / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_test/responses.jsonl",
        "kimi0_traindev": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_traindev/responses.jsonl",
        "kimi0_test": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_daic/kimi_responses.jsonl",
        "qwen142_test": worktrees_root / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/manyshot_phq8/daic_test47/responses.jsonl",
        "qwen0_v3_test": worktrees_root / "LLM-Depression-feat-qwen-shot-curve-20261129/outputs/shot_curve/n0/responses.jsonl",
    }
    maps = {k: load_jsonl_map(p) for k, p in paths.items()}
    gold = load_daic_test_gold(gold_csv) if (gold_csv and gold_csv.exists()) else None

    def extract(m: dict[str, dict[str, Any]]) -> tuple[list[str], list[int], list[float | None]]:
        sids = sorted(m.keys())
        y = [int(m[s]["label"]) for s in sids]
        tot = [None if m[s].get("phq8_total") is None else float(m[s]["phq8_total"]) for s in sids]
        return sids, y, tot

    models_out: dict[str, Any] = {}
    for model_key, label, tr_key, te_key, v3_key in [
        ("qwen0_phq8", "DAIC Qwen0 PHQ-8 (zero-shot)", "qwen0_traindev", "qwen0_test", "qwen0_v3_test"),
        ("kimi0_phq8", "DAIC Kimi0 PHQ-8 (zero-shot)", "kimi0_traindev", "kimi0_test", None),
    ]:
        _, y_tr, tot_tr = extract(maps[tr_key])
        sids_te, y_te, tot_te = extract(maps[te_key])
        best_t = select_best_threshold(y_tr, tot_tr)
        p_t_te = [1 - yi if v is None else int(v >= best_t["t"]) for yi, v in zip(y_te, tot_te)]

        # Rule v2 (free contiguous) across coverage floors
        free_by_floor: dict[str, Any] = {}
        for fl in COVERAGE_FLOORS:
            sel = select_band_max_f1(y_tr, tot_tr, min_cov=fl, family="free")
            te_ev = eval_band_on_split(y_te, tot_te, tuple(sel["band"]) if sel else None) if sel else None
            free_by_floor[f"{fl:.2f}"] = {"train": sel, "test": te_ev}

        # Rule v1 (touch 9|10) across coverage floors
        touch_by_floor: dict[str, Any] = {}
        for fl in COVERAGE_FLOORS:
            sel = select_band_max_f1(y_tr, tot_tr, min_cov=fl, family="touch_9_10")
            te_ev = eval_band_on_split(y_te, tot_te, tuple(sel["band"]) if sel else None) if sel else None
            touch_by_floor[f"{fl:.2f}"] = {"train": sel, "test": te_ev}

        # Risk-targeted (commit 1e07e46) sensitivity
        risk_by_target: dict[str, Any] = {}
        for tgt in RISK_TARGETS:
            sel = select_band_risk_target(y_tr, tot_tr, target=tgt)
            te_ev = eval_band_on_split(y_te, tot_te, tuple(sel["band"]) if (sel and sel["band"]) else None) if sel else None
            risk_by_target[f"{tgt:.2f}"] = {"train": sel, "test": te_ev}

        # Discrete symmetric train-selected @ 0.80
        sym_sel = select_band_max_f1(y_tr, tot_tr, min_cov=PRIMARY_FLOOR, family="symmetric")
        sym_sel_te = eval_band_on_split(y_te, tot_te, tuple(sym_sel["band"])) if sym_sel else None

        # Primary own band (Rule v2, free contiguous, floor >= 0.80)
        prim = free_by_floor[f"{PRIMARY_FLOOR:.2f}"]["train"]
        assert prim is not None
        lo, hi = prim["band"]
        keep_mask = [v is not None and not (lo <= v <= hi) for v in tot_te]
        baselines = compare_mask_against_baselines(
            name=f"{label} — Own Band [{lo},{hi}] (Rule v2, cov>={PRIMARY_FLOOR:.2f})",
            sids=sids_te,
            y=y_te,
            tot=tot_te,
            keep_mask=keep_mask,
            p_thresh_ctrl=p_t_te,
            thresh_ctrl_label=f"train-selected t>={best_t['t']}",
            v3_map=maps[v3_key] if v3_key else None,
            n_boot=n_boot,
            seed=0,
        )

        # Also compare Rule v1 (touch_9_10 @ 0.80) if it differs from Rule v2
        v1_sel = touch_by_floor[f"{PRIMARY_FLOOR:.2f}"]["train"]
        v1_baselines = None
        if v1_sel is not None and v1_sel["band"] != prim["band"]:
            v1_lo, v1_hi = v1_sel["band"]
            v1_mask = [v is not None and not (v1_lo <= v <= v1_hi) for v in tot_te]
            v1_baselines = compare_mask_against_baselines(
                name=f"{label} — Rule v1 (9|10) [{v1_lo},{v1_hi}]",
                sids=sids_te,
                y=y_te,
                tot=tot_te,
                keep_mask=v1_mask,
                p_thresh_ctrl=p_t_te,
                thresh_ctrl_label=f"train-selected t>={best_t['t']}",
                v3_map=maps[v3_key] if v3_key else None,
                n_boot=n_boot,
                seed=0,
            )

        reselection = bootstrap_reselection_stability(
            y_tr, tot_tr, y_te, tot_te, min_cov=PRIMARY_FLOOR, family="free", n_draws=2000, seed=0
        )
        prox_7a = gold_proximity_7a(gold, maps[te_key], (lo, hi)) if gold else None

        models_out[model_key] = {
            "label": label,
            "train_source": str(paths[tr_key]),
            "test_source": str(paths[te_key]),
            "train_best_threshold": best_t,
            "primary_rule_v2_band": prim["band"],
            "primary_baselines_and_bootstrap": baselines,
            "sensitivity_free_by_floor": free_by_floor,
            "sensitivity_touch_9_10_by_floor": touch_by_floor,
            "sensitivity_touch_9_10_primary_baselines": v1_baselines,
            "sensitivity_risk_target": risk_by_target,
            "sensitivity_discrete_symmetric_080": {"train": sym_sel, "test": sym_sel_te},
            "train_bootstrap_reselection_2000": reselection,
            "gold_proximity_7a_own_band": prox_7a,
        }

    # Qwen142 explicitly labelled as BORROWED BAND
    sids_142, y_142, tot_142 = extract(maps["qwen142_test"])
    qwen142_borrowed = {
        "status": "EXCLUDED_FROM_MAIN_OWN_BAND_TABLE",
        "label": "DAIC Qwen142 PHQ-8 (many-shot, BORROWED BAND from Qwen0 train+dev; pending Thursday advisor decision)",
        "reason": (
            "No train+dev or LOO predictions exist for Qwen142 PHQ-8. "
            "The previously reported [7,9] result (0.9236 Macro-F1 @ 33/47 = 70.2% coverage) "
            "borrowed Qwen0's train+dev band and violates both the no-borrowed-band rule (2026-12-15) "
            "and the 2026-12-14 no-many-shot+PHQ-8 decision. Pending Thursday 2026-12-17 advisor decision: "
            "drop from reject-band claim vs run 141-shot LOO on train+dev 142."
        ),
        "test_source": str(paths["qwen142_test"]),
        "test_full_t10": eval_band_on_split(y_142, tot_142, None),
        "borrowed_qwen0_band_7_9_reference": eval_band_on_split(y_142, tot_142, (7, 9)),
    }

    res = {
        "task": "SB #14 — Own-train reject-band selection (Rule v2) + paired bootstrap CIs",
        "dataset": "DAIC-WOZ (train+dev n=142 -> official test n=47)",
        "rule_v2": {
            "decision_threshold": THRESHOLD,
            "band_family": "single contiguous [lo, hi], 0 <= lo <= hi <= 24 (no 9|10 constraint)",
            "primary_coverage_floor": PRIMARY_FLOOR,
            "sensitivity_floors": list(COVERAGE_FLOORS),
            "objective": "maximize train Macro-F1; tie-breakers: narrower width, higher coverage, smaller lo",
            "n_boot": n_boot,
            "seed": 0,
        },
        "models": models_out,
        "qwen142_borrowed_band_notice": qwen142_borrowed,
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2))
    return res


def run_turkish_mn5(mn5_root: Path, out_json: Path | None, n_boot: int = 5000) -> dict[str, Any]:
    """Run on MN5 only; computes fold-internal selection + pooled & fold-mean aggregates (zero text/IDs)."""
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

    def eval_tr_cv_rule(
        pmap: dict[str, dict[str, Any]],
        label: str,
        v3_map: dict[str, dict[str, Any]] | None,
    ) -> dict[str, Any]:
        sids = sorted(pmap.keys())
        y_all = [int(pmap[s]["label"]) for s in sids]
        tot_all = [None if pmap[s].get("phq8_total") is None else float(pmap[s]["phq8_total"]) for s in sids]
        folds_all = [fold_map[s] for s in sids]

        # Fold-internal threshold-shift control (for each fold k, select t on fold != k)
        chosen_ts: list[int] = []
        p_thresh_oos = [0] * len(sids)
        full_fold_metrics: list[dict[str, Any]] = []
        for k in range(5):
            tr_idx = [i for i, fk in enumerate(folds_all) if fk != k]
            te_idx = [i for i, fk in enumerate(folds_all) if fk == k]
            bt = select_best_threshold([y_all[i] for i in tr_idx], [tot_all[i] for i in tr_idx])
            chosen_ts.append(bt["t"])
            for i in te_idx:
                p_thresh_oos[i] = 1 - y_all[i] if tot_all[i] is None else int(float(tot_all[i]) >= bt["t"])
            fev = eval_band_on_split([y_all[i] for i in te_idx], [tot_all[i] for i in te_idx], None)
            full_fold_metrics.append(fev)

        def mean_std(vals: list[float]) -> dict[str, float]:
            m = sum(vals) / len(vals)
            s = math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))
            return {"mean": round(m, 4), "std": round(s, 4)}

        full_fold_mean = {
            "macro_f1": mean_std([m["macro_f1"] for m in full_fold_metrics]),
            "pos_f1": mean_std([m["pos_f1"] for m in full_fold_metrics]),
            "uar": mean_std([m["uar"] for m in full_fold_metrics]),
            "risk": mean_std([m["risk"] for m in full_fold_metrics]),
        }

        def run_cv_family(family: str) -> dict[str, Any]:
            by_floor: dict[str, Any] = {}
            for fl in COVERAGE_FLOORS:
                chosen_bands: list[list[int] | None] = []
                keep_mask = [False] * len(sids)
                per_fold: list[dict[str, Any]] = []
                for k in range(5):
                    tr_idx = [i for i, fk in enumerate(folds_all) if fk != k]
                    te_idx = [i for i, fk in enumerate(folds_all) if fk == k]
                    sel = select_band_max_f1(
                        [y_all[i] for i in tr_idx], [tot_all[i] for i in tr_idx], min_cov=fl, family=family
                    )
                    band = tuple(sel["band"]) if sel else None
                    chosen_bands.append(list(band) if band else None)
                    for i in te_idx:
                        v = tot_all[i]
                        if v is not None and (band is None or not (band[0] <= v <= band[1])):
                            keep_mask[i] = True
                    fev = eval_band_on_split([y_all[i] for i in te_idx], [tot_all[i] for i in te_idx], band)
                    fev["fold"] = k
                    per_fold.append(fev)

                kept_idx = [i for i, km in enumerate(keep_mask) if km]
                pooled = eval_binary_counts(
                    [y_all[i] for i in kept_idx],
                    [int(float(tot_all[i]) >= THRESHOLD) for i in kept_idx],
                )
                pooled["n_total"] = len(sids)
                pooled["abstained"] = len(sids) - len(kept_idx)
                pooled["coverage"] = round(len(kept_idx) / len(sids), 4)
                pooled["coverage_wilson95"] = wilson_ci(len(kept_idx), len(sids))
                pooled["risk_wilson95"] = wilson_ci(pooled["errors"], len(kept_idx)) if kept_idx else None

                fold_mean = {
                    "macro_f1": mean_std([m["macro_f1"] for m in per_fold if m["macro_f1"] is not None]),
                    "pos_f1": mean_std([m["pos_f1"] for m in per_fold if m["pos_f1"] is not None]),
                    "uar": mean_std([m["uar"] for m in per_fold if m["uar"] is not None]),
                    "risk": mean_std([m["risk"] for m in per_fold if m["risk"] is not None]),
                    "coverage": mean_std([m["coverage"] for m in per_fold if m["coverage"] is not None]),
                }
                by_floor[f"{fl:.2f}"] = {
                    "chosen_bands_per_fold": chosen_bands,
                    "pooled": pooled,
                    "fold_mean": fold_mean,
                    "per_fold": per_fold,
                    "_keep_mask": keep_mask,
                }
            return by_floor

        free_cv = run_cv_family("free")
        touch_cv = run_cv_family("touch_9_10")

        # Risk-targeted CV sensitivity
        risk_cv: dict[str, Any] = {}
        for tgt in RISK_TARGETS:
            chosen_bands = []
            keep_mask = [False] * len(sids)
            per_fold = []
            for k in range(5):
                tr_idx = [i for i, fk in enumerate(folds_all) if fk != k]
                te_idx = [i for i, fk in enumerate(folds_all) if fk == k]
                sel = select_band_risk_target([y_all[i] for i in tr_idx], [tot_all[i] for i in tr_idx], target=tgt)
                band = tuple(sel["band"]) if (sel and sel["band"]) else None
                chosen_bands.append(list(band) if band else ("NO_FEASIBLE" if sel is None else None))
                for i in te_idx:
                    v = tot_all[i]
                    if v is not None and (band is None or not (band[0] <= v <= band[1])):
                        keep_mask[i] = True
                fev = eval_band_on_split([y_all[i] for i in te_idx], [tot_all[i] for i in te_idx], band)
                fev["fold"] = k
                per_fold.append(fev)
            kept_idx = [i for i, km in enumerate(keep_mask) if km]
            pooled = eval_binary_counts(
                [y_all[i] for i in kept_idx], [int(float(tot_all[i]) >= THRESHOLD) for i in kept_idx]
            )
            pooled["coverage"] = round(len(kept_idx) / len(sids), 4)
            risk_cv[f"{tgt:.2f}"] = {
                "chosen_bands_per_fold": chosen_bands,
                "pooled": pooled,
                "fold_mean": {
                    "macro_f1": mean_std([m["macro_f1"] for m in per_fold if m["macro_f1"] is not None]),
                    "risk": mean_std([m["risk"] for m in per_fold if m["risk"] is not None]),
                    "coverage": mean_std([m["coverage"] for m in per_fold if m["coverage"] is not None]),
                },
            }

        # Primary Rule v2 (free, cov >= 0.80) pooled baselines + paired bootstrap
        prim_mask = free_cv[f"{PRIMARY_FLOOR:.2f}"]["_keep_mask"]
        prim_baselines = compare_mask_against_baselines(
            name=f"{label} — CV Fold-Internal Own Band (Rule v2, free, cov>={PRIMARY_FLOOR:.2f})",
            sids=sids,
            y=y_all,
            tot=tot_all,
            keep_mask=prim_mask,
            p_thresh_ctrl=p_thresh_oos,
            thresh_ctrl_label=f"fold-internal t={chosen_ts}",
            v3_map=v3_map,
            n_boot=n_boot,
            seed=0,
        )

        # Strip private _keep_mask before JSON serialization
        for d in (free_cv, touch_cv):
            for fl_entry in d.values():
                fl_entry.pop("_keep_mask", None)

        return {
            "label": label,
            "n": len(sids),
            "full_t10_fold_mean": full_fold_mean,
            "fold_internal_thresholds": chosen_ts,
            "primary_rule_v2_baselines_and_bootstrap": prim_baselines,
            "cv_free_by_floor": free_cv,
            "cv_touch_9_10_by_floor": touch_cv,
            "cv_risk_target": risk_cv,
        }

    res = {
        "task": "SB #14 — Turkish 5-fold fold-internal reject-band selection (Rule v2) + paired bootstrap",
        "dataset": "Turkish (n=120, 5-fold patient-grouped CV, MN5 aggregates only — zero text or subject IDs)",
        "rule_v2": {
            "decision_threshold": THRESHOLD,
            "band_family": "single contiguous [lo, hi], 0 <= lo <= hi <= 24 (no 9|10 constraint)",
            "primary_coverage_floor": PRIMARY_FLOOR,
            "sensitivity_floors": list(COVERAGE_FLOORS),
            "n_boot": n_boot,
            "seed": 0,
        },
        "models": {
            "qwen0_phq8": eval_tr_cv_rule(qwen0_phq, "TR Qwen0 PHQ-8 (zero-shot, n=120)", v3_qwen0),
            "kimi0_phq8": eval_tr_cv_rule(kimi0_phq, "TR Kimi0 PHQ-8 (zero-shot, n=120)", None),
        },
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["daic", "turkish"], required=True)
    ap.add_argument("--worktrees-root", type=Path, default=Path("/home/emre/Projects/AudioLLM/worktrees"))
    ap.add_argument("--gold-csv", type=Path, default=Path("/media/emre/Backup/english-depression-dataset/full_test_split.csv"))
    ap.add_argument("--mn5-root", type=Path, default=Path("/gpfs/projects/etur92/ozu647717/AudioLLM"))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)
    if a.mode == "daic":
        res = run_daic_local(a.worktrees_root, a.gold_csv, a.out_json, n_boot=a.n_boot)
    else:
        res = run_turkish_mn5(a.mn5_root, a.out_json, n_boot=a.n_boot)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
