#!/usr/bin/env python3
"""Todo #15: Qwen4-35B-A3B own reject band (Rule v2) + zero-shot PHQ-8 vs many-shot PHQ-8 on DAIC.

Computes (all deterministic, seed=0, B=5000 paired bootstrap, 10,000 random draws, pure stdlib):
  (a) Qwen4 many-shot PHQ-8 own reject band (Rule v2: free contiguous [lo, hi], cov >= 0.80,
      max train+dev Macro-F1) selected on 5-fold train+dev (n=142, shot_seed=0), evaluated on:
      - Qwen4 test47 seed_0 (1-to-1 match with Qwen3.8-27B Todo #22): full vs own band,
        paired bootstrap vs Full / Random / Symmetric |tot - 9.5| / train-selected threshold shift,
        2000-draw train-bootstrap reselection stability, and #7a gold proximity.
      - Qwen4 test47 K=30 shuffles (seeds 0..29 from #10): mean +- SD, min-max, 3-way stability,
        and majority-vote (both label MV and median/mean PHQ-8 total) for Own Band vs Borrowed [8,9] vs Full.
  (b) Qwen4 zero-shot PHQ-8 (claude_zeroshot_v4) on DAIC train+dev (n=142) and test (n=47):
      - Full coverage metrics + own reject band (Rule v2, cov >= 0.80) + all baselines & #7a gold proximity.
  (c) Zero-shot PHQ-8 vs Many-shot PHQ-8 paired subject-level bootstrap (B=5000, seed=0) on DAIC test 47:
      - Full coverage (no band): ZS vs MS seed_0, and ZS vs MS K=30 majority vote (plus K=30 mean delta).
      - With own bands (own-cover and common-cover, following todo38_part_d_band_zs_vs_ms.py):
        ZS + ZS own band vs MS seed_0 + MS own band, and ZS + ZS own band vs MS K=30 per-seed mean.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.kimi_v3 import analyze_reject_band_own as own  # noqa: E402


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    if path.is_dir():
        path = path / "responses.jsonl"
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sid = str(r["subject_id"])
            if sid in out:
                raise ValueError(f"Duplicate subject_id {sid} in {path}")
            out[sid] = r
    return out


def eval_own_band_daic(
    label: str,
    traindev_map: dict[str, dict[str, Any]],
    test_map: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]] | None,
    n_boot: int = 5000,
) -> dict[str, Any]:
    tr_sids = sorted(traindev_map.keys(), key=lambda x: int(x))
    te_sids = sorted(test_map.keys(), key=lambda x: int(x))
    if set(tr_sids) & set(te_sids):
        raise AssertionError("Leakage: DAIC train+dev and test share subject_ids.")

    y_tr = [int(traindev_map[s]["label"]) for s in tr_sids]
    tot_tr = [None if traindev_map[s].get("phq8_total") is None else float(traindev_map[s]["phq8_total"])
              for s in tr_sids]
    y_te = [int(test_map[s]["label"]) for s in te_sids]
    tot_te = [None if test_map[s].get("phq8_total") is None else float(test_map[s]["phq8_total"])
              for s in te_sids]

    best_t = own.select_best_threshold(y_tr, tot_tr)
    p_t_te = [1 - yi if v is None else int(v >= best_t["t"]) for yi, v in zip(y_te, tot_te)]

    free_by_floor: dict[str, Any] = {}
    for fl in own.COVERAGE_FLOORS:
        sel = own.select_band_max_f1(y_tr, tot_tr, min_cov=fl, family="free")
        te_ev = own.eval_band_on_split(y_te, tot_te, tuple(sel["band"]) if sel else None) if sel else None
        free_by_floor[f"{fl:.2f}"] = {"train": sel, "test": te_ev}

    touch_by_floor: dict[str, Any] = {}
    for fl in own.COVERAGE_FLOORS:
        sel = own.select_band_max_f1(y_tr, tot_tr, min_cov=fl, family="touch_9_10")
        te_ev = own.eval_band_on_split(y_te, tot_te, tuple(sel["band"]) if sel else None) if sel else None
        touch_by_floor[f"{fl:.2f}"] = {"train": sel, "test": te_ev}

    prim = free_by_floor[f"{own.PRIMARY_FLOOR:.2f}"]["train"]
    assert prim is not None
    lo, hi = prim["band"]
    keep_mask = [v is not None and not (lo <= v <= hi) for v in tot_te]

    baselines = own.compare_mask_against_baselines(
        name=f"{label} — Own Band [{lo},{hi}] (Rule v2, cov>={own.PRIMARY_FLOOR:.2f})",
        sids=te_sids,
        y=y_te,
        tot=tot_te,
        keep_mask=keep_mask,
        p_thresh_ctrl=p_t_te,
        thresh_ctrl_label=f"train-selected t>={best_t['t']}",
        v3_map=None,
        n_boot=n_boot,
        seed=0,
    )
    reselect = own.bootstrap_reselection_stability(
        y_tr, tot_tr, y_te, tot_te, min_cov=own.PRIMARY_FLOOR, family="free", n_draws=2000, seed=0
    )
    prox = own.gold_proximity_7a(gold, test_map, (lo, hi)) if gold else None

    tr_auroc = own.roc_auc_exact(
        [y for y, v in zip(y_tr, tot_tr) if v is not None],
        [v for v in tot_tr if v is not None],
    )
    te_auroc = own.roc_auc_exact(
        [y for y, v in zip(y_te, tot_te) if v is not None],
        [v for v in tot_te if v is not None],
    )

    return {
        "label": label,
        "n_traindev": len(tr_sids),
        "n_traindev_invalid": sum(v is None for v in tot_tr),
        "n_test": len(te_sids),
        "n_test_invalid": sum(v is None for v in tot_te),
        "traindev_full_t10": {
            **own.eval_binary_counts(
                y_tr, [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y_tr, tot_tr)]
            ),
            "auroc_phq8_total": round(tr_auroc, 4) if tr_auroc is not None else None,
        },
        "test_full_t10": {
            **own.eval_binary_counts(
                y_te, [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y_te, tot_te)]
            ),
            "auroc_phq8_total": round(te_auroc, 4) if te_auroc is not None else None,
        },
        "train_best_threshold": best_t,
        "primary_rule_v2": {
            "band": [lo, hi],
            "train": prim,
            "test": free_by_floor[f"{own.PRIMARY_FLOOR:.2f}"]["test"],
            "baselines_and_bootstrap": baselines,
            "reselection_stability": reselect,
            "gold_proximity_7a": prox,
        },
        "free_by_floor": free_by_floor,
        "touch_9_10_by_floor": touch_by_floor,
    }


def eval_band_across_shuffles(
    shuffles_root: Path,
    seeds: list[int],
    band: tuple[int, int] | None,
) -> dict[str, Any]:
    """Evaluate a fixed reject band (or None for full coverage) across K many-shot shuffles."""
    mf1s, pf1s, uars, covs, risks = [], [], [], [], []
    by_sid: dict[str, dict[int, dict[str, Any]]] = {}
    labels: dict[str, int] = {}
    per_seed = []

    for s in seeds:
        m = load_jsonl_map(shuffles_root / f"seed_{s}" / "responses.jsonl")
        sids = sorted(m.keys(), key=lambda x: int(x))
        y = [int(m[sid]["label"]) for sid in sids]
        tot = [None if m[sid].get("phq8_total") is None else float(m[sid]["phq8_total"]) for sid in sids]
        if band is None:
            p = [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y, tot)]
            ev = own.eval_binary_counts(y, p)
            ev["coverage"] = 1.0
        else:
            ev = own.eval_band_on_split(y, tot, band)
        mf1s.append(ev["macro_f1"])
        pf1s.append(ev["pos_f1"])
        uars.append(ev["uar"])
        covs.append(ev["coverage"])
        risks.append(ev["risk"])
        per_seed.append({"seed": s, "macro_f1": ev["macro_f1"], "pos_f1": ev["pos_f1"],
                         "uar": ev["uar"], "coverage": ev["coverage"], "risk": ev["risk"]})
        for sid in sids:
            labels[sid] = int(m[sid]["label"])
            by_sid.setdefault(sid, {})[s] = m[sid]

    sd = lambda xs: statistics.stdev(xs) if len(xs) > 1 else 0.0
    sids_sorted = sorted(by_sid.keys(), key=lambda x: int(x))

    # 3-way (or 2-way if band is None) stability across seeds
    unanimous = 0
    for sid in sids_sorted:
        states = set()
        for s in seeds:
            r = by_sid[sid][s]
            tot = r.get("phq8_total")
            if band is not None and tot is not None and band[0] <= tot <= band[1]:
                states.add("ABSTAIN")
            else:
                states.add(r.get("pred"))
        if len(states) == 1:
            unanimous += 1

    # Majority-vote across seeds using mean PHQ-8 total (tie-free continuous score) and label MV
    y_all = [labels[sid] for sid in sids_sorted]
    mean_tots: list[float | None] = []
    for sid in sids_sorted:
        vals = [float(by_sid[sid][s]["phq8_total"]) for s in seeds if by_sid[sid][s].get("phq8_total") is not None]
        mean_tots.append(sum(vals) / len(vals) if vals else None)
    if band is None:
        mv_ev = own.eval_binary_counts(
            y_all, [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y_all, mean_tots)]
        )
        mv_ev["coverage"] = 1.0
    else:
        mv_ev = own.eval_band_on_split(y_all, mean_tots, band)

    return {
        "band": list(band) if band is not None else None,
        "k_orders": len(seeds),
        "macro_f1_mean": round(statistics.mean(mf1s), 4),
        "macro_f1_sd": round(sd(mf1s), 4),
        "macro_f1_min": round(min(mf1s), 4),
        "macro_f1_max": round(max(mf1s), 4),
        "pos_f1_mean": round(statistics.mean(pf1s), 4),
        "pos_f1_sd": round(sd(pf1s), 4),
        "uar_mean": round(statistics.mean(uars), 4),
        "uar_sd": round(sd(uars), 4),
        "coverage_mean": round(statistics.mean(covs), 4),
        "coverage_sd": round(sd(covs), 4),
        "risk_mean": round(statistics.mean(risks), 4),
        "risk_sd": round(sd(risks), 4),
        "unanimous_subjects": unanimous,
        "flipped_subjects": len(sids_sorted) - unanimous,
        "flip_rate_pct": round(100.0 * (len(sids_sorted) - unanimous) / len(sids_sorted), 1),
        "mean_total_ensemble": mv_ev,
        "per_seed": per_seed,
    }


def paired_zs_vs_ms(
    zs_map: dict[str, dict[str, Any]],
    ms_map: dict[str, dict[str, Any]],
    zs_band: tuple[int, int],
    ms_band: tuple[int, int],
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired subject-level bootstrap (B=5000, seed=0) comparing zero-shot vs many-shot on DAIC test 47."""
    sids = sorted(zs_map.keys(), key=lambda x: int(x))
    assert sids == sorted(ms_map.keys(), key=lambda x: int(x))
    n = len(sids)
    y = [int(zs_map[s]["label"]) for s in sids]
    assert all(int(ms_map[s]["label"]) == yi for s, yi in zip(sids, y))

    tz = [None if zs_map[s].get("phq8_total") is None else float(zs_map[s]["phq8_total"]) for s in sids]
    tm = [None if ms_map[s].get("phq8_total") is None else float(ms_map[s]["phq8_total"]) for s in sids]
    pz = [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y, tz)]
    pm = [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y, tm)]
    dz = [v is not None and not (zs_band[0] <= v <= zs_band[1]) for v in tz]
    dm = [v is not None and not (ms_band[0] <= v <= ms_band[1]) for v in tm]
    both = [a and b for a, b in zip(dz, dm)]

    def mf1_subset(idxs: list[int], preds: list[int], mask: list[bool] | None = None) -> float | None:
        if mask is None:
            ys = [y[i] for i in idxs]
            ps = [preds[i] for i in idxs]
        else:
            ys = [y[i] for i in idxs if mask[i]]
            ps = [preds[i] for i in idxs if mask[i]]
        if not ys or len(set(ys)) < 2:
            return None
        return own.binary_metrics(ys, ps)[0]

    full_idx = list(range(n))
    obs_zs_full = mf1_subset(full_idx, pz)
    obs_ms_full = mf1_subset(full_idx, pm)
    obs_zs_own = mf1_subset(full_idx, pz, dz)
    obs_ms_own = mf1_subset(full_idx, pm, dm)
    obs_zs_both = mf1_subset(full_idx, pz, both)
    obs_ms_both = mf1_subset(full_idx, pm, both)

    rng = random.Random(seed)
    d_full, d_own, d_both = [], [], []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        a, b = mf1_subset(idxs, pz), mf1_subset(idxs, pm)
        if a is not None and b is not None:
            d_full.append(b - a)
        a, b = mf1_subset(idxs, pz, dz), mf1_subset(idxs, pm, dm)
        if a is not None and b is not None:
            d_own.append(b - a)
        a, b = mf1_subset(idxs, pz, both), mf1_subset(idxs, pm, both)
        if a is not None and b is not None:
            d_both.append(b - a)

    def summarize_diff(obs_zs: float | None, obs_ms: float | None, diffs: list[float]) -> dict[str, Any]:
        diffs_s = sorted(diffs)
        m = len(diffs_s)
        p_two = 2.0 * min(
            sum(1 for d in diffs_s if d <= 0.0) / m,
            sum(1 for d in diffs_s if d >= 0.0) / m,
        ) if m else 1.0
        return {
            "zs_mf1": round(obs_zs, 4) if obs_zs is not None else None,
            "ms_mf1": round(obs_ms, 4) if obs_ms is not None else None,
            "delta_ms_minus_zs": round(obs_ms - obs_zs, 4) if (obs_zs is not None and obs_ms is not None) else None,
            "ci95": [round(own.percentile(diffs_s, 0.025), 4), round(own.percentile(diffs_s, 0.975), 4)] if m else None,
            "p_two_sided": round(min(1.0, p_two), 4),
            "valid_draws": m,
        }

    return {
        "n": n,
        "B": n_boot,
        "seed": seed,
        "zs_band": list(zs_band),
        "ms_band": list(ms_band),
        "full_cover_no_band": {
            **summarize_diff(obs_zs_full, obs_ms_full, d_full),
            "discordant_ms_right_zs_wrong": sum(1 for yi, pi_m, pi_z in zip(y, pm, pz) if pi_m == yi and pi_z != yi),
            "discordant_zs_right_ms_wrong": sum(1 for yi, pi_m, pi_z in zip(y, pm, pz) if pi_z == yi and pi_m != yi),
        },
        "own_cover": {
            **summarize_diff(obs_zs_own, obs_ms_own, d_own),
            "coverage_zs_ms": [sum(dz), sum(dm)],
        },
        "common_cover": {
            **summarize_diff(obs_zs_both, obs_ms_both, d_both),
            "coverage_both": sum(both),
        },
    }


def render_markdown(res: dict[str, Any]) -> str:
    ms = res["manyshot_own_band"]
    zs = res["zeroshot_own_band"]
    ms_p = ms["primary_rule_v2"]
    zs_p = zs["primary_rule_v2"]
    ms_b = ms_p["baselines_and_bootstrap"]
    zs_b = zs_p["baselines_and_bootstrap"]

    lines = [
        "# Todo #15: Qwen4-35B-A3B Own Reject Band + Zero-Shot PHQ-8 on DAIC",
        "",
        "Primary metric view: pooled subject-level `headline/binary_strict_*` (INVALID = wrong). "
        "Rule v2: free contiguous band `[lo, hi]` maximizing train+dev Macro-F1 subject to coverage >= 0.80. "
        "Paired bootstrap B=5000 (seed=0), random abstention 10,000 draws.",
        "",
        "## 1. Summary Table (DAIC test 47, Rule v2 own band, cov >= 0.80)",
        "",
        "| System | Train+Dev Full MF1 (n=142) | Own Band | Test Full MF1 / Pos-F1 / UAR | Test Own-Band MF1 / Pos-F1 / UAR | Cov | Risk | vs Full (p) | vs Random (p) | vs Thresh t* (p) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, block in [("Qwen4 Many-Shot PHQ-8 (seed_0)", ms), ("Qwen4 Zero-Shot PHQ-8", zs)]:
        p = block["primary_rule_v2"]
        b = p["baselines_and_bootstrap"]
        tf = block["test_full_t10"]
        td = p["test"]
        trf = block["traindev_full_t10"]
        vf = b["vs_full_t10"]
        vr = b["vs_random_matched"]
        vt = b["vs_threshold_shift_ctrl"]
        t_lbl = f"t>={block['train_best_threshold']['t']}"
        lines.append(
            f"| {name} | {trf['macro_f1']:.4f} | `{p['band']}` | "
            f"{tf['macro_f1']:.4f} / {tf['pos_f1']:.4f} / {tf['uar']:.4f} | "
            f"{td['macro_f1']:.4f} / {td['pos_f1']:.4f} / {td['uar']:.4f} | "
            f"{td['n']}/47 ({td['coverage']*100:.1f}%) | {td['risk']:.4f} | "
            f"{vf['delta_macro_f1']:+.4f} (p={vf['delta_macro_f1_p_two_sided']:.4f}) | "
            f"{vr['delta_macro_f1_band_minus_rand']:+.4f} (p={vr['empirical_p_mf1_ge_band']:.4f}) | "
            f"{t_lbl}: {vt['delta_macro_f1']:+.4f} (p={vt['delta_macro_f1_p_two_sided']:.4f}) |"
        )

    if "manyshot_k30_band_comparison" in res:
        k30 = res["manyshot_k30_band_comparison"]
        lines += [
            "",
            f"## 2. Qwen4 Many-Shot PHQ-8 Across K={k30['full']['k_orders']} Test Shuffles (seeds 0–{k30['full']['k_orders']-1})",
            "",
            "| Band | Macro-F1 (mean ± SD) | Min–Max | Pos-F1 (mean ± SD) | UAR (mean ± SD) | Coverage (mean ± SD) | Risk (mean ± SD) | Flipped / 47 | Mean-Total Ens MF1 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for lbl, key in [
            ("Full (no band)", "full"),
            (f"Qwen4 Own Band `{ms_p['band']}`", "own_band"),
            ("Borrowed 27B Band `[8, 9]`", "borrowed_27b_8_9"),
        ]:
            d = k30[key]
            ens = d["mean_total_ensemble"]
            lines.append(
                f"| {lbl} | {d['macro_f1_mean']:.4f} ± {d['macro_f1_sd']:.4f} | "
                f"{d['macro_f1_min']:.4f}–{d['macro_f1_max']:.4f} | "
                f"{d['pos_f1_mean']:.4f} ± {d['pos_f1_sd']:.4f} | "
                f"{d['uar_mean']:.4f} ± {d['uar_sd']:.4f} | "
                f"{d['coverage_mean']*100:.1f}% ± {d['coverage_sd']*100:.1f}% | "
                f"{d['risk_mean']:.4f} ± {d['risk_sd']:.4f} | "
                f"{d['flipped_subjects']}/47 ({d['flip_rate_pct']}%) | "
                f"{ens['macro_f1']:.4f} (cov {ens['coverage']*100:.1f}%) |"
            )

    cmp_s0 = res["zs_vs_ms_seed0"]
    lines += [
        "",
        "## 3. Zero-Shot vs Many-Shot Paired Bootstrap (DAIC test 47, B=5000, seed=0)",
        "",
        f"- **Full coverage (ZS vs MS seed_0)**: ZS `{cmp_s0['full_cover_no_band']['zs_mf1']:.4f}` vs "
        f"MS seed_0 `{cmp_s0['full_cover_no_band']['ms_mf1']:.4f}` -> "
        f"delta `{cmp_s0['full_cover_no_band']['delta_ms_minus_zs']:+.4f}` "
        f"(95% CI `{cmp_s0['full_cover_no_band']['ci95']}`, p=`{cmp_s0['full_cover_no_band']['p_two_sided']:.4f}`; "
        f"discordant MS-right/ZS-wrong={cmp_s0['full_cover_no_band']['discordant_ms_right_zs_wrong']}, "
        f"ZS-right/MS-wrong={cmp_s0['full_cover_no_band']['discordant_zs_right_ms_wrong']})",
        f"- **Own bands, own cover (ZS `{cmp_s0['zs_band']}` vs MS seed_0 `{cmp_s0['ms_band']}`)**: "
        f"ZS `{cmp_s0['own_cover']['zs_mf1']:.4f}` (cov {cmp_s0['own_cover']['coverage_zs_ms'][0]}/47) vs "
        f"MS `{cmp_s0['own_cover']['ms_mf1']:.4f}` (cov {cmp_s0['own_cover']['coverage_zs_ms'][1]}/47) -> "
        f"delta `{cmp_s0['own_cover']['delta_ms_minus_zs']:+.4f}` "
        f"(95% CI `{cmp_s0['own_cover']['ci95']}`, p=`{cmp_s0['own_cover']['p_two_sided']:.4f}`)",
        f"- **Own bands, common cover (n={cmp_s0['common_cover']['coverage_both']}/47)**: "
        f"ZS `{cmp_s0['common_cover']['zs_mf1']:.4f}` vs MS `{cmp_s0['common_cover']['ms_mf1']:.4f}` -> "
        f"delta `{cmp_s0['common_cover']['delta_ms_minus_zs']:+.4f}` "
        f"(95% CI `{cmp_s0['common_cover']['ci95']}`, p=`{cmp_s0['common_cover']['p_two_sided']:.4f}`)",
    ]

    if "zs_vs_ms_k30_mean_total" in res:
        cmp_ens = res["zs_vs_ms_k30_mean_total"]
        lines += [
            f"- **Full coverage (ZS vs MS K=30 mean-total ensemble)**: ZS `{cmp_ens['full_cover_no_band']['zs_mf1']:.4f}` vs "
            f"MS K30-ens `{cmp_ens['full_cover_no_band']['ms_mf1']:.4f}` -> "
            f"delta `{cmp_ens['full_cover_no_band']['delta_ms_minus_zs']:+.4f}` "
            f"(95% CI `{cmp_ens['full_cover_no_band']['ci95']}`, p=`{cmp_ens['full_cover_no_band']['p_two_sided']:.4f}`)",
            f"- **Own bands, own cover (ZS vs MS K=30 mean-total ensemble)**: "
            f"ZS `{cmp_ens['own_cover']['zs_mf1']:.4f}` vs MS K30-ens `{cmp_ens['own_cover']['ms_mf1']:.4f}` -> "
            f"delta `{cmp_ens['own_cover']['delta_ms_minus_zs']:+.4f}` "
            f"(95% CI `{cmp_ens['own_cover']['ci95']}`, p=`{cmp_ens['own_cover']['p_two_sided']:.4f}`)",
        ]

    lines += [
        "",
        "## 4. Reselection Stability & #7a Gold Proximity",
        "",
        f"- **Many-shot own band `{ms_p['band']}`**: top reselected bands = {ms_p['reselection_stability']['top_bands'][:3]}, "
        f"test MF1 mean `{ms_p['reselection_stability']['test_macro_f1_mean']}` "
        f"(95% `{ms_p['reselection_stability']['test_macro_f1_p025_p975']}`).",
        f"- **Zero-shot own band `{zs_p['band']}`**: top reselected bands = {zs_p['reselection_stability']['top_bands'][:3]}, "
        f"test MF1 mean `{zs_p['reselection_stability']['test_macro_f1_mean']}` "
        f"(95% `{zs_p['reselection_stability']['test_macro_f1_p025_p975']}`).",
    ]
    if ms_p.get("gold_proximity_7a"):
        gp = ms_p["gold_proximity_7a"]
        lines.append(
            f"- **#7a Gold proximity (Many-shot `{ms_p['band']}`)**: mean |gold-10| abstained={gp['dist_to_cutoff_abstained_mean']} "
            f"vs decided={gp['dist_to_cutoff_decided_mean']} (Mann-Whitney p={gp['mannwhitney_p_less']}), "
            f"in gold [7,12]: {gp['in_gold_7_12_abstained_pct']}% vs {gp['in_gold_7_12_decided_pct']}%, "
            f"error rate: {gp['error_rate_abstained']} vs {gp['error_rate_decided']}."
        )
    if zs_p.get("gold_proximity_7a"):
        gp = zs_p["gold_proximity_7a"]
        lines.append(
            f"- **#7a Gold proximity (Zero-shot `{zs_p['band']}`)**: mean |gold-10| abstained={gp['dist_to_cutoff_abstained_mean']} "
            f"vs decided={gp['dist_to_cutoff_decided_mean']} (Mann-Whitney p={gp['mannwhitney_p_less']}), "
            f"in gold [7,12]: {gp['in_gold_7_12_abstained_pct']}% vs {gp['in_gold_7_12_decided_pct']}%, "
            f"error rate: {gp['error_rate_abstained']} vs {gp['error_rate_decided']}."
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ms-traindev", required=True, type=Path, help="Qwen4 manyshot_phq8 traindev 5-fold dir/jsonl")
    ap.add_argument("--ms-test-seeds-dir", required=True, type=Path, help="Qwen4 manyshot_phq8 test47 seeds dir (seed_0..)")
    ap.add_argument("--ms-seeds", default="0-29", help="Seed range for K-order evaluation (default 0-29)")
    ap.add_argument("--zs-traindev", required=True, type=Path, help="Qwen4 zeroshot_phq8 traindev 142 dir/jsonl")
    ap.add_argument("--zs-test", required=True, type=Path, help="Qwen4 zeroshot_phq8 test 47 dir/jsonl")
    ap.add_argument("--gold-csv", type=Path, default=Path("/media/emre/Backup/english-depression-dataset/full_test_split.csv"))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(argv)

    if "-" in args.ms_seeds:
        a, b = args.ms_seeds.split("-", 1)
        seeds = list(range(int(a), int(b) + 1))
    else:
        seeds = [int(x) for x in args.ms_seeds.replace(",", " ").split() if x.strip()]

    gold = own.load_daic_test_gold(args.gold_csv) if (args.gold_csv and args.gold_csv.exists()) else None
    ms_tr = load_jsonl_map(args.ms_traindev)
    ms_te_s0 = load_jsonl_map(args.ms_test_seeds_dir / "seed_0" / "responses.jsonl")
    zs_tr = load_jsonl_map(args.zs_traindev)
    zs_te = load_jsonl_map(args.zs_test)

    ms_res = eval_own_band_daic(
        "DAIC Qwen4-35B-A3B many-shot PHQ-8 (5-fold train+dev -> test47 seed_0)",
        ms_tr, ms_te_s0, gold, n_boot=args.n_boot,
    )
    zs_res = eval_own_band_daic(
        "DAIC Qwen4-35B-A3B zero-shot PHQ-8 (train+dev -> test47)",
        zs_tr, zs_te, gold, n_boot=args.n_boot,
    )

    ms_band = tuple(ms_res["primary_rule_v2"]["band"])
    zs_band = tuple(zs_res["primary_rule_v2"]["band"])

    k30 = {
        "full": eval_band_across_shuffles(args.ms_test_seeds_dir, seeds, None),
        "own_band": eval_band_across_shuffles(args.ms_test_seeds_dir, seeds, ms_band),
        "borrowed_27b_8_9": eval_band_across_shuffles(args.ms_test_seeds_dir, seeds, (8, 9)),
    }

    # Build synthetic map for K=30 mean-total ensemble so we can run paired bootstrap vs ZS
    sids_te = sorted(zs_te.keys(), key=lambda x: int(x))
    ms_seed_maps = [load_jsonl_map(args.ms_test_seeds_dir / f"seed_{s}" / "responses.jsonl") for s in seeds]
    ms_ens_map: dict[str, dict[str, Any]] = {}
    for sid in sids_te:
        vals = [float(m[sid]["phq8_total"]) for m in ms_seed_maps if m[sid].get("phq8_total") is not None]
        mt = sum(vals) / len(vals) if vals else None
        ms_ens_map[sid] = {"subject_id": sid, "label": zs_te[sid]["label"], "phq8_total": mt}

    out = {
        "task": "Todo #15 — Qwen4-35B-A3B own reject band (Rule v2) + zero-shot PHQ-8 on DAIC",
        "manyshot_own_band": ms_res,
        "zeroshot_own_band": zs_res,
        "manyshot_k30_band_comparison": k30,
        "zs_vs_ms_seed0": paired_zs_vs_ms(zs_te, ms_te_s0, zs_band, ms_band, n_boot=args.n_boot, seed=0),
        "zs_vs_ms_k30_mean_total": paired_zs_vs_ms(zs_te, ms_ens_map, zs_band, ms_band, n_boot=args.n_boot, seed=0),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    md = render_markdown(out)
    (args.out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
