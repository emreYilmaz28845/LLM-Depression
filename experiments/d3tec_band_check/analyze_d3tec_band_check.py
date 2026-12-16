#!/usr/bin/env python3
"""Todo #17 CPU analysis:
1. D3TEC (pid 0-14 primary + all 27 sensitivity) 5-fold CV reject-band check (Rule v2, B=5000, seed=0):
   - Canonical fixed cutoff >= 10
   - Diagnostic fold-internal calibrated cutoff t* + Rule v2 band (since D3TEC scores compress below 10)
2. 4-corpus per-item evidence rate table (DAIC 189, Turkish 120, D3TEC 62, Androids 116)
3. 3-corpus error rate vs |item_total - cutoff| curve (DAIC 189, Turkish 120, D3TEC 62)

Pure stdlib, deterministic (seed=0), 0 GPU core-hours.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.d3tec_band_check.run_phq8_items_vllm import has_item_evidence, _binary_metrics, _roc_auc, _spearman

PHQ8_SHORT = [
    "1. Anhedonia (interest/pleasure)",
    "2. Depressed mood (down/hopeless)",
    "3. Sleep (trouble/too much)",
    "4. Fatigue (tired/little energy)",
    "5. Appetite (poor/overeating)",
    "6. Worthlessness (failure/let down)",
    "7. Concentration (trouble focusing)",
    "8. Psychomotor (slow/fidgety)",
]

COVERAGE_FLOORS = (0.90, 0.85, 0.80, 0.75, 0.70)
PRIMARY_FLOOR = 0.80
BOOTSTRAP_B = 5000
SEED = 0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_daic_phq8_items(base: Path) -> list[dict[str, Any]]:
    """Load DAIC train+dev (142) + test (47) phq8_items_v1 records."""
    rows = []
    for split, fname in (("traindev", "zs_traindev142/responses.jsonl"), ("test", "zs_test47/responses.jsonl")):
        for r in load_jsonl(base / fname):
            items = r.get("phq8_item_details") or r.get("items")
            scores = [int(x["score"]) for x in items] if items else None
            ev_flags = [has_item_evidence(str(x.get("evidence", ""))) for x in items] if items else None
            tot = sum(scores) if scores is not None else None
            rows.append({
                "split": split,
                "subject_id": str(r["subject_id"]),
                "label": int(r["label"]),
                "score": r.get("score") if r.get("score") is not None else r.get("phq8"),
                "pred": int(tot >= 10) if tot is not None else None,
                "item_total": tot,
                "item_scores": scores,
                "item_has_evidence": ev_flags,
                "n_items_with_evidence": sum(ev_flags) if ev_flags is not None else None,
            })
    return rows


def binary_f1_only(y: list[int], p: list[int]) -> tuple[float, float, float, float]:
    """Return (macro_f1, pos_f1, uar, risk)."""
    if not y:
        return (0.0, 0.0, 0.0, 0.0)
    tp = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 1)
    fp = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 1)
    fn = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi == 0)
    tn = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi == 0)
    f1_1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    f1_0 = (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
    rec_1 = (tp / (tp + fn)) if (tp + fn) else 0.0
    rec_0 = (tn / (tn + fp)) if (tn + fp) else 0.0
    return ((f1_0 + f1_1) / 2.0, f1_1, (rec_0 + rec_1) / 2.0, (fp + fn) / len(y))


def select_threshold_train(y: list[int], tot: list[int]) -> int:
    """Select integer cutoff t in 1..24 maximizing train Macro-F1 (tie-break: closest to median)."""
    best_t, best_f1 = 1, -1.0
    for t in range(1, 25):
        p = [int(s >= t) for s in tot]
        mf1 = binary_f1_only(y, p)[0]
        if mf1 > best_f1:
            best_f1, best_t = mf1, t
    return best_t


def select_band_rule_v2(y: list[int], tot: list[int], cutoff: int, min_cov: float) -> tuple[int, int] | None:
    """Rule v2 (SB #14): free contiguous integer band [a, b] maximizing train Macro-F1 subject to cov >= min_cov."""
    n = len(y)
    max_tot = max(tot) if tot else 24
    best: tuple[float, float, int, int] | None = None
    best_band: tuple[int, int] | None = None
    for a in range(0, max_tot + 1):
        for b in range(a, max_tot + 1):
            keep = [i for i, s in enumerate(tot) if not (a <= s <= b)]
            cov = len(keep) / n
            if cov < min_cov - 1e-12 or not keep:
                continue
            yk = [y[i] for i in keep]
            pk = [int(tot[i] >= cutoff) for i in keep]
            mf1 = binary_f1_only(yk, pk)[0]
            # Tie-break: higher macro-F1, then higher coverage, then narrower width
            cand = (mf1, cov, -(b - a), -a)
            if best is None or cand > best:
                best = cand
                best_band = (a, b)
    return best_band


def paired_bootstrap_delta_f1(
    y: list[int],
    p_a: list[int],
    keep_a: list[bool],
    p_b: list[int],
    keep_b: list[bool],
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(y)
    ya = [yi for yi, k in zip(y, keep_a) if k]
    pa = [pi for pi, k in zip(p_a, keep_a) if k]
    yb = [yi for yi, k in zip(y, keep_b) if k]
    pb = [pi for pi, k in zip(p_b, keep_b) if k]
    obs = binary_f1_only(ya, pa)[0] - binary_f1_only(yb, pb)[0]
    deltas = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        ya_i = [y[i] for i in idx if keep_a[i]]
        pa_i = [p_a[i] for i in idx if keep_a[i]]
        yb_i = [y[i] for i in idx if keep_b[i]]
        pb_i = [p_b[i] for i in idx if keep_b[i]]
        if ya_i and yb_i:
            deltas.append(binary_f1_only(ya_i, pa_i)[0] - binary_f1_only(yb_i, pb_i)[0])
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas))]
    p_two = 2.0 * min(sum(d <= 0 for d in deltas), sum(d >= 0 for d in deltas)) / len(deltas)
    return {
        "delta": round(obs, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_two_sided": round(min(1.0, p_two), 4),
    }


def eval_d3tec_5fold(records: list[dict[str, Any]], calibrate_cutoff: bool) -> dict[str, Any]:
    """5-fold CV fold-internal band selection (Rule v2) on D3TEC."""
    folds = sorted({int(r["fold"]) for r in records})
    by_floor: dict[str, Any] = {}

    for floor in COVERAGE_FLOORS:
        oof_y, oof_pred, oof_keep, oof_tot, oof_cut = [], [], [], [], []
        fold_bands = {}
        fold_cutoffs = {}
        per_fold_f1_full, per_fold_f1_band = [], []

        for k in folds:
            tr = [r for r in records if int(r["fold"]) != k]
            te = [r for r in records if int(r["fold"]) == k]
            y_tr = [int(r["label"]) for r in tr]
            t_tr = [int(r["item_total"]) for r in tr]
            cut = select_threshold_train(y_tr, t_tr) if calibrate_cutoff else 10
            fold_cutoffs[str(k)] = cut

            band = select_band_rule_v2(y_tr, t_tr, cut, floor)
            fold_bands[str(k)] = list(band) if band is not None else None

            y_te = [int(r["label"]) for r in te]
            t_te = [int(r["item_total"]) for r in te]
            p_te = [int(s >= cut) for s in t_te]
            keep_te = [not (band[0] <= s <= band[1]) if band is not None else True for s in t_te]

            per_fold_f1_full.append(binary_f1_only(y_te, p_te)[0])
            yk = [yi for yi, kp in zip(y_te, keep_te) if kp]
            pk = [pi for pi, kp in zip(p_te, keep_te) if kp]
            per_fold_f1_band.append(binary_f1_only(yk, pk)[0] if yk else 0.0)

            oof_y.extend(y_te)
            oof_pred.extend(p_te)
            oof_keep.extend(keep_te)
            oof_tot.extend(t_te)
            oof_cut.extend([cut] * len(te))

        n = len(oof_y)
        n_kept = sum(oof_keep)
        n_def = n - n_kept
        full_m = binary_f1_only(oof_y, oof_pred)
        kept_y = [yi for yi, kp in zip(oof_y, oof_keep) if kp]
        kept_p = [pi for pi, kp in zip(oof_pred, oof_keep) if kp]
        band_m = binary_f1_only(kept_y, kept_p)

        # Symmetric baseline at exact same OOF coverage (drop smallest |tot - (cut - 0.5)|)
        dists = [(abs(s - (c - 0.5)), i) for i, (s, c) in enumerate(zip(oof_tot, oof_cut))]
        dists.sort(key=lambda x: (x[0], x[1]))
        sym_drop = {i for _, i in dists[:n_def]}
        sym_keep = [i not in sym_drop for i in range(n)]
        sym_m = binary_f1_only(
            [yi for yi, kp in zip(oof_y, sym_keep) if kp],
            [pi for pi, kp in zip(oof_pred, sym_keep) if kp],
        )

        # Random baseline at exact same OOF coverage (mean over 2000 draws + p-value)
        rng = random.Random(SEED)
        rand_f1s = []
        for _ in range(2000):
            idx = rng.sample(range(n), n_kept)
            rand_f1s.append(binary_f1_only([oof_y[i] for i in idx], [oof_pred[i] for i in idx])[0])
        rand_mean = sum(rand_f1s) / len(rand_f1s)
        rand_p = sum(x >= band_m[0] for x in rand_f1s) / len(rand_f1s)

        boot_vs_full = paired_bootstrap_delta_f1(oof_y, oof_pred, oof_keep, oof_pred, [True] * n)
        boot_vs_sym = paired_bootstrap_delta_f1(oof_y, oof_pred, oof_keep, oof_pred, sym_keep)

        # Deferred error rate vs kept error rate + gold |PHQ9 - 10| proximity
        def_err = sum(1 for yi, pi, kp in zip(oof_y, oof_pred, oof_keep) if not kp and yi != pi)
        kept_err = sum(1 for yi, pi, kp in zip(oof_y, oof_pred, oof_keep) if kp and yi != pi)

        by_floor[f"{int(round(floor * 100))}%"] = {
            "fold_cutoffs": fold_cutoffs,
            "fold_bands": fold_bands,
            "coverage": f"{n_kept}/{n} ({round(100 * n_kept / n, 1)}%)",
            "n_kept": n_kept,
            "n_deferred": n_def,
            "pooled_full": {"macro_f1": round(full_m[0], 4), "pos_f1": round(full_m[1], 4), "uar": round(full_m[2], 4), "risk": round(full_m[3], 4)},
            "pooled_band": {"macro_f1": round(band_m[0], 4), "pos_f1": round(band_m[1], 4), "uar": round(band_m[2], 4), "risk": round(band_m[3], 4)},
            "fold_mean_full_macro_f1": round(sum(per_fold_f1_full) / len(per_fold_f1_full), 4),
            "fold_mean_band_macro_f1": round(sum(per_fold_f1_band) / len(per_fold_f1_band), 4),
            "sym_same_cov": {"macro_f1": round(sym_m[0], 4), "pos_f1": round(sym_m[1], 4)},
            "rand_same_cov": {"mean_macro_f1": round(rand_mean, 4), "p_ge_band": round(rand_p, 4)},
            "boot_vs_full": boot_vs_full,
            "boot_vs_sym": boot_vs_sym,
            "kept_error_rate": round(kept_err / n_kept, 4) if n_kept else None,
            "deferred_error_rate": round(def_err / n_def, 4) if n_def else None,
        }
    return by_floor


def summarize_evidence(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r["item_total"] is not None]
    n = len(valid)
    item_stats = []
    for idx in range(8):
        ev = [r for r in valid if r["item_has_evidence"][idx]]
        noev = [r for r in valid if not r["item_has_evidence"][idx]]
        item_stats.append({
            "item": idx + 1,
            "name": PHQ8_SHORT[idx],
            "evidence_rate": round(len(ev) / n, 4) if n else None,
            "mean_score": round(sum(r["item_scores"][idx] for r in valid) / n, 4) if n else None,
            "mean_score_when_ev": round(sum(r["item_scores"][idx] for r in ev) / len(ev), 4) if ev else None,
            "mean_score_when_noev": round(sum(r["item_scores"][idx] for r in noev) / len(noev), 4) if noev else None,
        })
    tots = [r["item_total"] for r in valid]
    return {
        "n_valid": n,
        "mean_items_with_evidence": round(sum(r["n_items_with_evidence"] for r in valid) / n, 4) if n else None,
        "score_dist": {
            "min": min(tots), "median": statistics.median(tots),
            "mean": round(statistics.mean(tots), 2), "max": max(tots),
            "counts": dict(sorted(Counter(tots).items())),
        },
        "items": item_stats,
    }


def error_by_distance(records: list[dict[str, Any]], cutoff: float) -> list[dict[str, Any]]:
    valid = [r for r in records if r["item_total"] is not None]
    bins = [
        ("0.5-1.5", 0.0, 1.51),
        ("2.5-3.5", 1.51, 3.51),
        ("4.5-6.5", 3.51, 6.51),
        (">=7.5", 6.51, 99.0),
    ]
    out = []
    for name, lo, hi in bins:
        sub = [r for r in valid if lo <= abs(r["item_total"] - cutoff) < hi]
        n = len(sub)
        err = sum(1 for r in sub if int(r["item_total"] >= math.ceil(cutoff)) != r["label"])
        out.append({"bin": name, "n": n, "errors": err, "error_rate": round(err / n, 4) if n else None})
    return out


def main() -> None:
    mn5_dir = ROOT / "outputs/d3tec_band_check/mn5_run_50221585"
    daic_dir = Path("/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-phq8-items/outputs/phq8_items")

    daic_all = load_daic_phq8_items(daic_dir)
    d3_p0_14 = load_jsonl(mn5_dir / "d3tec_p0_14/responses.jsonl")
    d3_all27 = load_jsonl(mn5_dir / "d3tec_all27/responses.jsonl")
    androids = load_jsonl(mn5_dir / "androids/responses.jsonl")
    tr_agg = json.loads((mn5_dir / "turkish/aggregate_summary.json").read_text(encoding="utf-8"))

    # Gold PHQ-9 distribution for D3TEC
    gold_phq9 = [float(r["score"]) for r in d3_p0_14]

    results = {
        "d3tec_gold_phq9": {
            "n": len(gold_phq9),
            "min": min(gold_phq9),
            "median": statistics.median(gold_phq9),
            "mean": round(statistics.mean(gold_phq9), 2),
            "max": max(gold_phq9),
            "ge10": sum(x >= 10 for x in gold_phq9),
            "in_8_12": sum(8 <= x <= 12 for x in gold_phq9),
        },
        "d3tec_p0_14": {
            "summary": json.loads((mn5_dir / "d3tec_p0_14/aggregate_summary.json").read_text(encoding="utf-8")),
            "evidence": summarize_evidence(d3_p0_14),
            "band_fixed_ge10": eval_d3tec_5fold(d3_p0_14, calibrate_cutoff=False),
            "band_calibrated_cv": eval_d3tec_5fold(d3_p0_14, calibrate_cutoff=True),
            "error_by_dist_ge10": error_by_distance(d3_p0_14, 9.5),
            "error_by_dist_ge2": error_by_distance(d3_p0_14, 1.5),
            "error_by_dist_ge3": error_by_distance(d3_p0_14, 2.5),
        },
        "d3tec_all27": {
            "summary": json.loads((mn5_dir / "d3tec_all27/aggregate_summary.json").read_text(encoding="utf-8")),
            "evidence": summarize_evidence(d3_all27),
            "band_fixed_ge10": eval_d3tec_5fold(d3_all27, calibrate_cutoff=False),
            "band_calibrated_cv": eval_d3tec_5fold(d3_all27, calibrate_cutoff=True),
            "error_by_dist_ge10": error_by_distance(d3_all27, 9.5),
            "error_by_dist_ge2": error_by_distance(d3_all27, 1.5),
        },
        "daic_189": {
            "evidence": summarize_evidence(daic_all),
            "auroc": _roc_auc([r["label"] for r in daic_all], [float(r["item_total"]) for r in daic_all]),
            "error_by_dist_ge10": error_by_distance(daic_all, 9.5),
        },
        "turkish_120": {
            "summary": tr_agg,
        },
        "androids_116": {
            "summary": json.loads((mn5_dir / "androids/aggregate_summary.json").read_text(encoding="utf-8")),
            "evidence": summarize_evidence(androids),
        },
    }

    out_path = ROOT / "outputs/d3tec_band_check/analysis_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print concise key diagnostics
    print("=== SCORE DISTRIBUTIONS ===")
    print("DAIC 189   :", results["daic_189"]["evidence"]["score_dist"])
    print("D3TEC p0-14:", results["d3tec_p0_14"]["evidence"]["score_dist"])
    print("D3TEC all27:", results["d3tec_all27"]["evidence"]["score_dist"])
    print("Androids116:", results["androids_116"]["evidence"]["score_dist"])
    print("Turkish 120: mean =", tr_agg["mean_item_total"], "pred_pos =", tr_agg["pooled"]["pred_pos"], "/", tr_agg["pooled"]["gold_pos"])

    print("\n=== D3TEC p0-14 CALIBRATED 5-FOLD CV BAND (80% floor) ===")
    print(json.dumps(results["d3tec_p0_14"]["band_calibrated_cv"]["80%"], indent=2))
    print("\n=== D3TEC all27 CALIBRATED 5-FOLD CV BAND (80% floor) ===")
    print(json.dumps(results["d3tec_all27"]["band_calibrated_cv"]["80%"], indent=2))

    print("\n=== PER-ITEM EVIDENCE RATES (%) ===")
    print(f"{'Item':38s} | {'DAIC189':>7s} | {'TR120':>7s} | {'D3_p14':>7s} | {'D3_27':>7s} | {'And116':>7s}")
    for i in range(8):
        d = results["daic_189"]["evidence"]["items"][i]["evidence_rate"] * 100
        t = tr_agg["item_evidence_stats"][i]["evidence_rate"] * 100
        p14 = results["d3tec_p0_14"]["evidence"]["items"][i]["evidence_rate"] * 100
        a27 = results["d3tec_all27"]["evidence"]["items"][i]["evidence_rate"] * 100
        an = results["androids_116"]["evidence"]["items"][i]["evidence_rate"] * 100
        print(f"{PHQ8_SHORT[i]:38s} | {d:6.1f}% | {t:6.1f}% | {p14:6.1f}% | {a27:6.1f}% | {an:6.1f}%")
    print(f"{'Mean items w/ evidence (out of 8)':38s} | "
          f"{results['daic_189']['evidence']['mean_items_with_evidence']:7.2f} | "
          f"{tr_agg['mean_items_with_evidence']:7.2f} | "
          f"{results['d3tec_p0_14']['evidence']['mean_items_with_evidence']:7.2f} | "
          f"{results['d3tec_all27']['evidence']['mean_items_with_evidence']:7.2f} | "
          f"{results['androids_116']['evidence']['mean_items_with_evidence']:7.2f}")

    print("\n=== ERROR BY DISTANCE FROM CUTOFF ===")
    print("DAIC 189 (|tot - 9.5|):", results["daic_189"]["error_by_dist_ge10"])
    print("TR 120   (|tot - 9.5|):", tr_agg["error_by_distance_from_9_5"])
    print("D3TEC p0-14 (|tot - 1.5|, t>=2):", results["d3tec_p0_14"]["error_by_dist_ge2"])
    print("D3TEC p0-14 (|tot - 2.5|, t>=3):", results["d3tec_p0_14"]["error_by_dist_ge3"])


if __name__ == "__main__":
    main()
