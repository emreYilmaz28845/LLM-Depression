#!/usr/bin/env python3
"""Todo #43 comparison analysis: Qwen3.8-27B LoRA + PHQ-8 score vs Base zero-shot PHQ-8 and LoRA binary.

Computes:
- DAIC official test (n=47):
  - Per-seed (s1337, s2024, s7) and 3-seed mean ± SD for LoRA + PHQ-8 (sum >= 10, INVALID = wrong)
  - 3-seed majority vote & mean PHQ-8 score ensemble
  - Score accuracy vs gold PHQ-8 (`full_test_split.csv`): MAE, RMSE, bias, Spearman, Pearson, AUROC
  - Paired stratified bootstrap (B=5000, seed=0) vs:
    1. Base Qwen3.8-27B zero-shot PHQ-8 (`phq8_test/responses.jsonl`)
    2. LoRA binary label predictions (`standalone_eval/predictions_subject_level.csv` for each seed)
- Turkish 5-fold outer CV (n=120, s1337):
  - Reads aggregate `turkish_s1337/metrics.json` (zero Turkish text or participant IDs synced locally)
  - Compares against base Qwen3.8-27B zero-shot PHQ-8 (`todo29_turkish_mn5.json`) and LoRA binary s1337

Writes compact comparison JSON + markdown report to `--out-dir`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_gold_phq8(csv_path: Path) -> dict[str, tuple[int, float]]:
    out: dict[str, tuple[int, float]] = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = str(r["Participant_ID"]).strip()
            lbl = int(r["PHQ_Binary"])
            score = float(r["PHQ_Score"])
            out[sid] = (lbl, score)
    return out


def load_phq8_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = str(r["subject_id"])
        assert sid not in out, f"Duplicate subject {sid} in {path}"
        out[sid] = r
    return out


def load_lora_binary_csv(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = str(r["subject_id"]).strip()
            margin = float(r["dep_score"]) - float(r["non_score"])
            out[sid] = {
                "label": int(float(r["label"])),
                "pred": int(float(r["prediction"])),
                "score": margin,
            }
    return out


def _div(a, b):
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape, dtype=float), where=np.asarray(b) != 0)


def binary_metrics_vec(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    tp = ((p == 1) & (y == 1)).sum(-1).astype(float)
    fn = ((p == 0) & (y == 1)).sum(-1).astype(float)
    fp = ((p == 1) & (y == 0)).sum(-1).astype(float)
    tn = ((p == 0) & (y == 0)).sum(-1).astype(float)
    f1p = _div(2 * tp, 2 * tp + fp + fn)
    f1n = _div(2 * tn, 2 * tn + fn + fp)
    se = _div(tp, tp + fn)
    sp = _div(tn, tn + fp)
    return {
        "macro_f1": (f1p + f1n) / 2.0,
        "pos_f1": f1p,
        "uar": (se + sp) / 2.0,
        "accuracy": (tp + tn) / y.shape[-1],
        "sensitivity": se,
        "specificity": sp,
        "precision": _div(tp, tp + fp),
    }


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def _ranks(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    r = np.zeros(len(v), dtype=float)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    da, db = a - a.mean(), b - b.mean()
    denom = float(np.sqrt((da * da).sum() * (db * db).sum()))
    return float((da * db).sum() / denom) if denom > 0 else float("nan")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_ranks(a), _ranks(b))


def eval_phq8_arm(
    ids: list[str],
    y: np.ndarray,
    gold_phq8: np.ndarray,
    preds: np.ndarray,
    totals: np.ndarray,
    invalid: int,
) -> dict[str, Any]:
    bm = binary_metrics_vec(y, preds)
    tp = int(((preds == 1) & (y == 1)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    diffs = totals - gold_phq8
    return {
        "n": len(ids),
        "invalid": invalid,
        "macro_f1": round(float(bm["macro_f1"]), 4),
        "pos_f1": round(float(bm["pos_f1"]), 4),
        "uar": round(float(bm["uar"]), 4),
        "accuracy": round(float(bm["accuracy"]), 4),
        "sensitivity": round(float(bm["sensitivity"]), 4),
        "specificity": round(float(bm["specificity"]), 4),
        "precision": round(float(bm["precision"]), 4),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "auroc": round(_auroc(y, totals), 4),
        "mae": round(float(np.abs(diffs).mean()), 4),
        "rmse": round(float(np.sqrt((diffs * diffs).mean())), 4),
        "bias": round(float(diffs.mean()), 4),
        "spearman": round(_spearman(totals, gold_phq8), 4),
        "pearson": round(_pearson(totals, gold_phq8), 4),
        "pred_mean": round(float(totals.mean()), 3),
        "pred_sd": round(float(totals.std(ddof=1)), 3),
    }


def eval_binary_arm(ids: list[str], y: np.ndarray, preds: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    bm = binary_metrics_vec(y, preds)
    tp = int(((preds == 1) & (y == 1)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    return {
        "n": len(ids),
        "invalid": 0,
        "macro_f1": round(float(bm["macro_f1"]), 4),
        "pos_f1": round(float(bm["pos_f1"]), 4),
        "uar": round(float(bm["uar"]), 4),
        "accuracy": round(float(bm["accuracy"]), 4),
        "sensitivity": round(float(bm["sensitivity"]), 4),
        "specificity": round(float(bm["specificity"]), 4),
        "precision": round(float(bm["precision"]), 4),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "auroc": round(_auroc(y, scores), 4),
    }


def paired_bootstrap_diff(
    y: np.ndarray,
    arm_a_preds: list[np.ndarray],
    arm_b_preds: list[np.ndarray],
    idx: np.ndarray,
) -> dict[str, Any]:
    out = {}
    for metric in ("macro_f1", "pos_f1", "uar"):
        a_draws = np.mean([binary_metrics_vec(y[idx], p[idx])[metric] for p in arm_a_preds], axis=0)
        b_draws = np.mean([binary_metrics_vec(y[idx], p[idx])[metric] for p in arm_b_preds], axis=0)
        d = a_draws - b_draws
        pt = float(
            np.mean([binary_metrics_vec(y, p)[metric] for p in arm_a_preds])
            - np.mean([binary_metrics_vec(y, p)[metric] for p in arm_b_preds])
        )
        p_val = float(min(1.0, 2.0 * min((d <= 1e-12).mean(), (d >= -1e-12).mean())))
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[metric] = {
            "diff": round(pt, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p": round(p_val, 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--base-daic-phq8",
        type=Path,
        default=Path("/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_test/responses.jsonl"),
    )
    ap.add_argument(
        "--gold-daic-csv",
        type=Path,
        default=Path("/media/emre/Backup/english-depression-dataset/full_test_split.csv"),
    )
    ap.add_argument(
        "--base-tr-json",
        type=Path,
        default=Path("/home/emre/Projects/AudioLLM/LLM-Depression/outputs/reject_band_analysis/todo29_turkish_mn5.json"),
    )
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = args.out_dir
    gold = load_gold_phq8(args.gold_daic_csv)
    base_daic = load_phq8_jsonl(args.base_daic_phq8)
    ids = sorted(base_daic, key=lambda s: int(s))
    assert set(ids) == set(gold), "DAIC test subject mismatch vs gold CSV"

    y = np.array([gold[i][0] for i in ids], dtype=int)
    gold_phq8 = np.array([gold[i][1] for i in ids], dtype=float)
    for i in ids:
        assert int(base_daic[i]["label"]) == gold[i][0], f"Label mismatch for {i}"

    def extract_phq8(d: dict[str, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, int]:
        preds = np.array([int(d[i]["pred"]) if d[i].get("pred") in (0, 1) else 1 - gold[i][0] for i in ids], dtype=int)
        totals = np.array([float(d[i]["phq8_total"]) for i in ids], dtype=float)
        inv = sum(d[i].get("pred") not in (0, 1) for i in ids)
        return preds, totals, inv

    base_p, base_t, base_inv = extract_phq8(base_daic)
    daic_results: dict[str, Any] = {
        "n": len(ids),
        "n_pos": int(y.sum()),
        "gold_phq8_mean": round(float(gold_phq8.mean()), 3),
        "base_zeroshot_phq8": eval_phq8_arm(ids, y, gold_phq8, base_p, base_t, base_inv),
        "lora_phq8_seeds": {},
        "lora_binary_seeds": {},
    }

    seeds = ("daic_s1337", "daic_s2024", "daic_s7")
    lora_phq8_preds, lora_phq8_totals = [], []
    lora_bin_preds = []
    for s in seeds:
        rec = load_phq8_jsonl(out_dir / s / "responses.jsonl")
        assert sorted(rec, key=lambda x: int(x)) == ids
        lp, lt, linv = extract_phq8(rec)
        lora_phq8_preds.append(lp)
        lora_phq8_totals.append(lt)
        daic_results["lora_phq8_seeds"][s] = eval_phq8_arm(ids, y, gold_phq8, lp, lt, linv)

        bin_csv = out_dir / "baselines" / "lora_binary" / s / "predictions_subject_level.csv"
        if bin_csv.is_file():
            b = load_lora_binary_csv(bin_csv)
            assert set(b) == set(ids), f"Binary CSV mismatch for {s}"
            bp = np.array([b[i]["pred"] for i in ids], dtype=int)
            bs = np.array([b[i]["score"] for i in ids], dtype=float)
            lora_bin_preds.append(bp)
            daic_results["lora_binary_seeds"][s] = eval_binary_arm(ids, y, bp, bs)

    # 3-seed mean ± SD
    def agg_seeds(d: dict[str, dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
        out = {}
        for k in keys:
            vals = [d[s][k] for s in seeds if s in d]
            if vals:
                out[k] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                }
        return out

    daic_results["lora_phq8_3seed_mean"] = agg_seeds(
        daic_results["lora_phq8_seeds"],
        ("macro_f1", "pos_f1", "uar", "accuracy", "auroc", "mae", "rmse", "bias", "spearman", "pearson"),
    )
    if lora_bin_preds:
        daic_results["lora_binary_3seed_mean"] = agg_seeds(
            daic_results["lora_binary_seeds"],
            ("macro_f1", "pos_f1", "uar", "accuracy", "auroc"),
        )

    # 3-seed ensemble (mean PHQ-8 total >= 10, and majority vote)
    mean_tot = np.mean(lora_phq8_totals, axis=0)
    ens_score_pred = (mean_tot >= 10.0).astype(int)
    ens_maj_pred = (np.sum(lora_phq8_preds, axis=0) >= 2).astype(int)
    daic_results["lora_phq8_3seed_mean_score_ens"] = eval_phq8_arm(ids, y, gold_phq8, ens_score_pred, mean_tot, 0)
    daic_results["lora_phq8_3seed_majority_ens"] = eval_phq8_arm(ids, y, gold_phq8, ens_maj_pred, mean_tot, 0)

    # Paired stratified bootstrap (B=5000, seed=0)
    rng = np.random.default_rng(args.seed)
    pos_i, neg_i = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.concatenate([rng.choice(pos_i, (args.n_boot, len(pos_i))), rng.choice(neg_i, (args.n_boot, len(neg_i)))], axis=1)

    daic_results["paired_bootstrap"] = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "lora_phq8_3seed_mean_vs_base_zs_phq8": paired_bootstrap_diff(y, lora_phq8_preds, [base_p], idx),
        "lora_phq8_3seed_ens_vs_base_zs_phq8": paired_bootstrap_diff(y, [ens_score_pred], [base_p], idx),
    }
    if lora_bin_preds:
        daic_results["paired_bootstrap"]["lora_phq8_3seed_mean_vs_lora_binary_3seed_mean"] = paired_bootstrap_diff(
            y, lora_phq8_preds, lora_bin_preds, idx
        )
        for s_idx, s in enumerate(seeds):
            daic_results["paired_bootstrap"][f"{s}_phq8_vs_binary"] = paired_bootstrap_diff(
                y, [lora_phq8_preds[s_idx]], [lora_bin_preds[s_idx]], idx
            )

    # Turkish aggregate summary
    tr_lora = json.loads((out_dir / "turkish_s1337" / "metrics.json").read_text(encoding="utf-8"))
    tr_base_full_macro_f1 = None
    if args.base_tr_json.is_file():
        tr_base = json.loads(args.base_tr_json.read_text(encoding="utf-8"))
        tr_base_full_macro_f1 = tr_base["models"]["qwen0_phq8"]["confidence_comparison"]["signals"]["rule_v2_band_first"]["full_macro_f1"]

    report = {
        "daic": daic_results,
        "turkish": {
            "lora_phq8_s1337": tr_lora,
            "base_zeroshot_phq8_pooled_macro_f1_ref": tr_base_full_macro_f1,
        },
    }
    (out_dir / "comparison_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
