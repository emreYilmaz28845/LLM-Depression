#!/usr/bin/env python3
"""Reproducible reject-band [7, 9], Kimi cascade, and Turkish borderline consistency analysis (Item #7)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import f1_score, recall_score


def load_map(path: Path) -> dict[str, dict]:
    return {str(r["subject_id"]): r for r in map(json.loads, path.read_text().splitlines()) if r}


def load_daic_test_gold(csv_path: Path) -> dict[str, dict]:
    out = {}
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            out[str(r["Participant_ID"]).strip()] = {"score": float(r["PHQ_Score"]), "y": int(float(r["PHQ_Binary"]))}
    return out


def eval_binary(y: list[int], p: list[int]) -> dict:
    return {
        "n": len(y),
        "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
        "pos_f1": round(float(f1_score(y, p, pos_label=1)), 4),
        "uar": round(float(recall_score(y, p, average="macro")), 4),
        "errors": int(sum(a != b for a, b in zip(y, p))),
    }


def analyze_band_and_cascade(gold: dict[str, dict], primary: dict[str, dict], cascade_target: dict[str, dict] | None,
                             lo: int = 7, hi: int = 9, cutoff: float = 10.0, border_lo: float = 7.0,
                             border_hi: float = 12.0, cascade_use_pred: bool = False) -> dict:
    sids = sorted(set(gold) & set(primary))
    ab = [s for s in sids if lo <= primary[s]["phq8_total"] <= hi]
    de = [s for s in sids if s not in ab]
    ab_dist = [abs(gold[s]["score"] - cutoff) for s in ab]
    de_dist = [abs(gold[s]["score"] - cutoff) for s in de]
    pval = float(mannwhitneyu(ab_dist, de_dist, alternative="less").pvalue) if ab and de else 1.0
    out = {
        "n": len(sids), "band": [lo, hi], "abstained": len(ab), "coverage": round(len(de) / len(sids), 4),
        "full": eval_binary([gold[s]["y"] for s in sids], [int(primary[s]["phq8_total"] >= 10) for s in sids]),
        "decided": eval_binary([gold[s]["y"] for s in de], [int(primary[s]["phq8_total"] >= 10) for s in de]),
        "dist_to_cutoff_abstained_mean": round(float(np.mean(ab_dist)), 4) if ab_dist else None,
        "dist_to_cutoff_decided_mean": round(float(np.mean(de_dist)), 4) if de_dist else None,
        "mannwhitney_p": round(pval, 6),
        "in_gold_border_abstained": sum(border_lo <= gold[s]["score"] <= border_hi for s in ab),
        "in_gold_border_decided": sum(border_lo <= gold[s]["score"] <= border_hi for s in de),
    }
    if cascade_target is not None:
        def cpred(s: str) -> int:
            return int(cascade_target[s]["pred"]) if cascade_use_pred else int(cascade_target[s]["phq8_total"] >= 10)
        casc_preds = [cpred(s) if s in ab else int(primary[s]["phq8_total"] >= 10) for s in sids]
        out["cascade_full"] = eval_binary([gold[s]["y"] for s in sids], casc_preds)
        out["cascade_routed_errors"] = int(sum(cpred(s) != gold[s]["y"] for s in ab))
    return out


def analyze_borderline_vs_clear(gold: dict[str, dict], preds: dict[str, dict], border_lo: float = 13.0,
                                border_hi: float = 21.0) -> dict:
    sids = sorted(set(gold) & set(preds))
    bord = [s for s in sids if border_lo <= gold[s]["score"] <= border_hi]
    clr = [s for s in sids if s not in bord]
    dist_b = [abs(preds[s]["phq8_total"] - 9.5) for s in bord]
    dist_c = [abs(preds[s]["phq8_total"] - 9.5) for s in clr]
    pval = float(mannwhitneyu(dist_b, dist_c, alternative="less").pvalue) if bord and clr else 1.0
    return {
        "n_borderline": len(bord), "n_clear": len(clr),
        "acc_borderline": round(float(np.mean([(preds[s]["phq8_total"] >= 10) == gold[s]["y"] for s in bord])), 4),
        "acc_clear": round(float(np.mean([(preds[s]["phq8_total"] >= 10) == gold[s]["y"] for s in clr])), 4),
        "pred_dist_borderline": round(float(np.mean(dist_b)), 4),
        "pred_dist_clear": round(float(np.mean(dist_c)), 4),
        "mannwhitney_p": round(pval, 6),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold-csv", type=Path, help="DAIC full_test_split.csv (omit for Turkish JSONL scores)")
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--cascade", type=Path)
    ap.add_argument("--cascade-use-pred", action="store_true")
    ap.add_argument("--band-lo", type=int, default=7)
    ap.add_argument("--band-hi", type=int, default=9)
    ap.add_argument("--cutoff", type=float, default=10.0)
    ap.add_argument("--border-lo", type=float, default=7.0)
    ap.add_argument("--border-hi", type=float, default=12.0)
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)
    primary = load_map(a.primary)
    gold = (load_daic_test_gold(a.gold_csv) if a.gold_csv
            else {s: {"score": float(r["score"]), "y": int(r["label"])} for s, r in primary.items()})
    casc = load_map(a.cascade) if a.cascade else None
    res = {
        "band_and_cascade": analyze_band_and_cascade(
            gold, primary, casc, a.band_lo, a.band_hi, a.cutoff, a.border_lo, a.border_hi, a.cascade_use_pred
        ),
        "borderline_vs_clear": analyze_borderline_vs_clear(gold, primary, a.border_lo, a.border_hi),
    }
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
