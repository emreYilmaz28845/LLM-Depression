#!/usr/bin/env python3
"""Reproducible PHQ-8 per-item accuracy and Kimi-vs-Qwen agreement analysis (Item #3).

Evaluates:
  - DAIC train+dev (n=142): Kimi K3.1 Pro and Qwen3.8-27B zero-shot PHQ-8 (0-3) vs DAIC gold per-item scores
    (exact match, within +-1, MAE, bias, Spearman rho, quadratic weighted kappa, total MAE/F1/AUROC, paired bootstrap).
  - DAIC official test (n=47): Kimi vs Qwen per-item agreement + total score vs gold PHQ_Score (no gold items in test).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

ITEMS = [
    ("PHQ8_NoInterest", "1. Anhedonia"),
    ("PHQ8_Depressed", "2. Depressed mood"),
    ("PHQ8_Sleep", "3. Sleep"),
    ("PHQ8_Tired", "4. Tired / energy"),
    ("PHQ8_Appetite", "5. Appetite"),
    ("PHQ8_Failure", "6. Failure / guilt"),
    ("PHQ8_Concentrating", "7. Concentrating"),
    ("PHQ8_Moving", "8. Psychomotor"),
]


def load_jsonl(path: Path) -> dict[str, dict]:
    return {str(r["subject_id"]): r for r in map(json.loads, path.read_text().splitlines()) if r}


def load_daic_gold_traindev(daic_dir: Path) -> dict[str, dict]:
    gold = {}
    for fn in ("train_split_Depression_AVEC2017.csv", "dev_split_Depression_AVEC2017.csv"):
        with (daic_dir / fn).open() as f:
            for r in csv.DictReader(f):
                sid = str(r["Participant_ID"]).strip()
                vals = [int(float(r[c].strip())) if r[c].strip() != "" else None for c, _ in ITEMS]
                gold[sid] = {"items": vals, "score": int(float(r["PHQ8_Score"])), "binary": int(float(r["PHQ8_Binary"]))}
    return gold


def load_daic_gold_test(daic_dir: Path) -> dict[str, dict]:
    gold = {}
    with (daic_dir / "full_test_split.csv").open() as f:
        for r in csv.DictReader(f):
            sid = str(r["Participant_ID"]).strip()
            gold[sid] = {"score": int(float(r["PHQ_Score"])), "binary": int(float(r["PHQ_Binary"]))}
    return gold


def item_stats(pred: list[int], target: list[int]) -> dict:
    a, b = np.asarray(pred, float), np.asarray(target, float)
    rho = float(spearmanr(a, b).statistic) if (np.std(a) > 0 and np.std(b) > 0) else float("nan")
    qwk = float(cohen_kappa_score(a.astype(int), b.astype(int), weights="quadratic", labels=[0, 1, 2, 3]))
    return {
        "n": int(len(a)), "target_mean": round(float(b.mean()), 4), "pred_mean": round(float(a.mean()), 4),
        "bias": round(float((a - b).mean()), 4), "mae": round(float(np.abs(a - b).mean()), 4),
        "exact": round(float(np.mean(a == b)), 4), "within1": round(float(np.mean(np.abs(a - b) <= 1)), 4),
        "rho": round(rho, 4), "qwk": round(qwk, 4),
    }


def total_stats(pred: np.ndarray, gold_score: np.ndarray, gold_bin: np.ndarray) -> dict:
    y_hat = (pred >= 10).astype(int)
    return {
        "n": int(len(pred)), "gold_mean": round(float(gold_score.mean()), 4), "pred_mean": round(float(pred.mean()), 4),
        "bias": round(float((pred - gold_score).mean()), 4), "mae": round(float(np.abs(pred - gold_score).mean()), 4),
        "rho": round(float(spearmanr(pred, gold_score).statistic), 4),
        "r": round(float(pearsonr(pred, gold_score).statistic), 4),
        "macro_f1": round(float(f1_score(gold_bin, y_hat, average="macro")), 4),
        "pos_f1": round(float(f1_score(gold_bin, y_hat, pos_label=1)), 4),
        "auroc": round(float(roc_auc_score(gold_bin, pred)), 4),
    }


def analyze_traindev(gold_td: dict, kimi_td: dict, qwen_td: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    sids = sorted(set(gold_td) & set(kimi_td) & set(qwen_td), key=int)
    per_item = []
    for idx, (_, label) in enumerate(ITEMS):
        kp, qp, gp = [], [], []
        for s in sids:
            g = gold_td[s]["items"][idx]
            if g is not None:
                kp.append(kimi_td[s]["phq8_items"][idx])
                qp.append(qwen_td[s]["phq8_items"][idx])
                gp.append(g)
        per_item.append({"item": label, "kimi_vs_gold": item_stats(kp, gp), "qwen_vs_gold": item_stats(qp, gp),
                         "kimi_vs_qwen": item_stats(kp, qp)})
    g_tot = np.array([gold_td[s]["score"] for s in sids], float)
    y_bin = np.array([gold_td[s]["binary"] for s in sids], int)
    k_tot = np.array([kimi_td[s]["phq8_total"] for s in sids], float)
    q_tot = np.array([qwen_td[s]["phq8_total"] for s in sids], float)
    rng = np.random.default_rng(seed)
    d_mae, d_f1 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(sids), size=len(sids))
        d_mae.append(float(np.abs(k_tot[i] - g_tot[i]).mean() - np.abs(q_tot[i] - g_tot[i]).mean()))
        d_f1.append(float(f1_score(y_bin[i], (k_tot[i] >= 10).astype(int), average="macro")
                          - f1_score(y_bin[i], (q_tot[i] >= 10).astype(int), average="macro")))
    return {
        "n": len(sids), "per_item": per_item,
        "item_mean_mae": {"kimi": round(float(np.mean([x["kimi_vs_gold"]["mae"] for x in per_item])), 4),
                          "qwen": round(float(np.mean([x["qwen_vs_gold"]["mae"] for x in per_item])), 4)},
        "item_mean_qwk": {"kimi": round(float(np.mean([x["kimi_vs_gold"]["qwk"] for x in per_item])), 4),
                          "qwen": round(float(np.mean([x["qwen_vs_gold"]["qwk"] for x in per_item])), 4)},
        "total_kimi": total_stats(k_tot, g_tot, y_bin),
        "total_qwen": total_stats(q_tot, g_tot, y_bin),
        "bootstrap_kimi_minus_qwen": {
            "n_boot": n_boot, "seed": seed,
            "d_mae": [round(float(np.mean(d_mae)), 4), round(float(np.percentile(d_mae, 2.5)), 4),
                      round(float(np.percentile(d_mae, 97.5)), 4)],
            "d_macro_f1": [round(float(np.mean(d_f1)), 4), round(float(np.percentile(d_f1, 2.5)), 4),
                           round(float(np.percentile(d_f1, 97.5)), 4)],
        },
    }


def analyze_test47(gold_te: dict, kimi_te: dict, qwen_te: dict) -> dict:
    sids = sorted(set(gold_te) & set(kimi_te) & set(qwen_te), key=int)
    per_item = [
        {"item": label, "kimi_vs_qwen": item_stats([kimi_te[s]["phq8_items"][i] for s in sids],
                                                    [qwen_te[s]["phq8_items"][i] for s in sids])}
        for i, (_, label) in enumerate(ITEMS)
    ]
    g_te = np.array([gold_te[s]["score"] for s in sids], float)
    y_te = np.array([gold_te[s]["binary"] for s in sids], int)
    k_te = np.array([kimi_te[s]["phq8_total"] for s in sids], float)
    q_te = np.array([qwen_te[s]["phq8_total"] for s in sids], float)
    return {
        "n": len(sids), "per_item": per_item,
        "total_kimi": total_stats(k_te, g_te, y_te),
        "total_qwen": total_stats(q_te, g_te, y_te),
        "kimi_vs_qwen_total": {"diff": round(float((k_te - q_te).mean()), 4),
                               "mae": round(float(np.abs(k_te - q_te).mean()), 4),
                               "rho": round(float(spearmanr(k_te, q_te).statistic), 4)},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--daic-dir", type=Path, required=True)
    ap.add_argument("--kimi-traindev", type=Path, required=True)
    ap.add_argument("--qwen-traindev", type=Path, required=True)
    ap.add_argument("--kimi-test", type=Path)
    ap.add_argument("--qwen-test", type=Path)
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args(argv)
    out = {"traindev": analyze_traindev(load_daic_gold_traindev(a.daic_dir),
                                        load_jsonl(a.kimi_traindev), load_jsonl(a.qwen_traindev))}
    if a.kimi_test and a.qwen_test:
        out["test47"] = analyze_test47(load_daic_gold_test(a.daic_dir),
                                       load_jsonl(a.kimi_test), load_jsonl(a.qwen_test))
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=2))
    print(json.dumps({"traindev_item_mae": out["traindev"]["item_mean_mae"],
                      "traindev_kimi_f1": out["traindev"]["total_kimi"]["macro_f1"],
                      "traindev_qwen_f1": out["traindev"]["total_qwen"]["macro_f1"],
                      "out_json": str(a.out_json)}))


if __name__ == "__main__":
    main()
