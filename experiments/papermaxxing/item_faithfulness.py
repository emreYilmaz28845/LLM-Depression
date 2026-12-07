"""Papermaxxing item 5: are the item-level explanations faithful to the true PHQ-8 items?

Zero-shot v4 prompt: the model scores the eight PHQ-8 items (0-3) with its explanation; the label is the
item sum >= 10. DAIC train+dev (142) has the true per-item scores, test has only the total. Per item:
Spearman rho, quadratic-weighted Cohen kappa, exact agreement, mean bias (model - true), and the share of
true-severe items (>= 2) the model scored >= 2 (sensitivity). Read-only, deterministic.

Usage: python experiments/papermaxxing/item_faithfulness.py --run NAME=DIR [--run ...]
       --phq-csv TRAIN.csv --phq-csv DEV.csv --out OUT_DIR
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

ITEMS = ["NoInterest", "Depressed", "Sleep", "Tired", "Appetite", "Failure", "Concentrating", "Moving"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--phq-csv", action="append", required=True, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    true = {}
    for path in a.phq_csv:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                vals = [row[f"PHQ8_{k}"].strip() for k in ITEMS]
                if all(vals):  # a few rows miss an item score: left out (count reported)
                    true[str(int(row["Participant_ID"]))] = [int(v) for v in vals]
    report, lines = {}, []
    for spec in a.run:
        name, d = spec.split("=", 1)
        rows = [json.loads(x) for x in (Path(d) / "responses.jsonl").read_text().splitlines() if x.strip()]
        ok = [r for r in rows if r.get("phq8_items") and r["subject_id"] in true]
        M = np.array([r["phq8_items"] for r in ok]); T = np.array([true[r["subject_id"]] for r in ok])
        per = {}
        for k, item in enumerate(ITEMS):
            m, t = M[:, k], T[:, k]
            sev = t >= 2
            per[item] = {"spearman": round(float(spearmanr(m, t)[0]), 3),
                         "qwk": round(float(cohen_kappa_score(t, m, weights="quadratic")), 3),
                         "exact": round(float((m == t).mean()), 3), "bias": round(float((m - t).mean()), 2),
                         "severe_n": int(sev.sum()),
                         "severe_hit": round(float((m[sev] >= 2).mean()), 3) if sev.any() else None,
                         "mean_true": round(float(t.mean()), 2), "mean_model": round(float(m.mean()), 2)}
        tot = spearmanr(M.sum(1), T.sum(1))[0]
        report[name] = {"dir": d, "n_rows": len(rows), "n_scored": len(ok), "total_spearman": round(float(tot), 3),
                        "items": per,
                        "median_item_spearman": round(float(np.median([v["spearman"] for v in per.values()])), 3)}
        lines += [f"## {name} (n={len(ok)} of {len(rows)}; total-score Spearman {tot:.3f})", "",
                  "| Item | Spearman | weighted κ | exact | bias | true ≥2 caught |", "|---|---|---|---|---|---|"]
        for item, v in per.items():
            hit = f"{v['severe_hit']:.2f} (n={v['severe_n']})" if v["severe_hit"] is not None else "-"
            lines.append(f"| {item} | {v['spearman']:.2f} | {v['qwk']:.2f} | {v['exact']:.2f} | {v['bias']:+.2f} | {hit} |")
        lines.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "item_faithfulness.json").write_text(json.dumps(report, indent=1))
    md = ["# PHQ-8 item faithfulness, DAIC train+dev (true item scores available only there)", ""] + lines
    (a.out / "ITEM_FAITHFULNESS.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
