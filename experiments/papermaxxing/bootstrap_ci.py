"""Papermaxxing item 3: bootstrap 95% CIs for the DAIC official-test (47) LLM label runs.

Subjects are resampled with replacement within each gold class (class counts fixed, 10000 draws, seed 0).
Per run: macro-F1, positive-F1, UAR with percentile CIs. Paired: the same draws give CIs of
(reference - run) for every run against the reference (Qwen3.8 142-shot + explanation, PR 331).
INVALID answers count as the wrong class. Read-only on the run directories; deterministic.

Usage: python experiments/papermaxxing/bootstrap_ci.py --runs runs.json --out OUT_DIR
runs.json: [{"name": ..., "dir": ..., "kind": "label" | "v4_calibrated", "calibration": path?}, ...]
           the first entry is the reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_BOOT, SEED = 10000, 0


def load_preds(entry: dict) -> dict[str, tuple[int, int]]:
    rows = [json.loads(x) for x in (Path(entry["dir"]) / "responses.jsonl").read_text().splitlines() if x.strip()]
    out = {}
    if entry.get("kind", "label") == "v4_calibrated":
        coef = json.loads(Path(entry["calibration"]).read_text())["coef"]
        w = np.array([coef[f"item{i}"] for i in range(1, 9)])
        for r in rows:
            items = r.get("phq8_items")
            pred = int(coef["intercept"] + float(np.dot(w, items)) >= 10) if items else 1 - r["label"]
            out[r["subject_id"]] = (r["label"], pred)
    else:
        for r in rows:
            out[r["subject_id"]] = (r["label"], r["pred"] if r["pred"] in (0, 1) else 1 - r["label"])
    return out


def metrics(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Vectorised over the last axis: y, p shape (..., n). Returns (..., 3) macro-F1, pos-F1, UAR."""
    tp = ((p == 1) & (y == 1)).sum(-1); fn = ((p == 0) & (y == 1)).sum(-1)
    fp = ((p == 1) & (y == 0)).sum(-1); tn = ((p == 0) & (y == 0)).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1p = np.nan_to_num(2 * tp / (2 * tp + fp + fn)); f1n = np.nan_to_num(2 * tn / (2 * tn + fn + fp))
        uar = (np.nan_to_num(tp / (tp + fn)) + np.nan_to_num(tn / (tn + fp))) / 2
    return np.stack([(f1p + f1n) / 2, f1p, uar], -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="DAIC official test")
    a = ap.parse_args()
    runs = json.loads(a.runs.read_text())
    preds = {e["name"]: load_preds(e) for e in runs}
    ids = sorted(preds[runs[0]["name"]], key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    for name, d in preds.items():
        if sorted(d) != sorted(ids):
            raise SystemExit(f"{name}: subject set differs from the reference")
    y = np.array([preds[runs[0]["name"]][s][0] for s in ids])
    for name, d in preds.items():
        if [d[s][0] for s in ids] != y.tolist():
            raise SystemExit(f"{name}: gold labels differ")
    P = {n: np.array([d[s][1] for s in ids]) for n, d in preds.items()}
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.concatenate([rng.choice(pos, (N_BOOT, len(pos))), rng.choice(neg, (N_BOOT, len(neg)))], 1)
    yb = y[idx]
    boot = {n: metrics(yb, p[idx]) for n, p in P.items()}
    ref = runs[0]["name"]
    names = ["macro_f1", "positive_f1", "uar"]
    report = {"n_subjects": len(ids), "n_positive": int(y.sum()), "n_boot": N_BOOT, "seed": SEED,
              "stratified_by_gold_class": True, "reference": ref, "runs": {}}
    for e in runs:
        n = e["name"]
        point = metrics(y, P[n])
        r = {"dir": e["dir"], "kind": e.get("kind", "label")}
        for k, m in enumerate(names):
            lo, hi = np.percentile(boot[n][:, k], [2.5, 97.5])
            r[m] = {"point": round(float(point[k]), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
        if n != ref:
            r["paired_ref_minus_run"] = {}
            for k, m in enumerate(names):
                diff = boot[ref][:, k] - boot[n][:, k]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                r["paired_ref_minus_run"][m] = {
                    "point": round(float(metrics(y, P[ref])[k] - point[k]), 4),
                    "ci95": [round(float(lo), 4), round(float(hi), 4)],
                    "excludes_0": bool(lo > 0 or hi < 0)}
            r["n_disagree_with_ref"] = int((P[n] != P[ref]).sum())
        report["runs"][n] = r
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "bootstrap_ci.json").write_text(json.dumps(report, indent=1))
    lines = [f"# {a.title} (n={len(ids)}, {int(y.sum())} depressed): bootstrap 95% CIs",
             "", f"Stratified subject bootstrap, {N_BOOT} draws, seed {SEED}. Paired column: reference "
             f"({ref}) minus the run, same draws; * = CI excludes 0.", "",
             "| Run | macro-F1 [95% CI] | pos-F1 [95% CI] | UAR [95% CI] | ref − run macro-F1 [95% CI] | disagree |",
             "|---|---|---|---|---|---|"]
    for e in runs:
        r = report["runs"][e["name"]]
        cell = lambda m: f"{r[m]['point']:.3f} [{r[m]['ci95'][0]:.3f}, {r[m]['ci95'][1]:.3f}]"
        if "paired_ref_minus_run" in r:
            d = r["paired_ref_minus_run"]["macro_f1"]
            pair = f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]{' *' if d['excludes_0'] else ''}"
            dis = str(r["n_disagree_with_ref"])
        else:
            pair, dis = "reference", "-"
        lines.append(f"| {e['name']} | {cell('macro_f1')} | {cell('positive_f1')} | {cell('uar')} | {pair} | {dis} |")
    (a.out / "BOOTSTRAP_CI.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
