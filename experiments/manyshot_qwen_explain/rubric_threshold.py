"""Pick the rubric_v1 total-score cutoff on DAIC train+dev, then apply it once to DAIC test.

The rubric's own rule (total >= 7, with a 5-6 grey band) was set by Opus from the train+dev transcripts, never on
Qwen's actual scores. Here the label is simply ``rule_total >= k``. k is chosen on the 142 train+dev subjects only
(max macro-F1; ties go to the k closest to the rubric's 7, then the higher k), and the test responses are scored
with that k once. A subject without a valid total counts as wrong (pred = 1 - label), as INVALID does elsewhere.

Usage: python experiments/manyshot_qwen_explain/rubric_threshold.py --traindev DIR --test DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

RUBRIC_CUTOFF = 7


def load(d: Path) -> list[dict]:
    return [json.loads(line) for line in (d / "responses.jsonl").read_text().splitlines() if line.strip()]


def preds(rows: list[dict], k: int) -> list[int]:
    return [int(r["rule_total"] >= k) if r.get("rule_total") is not None else 1 - r["label"] for r in rows]


def metrics(y: list[int], p: list[int]) -> dict:
    tp = sum(a == 1 and b == 1 for a, b in zip(y, p)); fn = sum(a == 1 and b == 0 for a, b in zip(y, p))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, p)); tn = sum(a == 0 and b == 0 for a, b in zip(y, p))
    f1 = lambda t, f_p, f_n: 2 * t / (2 * t + f_p + f_n) if t else 0.0  # noqa: E731
    pos, neg = f1(tp, fp, fn), f1(tn, fn, fp)
    rec1 = tp / (tp + fn) if tp + fn else 0.0; rec0 = tn / (tn + fp) if tn + fp else 0.0
    return {"macro_f1": (pos + neg) / 2, "pos_f1": pos, "uar": (rec1 + rec0) / 2, "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def boot_ci(y: list[int], p: list[int], n: int = 10000, seed: int = 0) -> list[float]:
    """Stratified bootstrap 95% CI of macro-F1."""
    rng = random.Random(seed)
    pos = [i for i, v in enumerate(y) if v == 1]; neg = [i for i, v in enumerate(y) if v == 0]
    vals = []
    for _ in range(n):
        idx = [rng.choice(pos) for _ in pos] + [rng.choice(neg) for _ in neg]
        vals.append(metrics([y[i] for i in idx], [p[i] for i in idx])["macro_f1"])
    vals.sort()
    return [vals[int(0.025 * n)], vals[int(0.975 * n) - 1]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traindev", required=True, type=Path)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tr, te = load(a.traindev), load(a.test)
    ytr, yte = [r["label"] for r in tr], [r["label"] for r in te]
    totals = [r["rule_total"] for r in tr if r.get("rule_total") is not None]
    ks = list(range(min(totals), max(totals) + 2))
    sweep = {k: metrics(ytr, preds(tr, k)) for k in ks}
    best = max(ks, key=lambda k: (round(sweep[k]["macro_f1"], 10), -abs(k - RUBRIC_CUTOFF), k))
    rule_tr = [r["rule_pred"] if r.get("rule_pred") is not None else 1 - r["label"] for r in tr]
    rule_te = [r["rule_pred"] if r.get("rule_pred") is not None else 1 - r["label"] for r in te]
    pte = preds(te, best)
    res = {
        "n_traindev": len(tr), "n_traindev_invalid_total": len(tr) - len(totals), "n_test": len(te),
        "chosen_cutoff_k": best, "selection": "max train+dev macro-F1 of rule_total >= k; ties: closest to 7, then higher",
        "traindev_sweep": {str(k): sweep[k] for k in ks},
        "traindev_rubric_rule": metrics(ytr, rule_tr),
        "test_chosen_cutoff": {**metrics(yte, pte), "macro_f1_ci95": boot_ci(yte, pte)},
        "test_rubric_rule": {**metrics(yte, rule_te), "macro_f1_ci95": boot_ci(yte, rule_te)},
        "test_flips_vs_rubric_rule": sum(x != z for x, z in zip(pte, rule_te)),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "threshold.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "traindev_sweep"}, indent=1))
    for k in ks:
        m = sweep[k]
        print(f"k={k:>2}  macroF1 {m['macro_f1']:.3f}  posF1 {m['pos_f1']:.3f}  TP{m['tp']} FN{m['fn']} FP{m['fp']} TN{m['tn']}")


if __name__ == "__main__":
    main()
