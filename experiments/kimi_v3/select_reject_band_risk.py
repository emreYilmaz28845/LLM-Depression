"""Risk-targeted reject-band selection on DAIC (pre-registered rule).

Rule (fixed before looking at test47):
  * Decision: predicted PHQ-8 total >= 10 -> depressed.
  * Reject band: a single contiguous interval [a, b] (inclusive) on the
    predicted PHQ-8 total, 0 <= a <= b <= 24. Subjects inside are deferred.
  * Selection on train+dev 142 only: among bands whose selective risk
    (error rate on kept subjects) is <= TARGET, take the one with the highest
    coverage. Ties: lower risk, then narrower band, then smaller a.
  * Primary TARGET = 0.10; 0.05 and 0.15 reported as sensitivity.
  * A band that defers nobody on train is treated as "no band" (full
    coverage), so empty bins never become test-only deferrals.
  * Records without a predicted total are always deferred and counted as
    not covered (reported separately).

Replaces the earlier rule (coverage >= 0.80, band must touch the 9|10
boundary, maximise train macro-F1). Pure stdlib, deterministic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

THRESHOLD = 10
TARGETS = (0.05, 0.10, 0.15)
PRIMARY_TARGET = 0.10
LEGACY_BAND = (7, 9)


def load(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                t = r.get("phq8_total")
                rows.append({"sid": str(r["subject_id"]), "y": int(r["label"]),
                             "t": None if t is None else int(t)})
    return rows


def evaluate(rows: list[dict], band: tuple[int, int] | None) -> dict:
    kept = [r for r in rows if r["t"] is not None
            and (band is None or not (band[0] <= r["t"] <= band[1]))]
    tp = sum(1 for r in kept if r["y"] == 1 and r["t"] >= THRESHOLD)
    fp = sum(1 for r in kept if r["y"] == 0 and r["t"] >= THRESHOLD)
    fn = sum(1 for r in kept if r["y"] == 1 and r["t"] < THRESHOLD)
    tn = sum(1 for r in kept if r["y"] == 0 and r["t"] < THRESHOLD)

    def f1(a, b, c):
        return 0.0 if 2 * a + b + c == 0 else 2 * a / (2 * a + b + c)

    n = len(kept)
    pos_f1, neg_f1 = f1(tp, fp, fn), f1(tn, fn, fp)
    return {
        "band": list(band) if band else None,
        "n_total": len(rows), "n_kept": n,
        "n_missing_total": sum(1 for r in rows if r["t"] is None),
        "coverage": n / len(rows) if rows else 0.0,
        "errors": fp + fn, "fn": fn, "fp": fp,
        "risk": (fp + fn) / n if n else 0.0,
        "macro_f1": (pos_f1 + neg_f1) / 2, "pos_f1": pos_f1,
    }


def select_band(rows: list[dict], target: float) -> dict | None:
    full = evaluate(rows, None)
    if full["risk"] <= target:
        return full
    best, best_key = None, None
    for a in range(0, 25):
        for b in range(a, 25):
            m = evaluate(rows, (a, b))
            if m["n_kept"] in (0, full["n_kept"]) or m["risk"] > target:
                continue
            key = (-m["coverage"], m["risk"], b - a, a)
            if best_key is None or key < best_key:
                best, best_key = m, key
    return best


def fmt(m: dict) -> str:
    band = "none" if m["band"] is None else f"[{m['band'][0]},{m['band'][1]}]"
    return (f"{band:<8} cov {m['n_kept']}/{m['n_total']}={m['coverage']:.3f} "
            f"risk {m['errors']}/{m['n_kept']}={m['risk']:.3f} (FN {m['fn']}, FP {m['fp']}) "
            f"macroF1 {m['macro_f1']:.4f} posF1 {m['pos_f1']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worktrees-root", type=Path,
                    default=Path(__file__).resolve().parents[3])
    ap.add_argument("--out", type=Path,
                    default=Path("outputs/reject_band_analysis/risk_target_selection.json"))
    args = ap.parse_args()
    w = args.worktrees_root
    models = {
        "qwen0": (w / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_traindev/responses.jsonl",
                  w / "LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/phq8_test/responses.jsonl"),
        "kimi0": (w / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_traindev/responses.jsonl",
                  w / "LLM-Depression-feat-daic-opus-rubric-20261205/outputs/kimi_phq8_zeroshot_daic/kimi_responses.jsonl"),
    }
    out: dict = {"rule": {"threshold": THRESHOLD, "targets": TARGETS,
                          "primary_target": PRIMARY_TARGET,
                          "band_family": "single contiguous [a,b], 0<=a<=b<=24",
                          "objective": "max train coverage s.t. train risk <= target"},
                 "models": {}}
    for name, (tr_path, te_path) in models.items():
        tr, te = load(tr_path), load(te_path)
        res = {"train_full": evaluate(tr, None), "test_full": evaluate(te, None),
               "legacy_band_train": evaluate(tr, LEGACY_BAND),
               "legacy_band_test": evaluate(te, LEGACY_BAND), "by_target": {}}
        print(f"\n== {name} ==")
        print(f"  train full     {fmt(res['train_full'])}")
        print(f"  test  full     {fmt(res['test_full'])}")
        print(f"  train legacy   {fmt(res['legacy_band_train'])}")
        print(f"  test  legacy   {fmt(res['legacy_band_test'])}")
        for tgt in TARGETS:
            sel = select_band(tr, tgt)
            entry = {"train": sel,
                      "test": (evaluate(te, tuple(sel["band"]) if sel["band"] else None)
                              if sel else None)}
            res["by_target"][str(tgt)] = entry
            mark = " *" if tgt == PRIMARY_TARGET else ""
            if sel:
                print(f"  risk<={tgt:.2f}{mark}  train {fmt(sel)}")
                print(f"               test  {fmt(entry['test'])}")
            else:
                print(f"  risk<={tgt:.2f}{mark}  no band meets target")
        out["models"][name] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
