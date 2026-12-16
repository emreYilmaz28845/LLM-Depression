#!/usr/bin/env python3
"""Todo #22: Own-model nested 5-fold reject-band selection for many-shot PHQ-8
(Qwen3.8-27B and Kimi K3.1 Pro on DAIC EN and Turkish 5-fold CV).

Reuses the exact Rule v2 primitives from analyze_reject_band_own.py (pure stdlib,
deterministic, seed=0, B=5000 paired bootstrap, 10,000 random draws).

Modes:
  --mode daic    : DAIC train+dev nested 5-fold (n=142) -> official test (n=47)
  --mode turkish : Turkish nested 10-pair 3-fold (480 inner) -> outer 5-fold (n=120)
                   (MN5 aggregates only; never prints Turkish text or subject IDs)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.kimi_v3 import analyze_reject_band_own as own  # noqa: E402


def _mean_std(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    m = sum(vals) / len(vals)
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
    return {"mean": round(m, 4), "std": round(math.sqrt(var), 4)}


def load_jsonl_list(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def load_dir_responses(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        return load_jsonl_list([path])
    files = sorted(path.glob("responses*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No responses*.jsonl in {path}")
    return load_jsonl_list(files)


def load_unique_subject_map(path: Path) -> dict[str, dict[str, Any]]:
    rows = load_dir_responses(path)
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = str(r["subject_id"])
        if sid in out:
            raise ValueError(f"Duplicate subject_id {sid} in {path}")
        out[sid] = r
    return out


def eval_daic_model(
    label: str,
    traindev_map: dict[str, dict[str, Any]],
    test_map: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]] | None,
    n_boot: int = 5000,
) -> dict[str, Any]:
    tr_sids = sorted(traindev_map.keys())
    te_sids = sorted(test_map.keys())
    if set(tr_sids) & set(te_sids):
        raise AssertionError("Leakage: DAIC train+dev and test share subject_ids.")

    y_tr = [int(traindev_map[s]["label"]) for s in tr_sids]
    tot_tr = [None if traindev_map[s].get("phq8_total") is None else float(traindev_map[s]["phq8_total"]) for s in tr_sids]
    y_te = [int(test_map[s]["label"]) for s in te_sids]
    tot_te = [None if test_map[s].get("phq8_total") is None else float(test_map[s]["phq8_total"]) for s in te_sids]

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
    prox = own.gold_proximity_7a(te_sids, y_te, tot_te, (lo, hi), gold) if gold else None

    return {
        "label": label,
        "n_traindev": len(tr_sids),
        "n_traindev_invalid": sum(v is None for v in tot_tr),
        "n_test": len(te_sids),
        "n_test_invalid": sum(v is None for v in tot_te),
        "traindev_full_t10": own.eval_binary_counts(
            y_tr, [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y_tr, tot_tr)]
        ),
        "test_full_t10": own.eval_binary_counts(
            y_te, [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y_te, tot_te)]
        ),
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


def eval_turkish_nested_model(
    label: str,
    outer_map: dict[str, dict[str, Any]],
    nested_rows: list[dict[str, Any]],
    n_boot: int = 5000,
) -> dict[str, Any]:
    sids = sorted(outer_map.keys())
    y_all = [int(outer_map[s]["label"]) for s in sids]
    tot_all = [None if outer_map[s].get("phq8_total") is None else float(outer_map[s]["phq8_total"]) for s in sids]
    folds_all = [int(outer_map[s]["fold"]) for s in sids]
    fold_ids = sorted(set(folds_all))

    # Group nested predictions by outer_fold and verify zero leakage
    by_outer: dict[int, dict[str, dict[str, Any]]] = {k: {} for k in fold_ids}
    for r in nested_rows:
        of = int(r["outer_fold"])
        sid = str(r["subject_id"])
        if sid in by_outer[of]:
            raise ValueError(f"Duplicate nested prediction for outer_fold={of}, subject_id={sid}")
        by_outer[of][sid] = r

    for k in fold_ids:
        expected_tr = {s for s, fk in zip(sids, folds_all) if fk != k}
        got_tr = set(by_outer[k].keys())
        if got_tr != expected_tr:
            raise AssertionError(
                f"Nested inner predictions for outer_fold={k} mismatch: got {len(got_tr)}, expected {len(expected_tr)}"
            )
        for sid, r in by_outer[k].items():
            if int(r["inner_fold"]) == k:
                raise AssertionError(f"Leakage: inner_fold == outer_fold == {k} for {sid}")
            if int(r["label"]) != int(outer_map[sid]["label"]):
                raise AssertionError(f"Label mismatch for {sid} in outer_fold={k}")

    # Full t>=10 fold-mean baseline
    p_full_all = [1 - yi if v is None else int(v >= own.THRESHOLD) for yi, v in zip(y_all, tot_all)]
    full_per_fold = []
    for k in fold_ids:
        te_idx = [i for i, fk in enumerate(folds_all) if fk == k]
        fm = own.eval_binary_counts([y_all[i] for i in te_idx], [p_full_all[i] for i in te_idx])
        fm["fold"] = k
        full_per_fold.append(fm)
    full_fold_mean = {
        "macro_f1": _mean_std([m["macro_f1"] for m in full_per_fold if m["macro_f1"] is not None]),
        "pos_f1": _mean_std([m["pos_f1"] for m in full_per_fold if m["pos_f1"] is not None]),
        "uar": _mean_std([m["uar"] for m in full_per_fold if m["uar"] is not None]),
    }

    # Nested fold-internal threshold-shift control
    p_thresh_oos = [0] * len(sids)
    chosen_ts: list[int] = []
    for k in fold_ids:
        inner_sids = sorted(by_outer[k].keys())
        y_in = [int(by_outer[k][s]["label"]) for s in inner_sids]
        tot_in = [None if by_outer[k][s].get("phq8_total") is None else float(by_outer[k][s]["phq8_total"]) for s in inner_sids]
        bt = own.select_best_threshold(y_in, tot_in)["t"]
        chosen_ts.append(bt)
        for i, fk in enumerate(folds_all):
            if fk == k:
                v = tot_all[i]
                p_thresh_oos[i] = 1 - y_all[i] if v is None else int(v >= bt)

    def run_cv_family(family: str) -> dict[str, Any]:
        by_floor: dict[str, Any] = {}
        for fl in own.COVERAGE_FLOORS:
            chosen_bands: list[list[int] | None] = []
            keep_mask = [False] * len(sids)
            per_fold = []
            for k in fold_ids:
                inner_sids = sorted(by_outer[k].keys())
                y_in = [int(by_outer[k][s]["label"]) for s in inner_sids]
                tot_in = [None if by_outer[k][s].get("phq8_total") is None else float(by_outer[k][s]["phq8_total"]) for s in inner_sids]
                sel = own.select_band_max_f1(y_in, tot_in, min_cov=fl, family=family)
                band = tuple(sel["band"]) if sel else None
                chosen_bands.append(list(band) if band else None)

                te_idx = [i for i, fk in enumerate(folds_all) if fk == k]
                for i in te_idx:
                    v = tot_all[i]
                    if v is not None and (band is None or not (band[0] <= v <= band[1])):
                        keep_mask[i] = True
                fev = own.eval_band_on_split([y_all[i] for i in te_idx], [tot_all[i] for i in te_idx], band)
                fev["fold"] = k
                per_fold.append(fev)

            kept_idx = [i for i, km in enumerate(keep_mask) if km]
            pooled = own.eval_binary_counts(
                [y_all[i] for i in kept_idx], [int(float(tot_all[i]) >= own.THRESHOLD) for i in kept_idx]
            )
            pooled["coverage"] = round(len(kept_idx) / len(sids), 4)
            pooled["coverage_wilson_95"] = own.wilson_ci(len(kept_idx), len(sids))
            pooled["risk_wilson_95"] = own.wilson_ci(pooled["errors"], len(kept_idx)) if kept_idx else None
            fold_mean = {
                "macro_f1": _mean_std([m["macro_f1"] for m in per_fold if m["macro_f1"] is not None]),
                "pos_f1": _mean_std([m["pos_f1"] for m in per_fold if m["pos_f1"] is not None]),
                "uar": _mean_std([m["uar"] for m in per_fold if m["uar"] is not None]),
                "risk": _mean_std([m["risk"] for m in per_fold if m["risk"] is not None]),
                "coverage": _mean_std([m["coverage"] for m in per_fold if m["coverage"] is not None]),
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

    prim_mask = free_cv[f"{own.PRIMARY_FLOOR:.2f}"]["_keep_mask"]
    prim_baselines = own.compare_mask_against_baselines(
        name=f"{label} — Nested 10-Pair Own Band (Rule v2, free, cov>={own.PRIMARY_FLOOR:.2f})",
        sids=sids,
        y=y_all,
        tot=tot_all,
        keep_mask=prim_mask,
        p_thresh_ctrl=p_thresh_oos,
        thresh_ctrl_label=f"nested fold-internal t={chosen_ts}",
        v3_map=None,
        n_boot=n_boot,
        seed=0,
    )
    for d in (free_cv, touch_cv):
        for fl_entry in d.values():
            fl_entry.pop("_keep_mask", None)

    return {
        "label": label,
        "n": len(sids),
        "n_outer_invalid": sum(v is None for v in tot_all),
        "n_nested_records": len(nested_rows),
        "n_nested_invalid": sum(r.get("phq8_total") is None for r in nested_rows),
        "full_t10_pooled": own.eval_binary_counts(y_all, p_full_all),
        "full_t10_fold_mean": full_fold_mean,
        "fold_internal_thresholds": chosen_ts,
        "primary_rule_v2_baselines_and_bootstrap": prim_baselines,
        "cv_free_by_floor": free_cv,
        "cv_touch_9_10_by_floor": touch_cv,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("daic", "turkish"), required=True)
    ap.add_argument("--qwen-traindev", type=Path, help="DAIC: Qwen traindev 5-fold dir/jsonl; TR: Qwen nested-pairs dir/jsonl")
    ap.add_argument("--qwen-test", type=Path, help="DAIC: Qwen test47 dir/jsonl; TR: Qwen outer 5-fold dir/jsonl")
    ap.add_argument("--kimi-traindev", type=Path, help="DAIC: Kimi traindev 5-fold dir/jsonl; TR: Kimi nested-pairs dir/jsonl")
    ap.add_argument("--kimi-test", type=Path, help="DAIC: Kimi test47 dir/jsonl; TR: Kimi outer 5-fold dir/jsonl")
    ap.add_argument("--gold-csv", type=Path, default=Path("/media/emre/Backup/english-depression-dataset/full_test_split.csv"))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)

    models: dict[str, Any] = {}
    if a.mode == "daic":
        gold = own.load_daic_test_gold(a.gold_csv) if (a.gold_csv and a.gold_csv.exists()) else None
        if a.qwen_traindev and a.qwen_test:
            models["qwen_manyshot_phq8"] = eval_daic_model(
                "DAIC Qwen3.8-27B many-shot PHQ-8 (nested 5-fold -> 142-shot test47)",
                load_unique_subject_map(a.qwen_traindev),
                load_unique_subject_map(a.qwen_test),
                gold,
                n_boot=a.n_boot,
            )
        if a.kimi_traindev and a.kimi_test:
            models["kimi_manyshot_phq8"] = eval_daic_model(
                "DAIC Kimi K3.1 Pro many-shot PHQ-8 (nested 5-fold -> 142-shot test47)",
                load_unique_subject_map(a.kimi_traindev),
                load_unique_subject_map(a.kimi_test),
                gold,
                n_boot=a.n_boot,
            )
        res = {
            "task": "Todo #22 — DAIC many-shot PHQ-8 own-model nested 5-fold reject-band selection (Rule v2)",
            "dataset": "DAIC-WOZ (train+dev n=142 5-fold CV -> official test n=47)",
            "rule_v2": {
                "decision_threshold": own.THRESHOLD,
                "band_family": "single contiguous [lo, hi], 0 <= lo <= hi <= 24 (no 9|10 constraint)",
                "primary_coverage_floor": own.PRIMARY_FLOOR,
                "sensitivity_floors": list(own.COVERAGE_FLOORS),
                "n_boot": a.n_boot,
                "seed": 0,
            },
            "models": models,
        }
    else:
        if a.qwen_traindev and a.qwen_test:
            models["qwen_manyshot_phq8"] = eval_turkish_nested_model(
                "TR Qwen3.8-27B many-shot PHQ-8 (nested 10-pair 3-fold -> outer 5-fold n=120)",
                load_unique_subject_map(a.qwen_test),
                load_dir_responses(a.qwen_traindev),
                n_boot=a.n_boot,
            )
        if a.kimi_traindev and a.kimi_test:
            models["kimi_manyshot_phq8"] = eval_turkish_nested_model(
                "TR Kimi K3.1 Pro many-shot PHQ-8 (nested 10-pair 3-fold -> outer 5-fold n=120)",
                load_unique_subject_map(a.kimi_test),
                load_dir_responses(a.kimi_traindev),
                n_boot=a.n_boot,
            )
        res = {
            "task": "Todo #22 — Turkish many-shot PHQ-8 own-model nested 10-pair reject-band selection (Rule v2)",
            "dataset": "Turkish (n=120, 5-fold patient-grouped CV, MN5 aggregates only — zero text or subject IDs)",
            "rule_v2": {
                "decision_threshold": own.THRESHOLD,
                "band_family": "single contiguous [lo, hi], 0 <= lo <= hi <= 24 (no 9|10 constraint)",
                "primary_coverage_floor": own.PRIMARY_FLOOR,
                "sensitivity_floors": list(own.COVERAGE_FLOORS),
                "n_boot": a.n_boot,
                "seed": 0,
            },
            "models": models,
        }

    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
