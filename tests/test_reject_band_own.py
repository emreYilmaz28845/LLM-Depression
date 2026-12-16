"""Unit tests for SB #14 own-train reject-band selection and paired bootstrap."""
from __future__ import annotations

import importlib.util
from pathlib import Path

MOD_PATH = Path(__file__).resolve().parents[1] / "experiments/kimi_v3/analyze_reject_band_own.py"
spec = importlib.util.spec_from_file_location("analyze_reject_band_own", MOD_PATH)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_select_band_free_vs_touch_and_floor():
    # Errors concentrated at score 6; correct subjects at 8 and 9 block [6,9] under cov>=0.80
    y = [0, 0, 0, 1, 1, 0, 0, 1, 1, 1]
    tot = [2, 3, 4, 6, 6, 8, 9, 14, 15, 18]
    free = mod.select_band_max_f1(y, tot, min_cov=0.80, family="free")
    touch = mod.select_band_max_f1(y, tot, min_cov=0.80, family="touch_9_10")
    assert free is not None and touch is not None
    assert free["band"] == [6, 6]
    assert free["coverage"] >= 0.80
    assert free["macro_f1"] > touch["macro_f1"]
    assert touch["band"][0] <= 10 and touch["band"][1] >= 9


def test_wilson_ci_bounds():
    lo, hi = mod.wilson_ci(5, 36)
    assert 0.0 < lo < 5 / 36 < hi < 1.0
    assert mod.wilson_ci(0, 0) is None


def test_paired_bootstrap_identical_is_zero():
    y = [0, 0, 0, 0, 1, 1, 1, 1] * 5
    p = [0, 0, 0, 1, 0, 1, 1, 1] * 5
    mask = [True] * len(y)
    res = mod.paired_bootstrap_masks(y, p, mask, p, mask_b=mask, n_boot=200, seed=0)
    assert res["delta_mf1_ci95"] == [0.0, 0.0]
    assert res["delta_risk_ci95"] == [0.0, 0.0]


def test_reselection_stability_deterministic():
    y_tr = [0, 0, 0, 0, 1, 1, 0, 1, 1, 1] * 3
    tot_tr = [1, 2, 3, 4, 7, 8, 9, 12, 15, 18] * 3
    r1 = mod.bootstrap_reselection_stability(y_tr, tot_tr, y_tr, tot_tr, min_cov=0.80, n_draws=100, seed=0)
    r2 = mod.bootstrap_reselection_stability(y_tr, tot_tr, y_tr, tot_tr, min_cov=0.80, n_draws=100, seed=0)
    assert r1 == r2
    assert sum(b["count"] for b in r1["top_bands"]) <= 100
