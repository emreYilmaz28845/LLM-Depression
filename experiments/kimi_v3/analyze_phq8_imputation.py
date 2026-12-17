#!/usr/bin/env python3
"""
Pre-specified CPU analysis of smart imputation for unasked/no-evidence PHQ-8 items
on DAIC-WOZ (Qwen3.8-27B zero-shot PHQ-8 with per-item evidence).

Protocol (fixed before looking at test47):
- Train+dev (n=142): 5-fold stratified CV (by PHQ8_Binary, seed=42) for out-of-fold evaluation.
- Test (n=47): fit once on full train+dev (n=142), evaluate once on test47.
- No post-hoc threshold tuning (e.g., no min_k search; binary cutoff fixed at >= 10).

Methods:
- Raw: sum of 8 model item scores.
- Prorate: mean of observed-evidence item scores * 8 (fallback to Raw if 0 observed).
- A (CondCov): conditional expectation of missing items given observed model scores,
  using gold per-item mean and covariance estimated on the training fold only (clipped to [0, 3]).
- B (RegItemsEv): RidgeCV regression predicting gold total from 8 model item scores +
  8 binary "has evidence" flags, standardized inside each training fold.
- B0 (RegItemsOnly): ablation — RidgeCV from 8 model item scores only (no evidence flags).
- C (IRT_GRM): Samejima Graded Response Model fitted via marginal ML (Gauss-Hermite quadrature)
  on training-fold gold per-item scores; missing items imputed via posterior predictive
  E[Y_j | s_O] given observed items only.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("/media/emre/Backup/english-depression-dataset")
QWEN_DIR = Path(
    "/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-phq8-items/outputs/phq8_items"
)
OUT_DIR = Path(
    "/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-daic-opus-rubric-20261205/outputs/phq8_imputation"
)

ITEM_COLS = [
    "PHQ8_NoInterest",
    "PHQ8_Depressed",
    "PHQ8_Sleep",
    "PHQ8_Tired",
    "PHQ8_Appetite",
    "PHQ8_Failure",
    "PHQ8_Concentrating",
    "PHQ8_Moving",
]
ITEM_NAMES = [
    "1. Anhedonia",
    "2. Depressed",
    "3. Sleep",
    "4. Tired",
    "5. Appetite",
    "6. Failure",
    "7. Concentrating",
    "8. Psychomotor",
]

NONE_RE = re.compile(
    r"^\s*(none|n/?a|no evidence|not (mentioned|discussed|reported)|-)?\s*\.?\s*$",
    re.I,
)


def load_gold_traindev() -> Dict[str, dict]:
    gold: Dict[str, dict] = {}
    for fn in ("train_split_Depression_AVEC2017.csv", "dev_split_Depression_AVEC2017.csv"):
        with open(DATA_DIR / fn, newline="") as f:
            for r in csv.DictReader(f):
                sid = r["Participant_ID"].strip()
                items = [
                    np.nan if r[c].strip() == "" else float(r[c])
                    for c in ITEM_COLS
                ]
                gold[sid] = {
                    "score": float(r["PHQ8_Score"]),
                    "y": int(float(r["PHQ8_Binary"])),
                    "items": np.array(items, dtype=float),
                }
    return gold


def load_gold_test() -> Dict[str, dict]:
    gold: Dict[str, dict] = {}
    with open(DATA_DIR / "full_test_split.csv", newline="") as f:
        for r in csv.DictReader(f):
            sid = r["Participant_ID"].strip()
            gold[sid] = {
                "score": float(r["PHQ_Score"]),
                "y": int(float(r["PHQ_Binary"])),
            }
    return gold


def load_qwen_preds(path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Returns sid -> (scores[8], has_evidence[8] bool)."""
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            a = json.loads(r["raw_answer"])
            items = sorted(a["items"], key=lambda x: int(x["item"]))
            assert len(items) == 8, f"Expected 8 items for {r['subject_id']}"
            scores = np.array([float(x["score"]) for x in items], dtype=float)
            has_ev = np.array(
                [not bool(NONE_RE.match(str(x.get("evidence") or ""))) for x in items],
                dtype=bool,
            )
            out[str(r["subject_id"])] = (scores, has_ev)
    return out


# ---------------------------------------------------------------------------
# Method A: Conditional Gaussian imputation from gold item covariance
# ---------------------------------------------------------------------------
class CondCovImputer:
    def __init__(self, ridge_eps: float = 1e-4):
        self.ridge_eps = ridge_eps
        self.mu_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None

    def fit(self, gold_items: np.ndarray) -> "CondCovImputer":
        # Complete cases on training fold (141/142 in full train+dev)
        complete = ~np.isnan(gold_items).any(axis=1)
        X = gold_items[complete]
        self.mu_ = X.mean(axis=0)
        self.cov_ = np.cov(X, rowvar=False, ddof=1) + self.ridge_eps * np.eye(X.shape[1])
        return self

    def impute_items(self, scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.cov_ is not None
        out = scores.copy()
        for i in range(len(scores)):
            obs = np.where(has_ev[i])[0]
            mis = np.where(~has_ev[i])[0]
            if len(mis) == 0:
                continue
            if len(obs) == 0:
                pred_m = self.mu_[mis]
            else:
                cov_mo = self.cov_[np.ix_(mis, obs)]
                cov_oo = self.cov_[np.ix_(obs, obs)]
                pred_m = self.mu_[mis] + cov_mo @ np.linalg.solve(cov_oo, scores[i, obs] - self.mu_[obs])
            out[i, mis] = np.clip(pred_m, 0.0, 3.0)
        return out

    def predict_total(self, scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
        return self.impute_items(scores, has_ev).sum(axis=1)


# ---------------------------------------------------------------------------
# Method B / B0: Supervised RidgeCV regression
# ---------------------------------------------------------------------------
class RidgeTotalModel:
    def __init__(self, include_evidence: bool = True):
        self.include_evidence = include_evidence
        self.scaler_ = StandardScaler()
        self.model_ = RidgeCV(alphas=np.logspace(-2, 4, 49))

    def _featurize(self, scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
        if self.include_evidence:
            return np.hstack([scores, has_ev.astype(float)])
        return scores.copy()

    def fit(self, scores: np.ndarray, has_ev: np.ndarray, gold_total: np.ndarray) -> "RidgeTotalModel":
        X = self._featurize(scores, has_ev)
        Xs = self.scaler_.fit_transform(X)
        self.model_.fit(Xs, gold_total)
        return self

    def predict_total(self, scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
        X = self._featurize(scores, has_ev)
        Xs = self.scaler_.transform(X)
        return self.model_.predict(Xs)


# ---------------------------------------------------------------------------
# Method C: Samejima Graded Response Model (IRT) via Marginal ML
# ---------------------------------------------------------------------------
class GradedResponseIRT:
    """
    4-category (0, 1, 2, 3) Graded Response Model fitted by Marginal ML
    with Gauss-Hermite quadrature over theta ~ N(0, 1).
    Weak Gaussian priors on log(a) and b prevent boundary divergence on sparse items.
    """

    def __init__(self, n_quad: int = 31, prior_sd_loga: float = 1.0, prior_sd_b: float = 3.0):
        self.n_quad = n_quad
        self.prior_sd_loga = prior_sd_loga
        self.prior_sd_b = prior_sd_b
        # Gauss-Hermite nodes for N(0, 1): x_gh * sqrt(2), weights w_gh / sqrt(pi)
        nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
        self.theta_grid = nodes * math.sqrt(2.0)
        self.log_w = np.log(weights / math.sqrt(math.pi))
        self.a_: np.ndarray | None = None  # shape (8,)
        self.b_: np.ndarray | None = None  # shape (8, 3)

    @staticmethod
    def _unpack(params: np.ndarray, n_items: int) -> Tuple[np.ndarray, np.ndarray]:
        p = params.reshape(n_items, 4)
        a = np.exp(p[:, 0])
        b1 = p[:, 1]
        b2 = b1 + np.exp(p[:, 2])
        b3 = b2 + np.exp(p[:, 3])
        b = np.stack([b1, b2, b3], axis=1)
        return a, b

    @staticmethod
    def _cat_probs(theta: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Returns P(Y_i = k | theta_q) with shape (Q, n_items, 4).
        """
        # theta: (Q, 1, 1), a: (1, I, 1), b: (1, I, 3)
        z = a[None, :, None] * (theta[:, None, None] - b[None, :, :])
        p_ge = expit(z)  # (Q, I, 3) for k=1,2,3
        ones = np.ones((len(theta), len(a), 1))
        zeros = np.zeros((len(theta), len(a), 1))
        p_ge_full = np.concatenate([ones, p_ge, zeros], axis=2)  # (Q, I, 5)
        probs = np.clip(p_ge_full[:, :, :-1] - p_ge_full[:, :, 1:], 1e-12, 1.0)
        return probs

    def fit(self, gold_items: np.ndarray) -> "GradedResponseIRT":
        n_subj, n_items = gold_items.shape
        valid = ~np.isnan(gold_items)
        y_int = np.where(valid, gold_items, 0).astype(int)

        # Initialize from empirical cumulative proportions
        init = np.zeros((n_items, 4))
        for j in range(n_items):
            vals = gold_items[valid[:, j], j]
            init[j, 0] = 0.0  # a = 1.0
            c1 = np.clip(np.mean(vals >= 1), 0.05, 0.95)
            c2 = np.clip(np.mean(vals >= 2), 0.02, c1 - 0.01)
            c3 = np.clip(np.mean(vals >= 3), 0.01, c2 - 0.005)
            b1 = -math.log(c1 / (1.0 - c1))
            b2 = -math.log(c2 / (1.0 - c2))
            b3 = -math.log(c3 / (1.0 - c3))
            init[j, 1] = b1
            init[j, 2] = math.log(max(b2 - b1, 0.2))
            init[j, 3] = math.log(max(b3 - b2, 0.2))

        theta = self.theta_grid
        log_w = self.log_w
        subj_idx = np.arange(n_subj)[:, None]
        item_idx = np.arange(n_items)[None, :]

        def neg_log_post(flat_params: np.ndarray) -> float:
            a, b = self._unpack(flat_params, n_items)
            probs = self._cat_probs(theta, a, b)  # (Q, I, 4)
            log_probs = np.log(probs)
            # Gather log P(Y_{n,i} | theta_q): shape (Q, N, I)
            lp = log_probs[:, item_idx, y_int]  # (Q, N, I)
            lp = np.where(valid[None, :, :], lp, 0.0)
            log_lik_q = lp.sum(axis=2) + log_w[:, None]  # (Q, N)
            m = log_lik_q.max(axis=0)
            nll = -np.sum(m + np.log(np.sum(np.exp(log_lik_q - m[None, :]), axis=0)))
            # Weak regularizing prior
            p_mat = flat_params.reshape(n_items, 4)
            prior = 0.5 * np.sum((p_mat[:, 0] / self.prior_sd_loga) ** 2) + 0.5 * np.sum(
                (b / self.prior_sd_b) ** 2
            )
            return float(nll + prior)

        res = minimize(neg_log_post, init.ravel(), method="BFGS", options={"maxiter": 500})
        self.a_, self.b_ = self._unpack(res.x, n_items)
        return self

    def impute_items(self, scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
        assert self.a_ is not None and self.b_ is not None
        probs = self._cat_probs(self.theta_grid, self.a_, self.b_)  # (Q, I, 4)
        log_probs = np.log(probs)
        # Expected item score at each theta_q: E[Y_i | theta_q], shape (Q, I)
        ks = np.arange(4, dtype=float)[None, None, :]
        exp_item_q = (probs * ks).sum(axis=2)  # (Q, I)

        out = scores.copy()
        s_int = np.clip(np.round(scores), 0, 3).astype(int)
        for n in range(len(scores)):
            obs = np.where(has_ev[n])[0]
            mis = np.where(~has_ev[n])[0]
            if len(mis) == 0:
                continue
            if len(obs) == 0:
                log_post = self.log_w.copy()
            else:
                # sum over observed items
                log_lik = log_probs[:, obs, s_int[n, obs]].sum(axis=1)
                log_post = self.log_w + log_lik
            log_post -= log_post.max()
            post_w = np.exp(log_post)
            post_w /= post_w.sum()
            # Posterior predictive expectation for missing items
            out[n, mis] = (post_w[:, None] * exp_item_q[:, mis]).sum(axis=0)
        return out

    def predict_total(self, scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
        return self.impute_items(scores, has_ev).sum(axis=1)


# ---------------------------------------------------------------------------
# Baselines and metrics
# ---------------------------------------------------------------------------
def predict_raw(scores: np.ndarray) -> np.ndarray:
    return scores.sum(axis=1)


def predict_prorate_items(scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
    out = scores.copy()
    for i in range(len(scores)):
        obs = has_ev[i]
        mis = ~obs
        if mis.any() and obs.any():
            out[i, mis] = scores[i, obs].mean()
    return out


def predict_prorate(scores: np.ndarray, has_ev: np.ndarray) -> np.ndarray:
    return predict_prorate_items(scores, has_ev).sum(axis=1)


def compute_metrics(pred: np.ndarray, gold_score: np.ndarray, y: np.ndarray) -> dict:
    pred_bin = (pred >= 10.0).astype(int)
    bias = float(np.mean(pred - gold_score))
    mae = float(np.mean(np.abs(pred - gold_score)))
    rho = float(spearmanr(pred, gold_score).statistic)
    auroc = float(roc_auc_score(y, pred))
    mf1 = float(f1_score(y, pred_bin, average="macro"))
    pf1 = float(f1_score(y, pred_bin, pos_label=1))
    uar = float(recall_score(y, pred_bin, average="macro"))
    return {
        "bias": bias,
        "mae": mae,
        "rho": rho,
        "auroc": auroc,
        "macro_f1": mf1,
        "pos_f1": pf1,
        "uar": uar,
        "pred_pos": int(pred_bin.sum()),
        "true_pos": int(y.sum()),
    }


def paired_bootstrap(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    gold_score: np.ndarray,
    y: np.ndarray,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict:
    """Bootstrap distribution of (metric(A) - metric(B))."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs: Dict[str, List[float]] = {k: [] for k in ("mae", "rho", "auroc", "macro_f1")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        gsb = gold_score[idx]
        pa, pb = pred_a[idx], pred_b[idx]
        diffs["mae"].append(float(np.mean(np.abs(pa - gsb)) - np.mean(np.abs(pb - gsb))))
        ra = spearmanr(pa, gsb).statistic
        rb = spearmanr(pb, gsb).statistic
        if not (np.isnan(ra) or np.isnan(rb)):
            diffs["rho"].append(float(ra - rb))
        diffs["auroc"].append(float(roc_auc_score(yb, pa) - roc_auc_score(yb, pb)))
        diffs["macro_f1"].append(
            float(
                f1_score(yb, (pa >= 10.0).astype(int), average="macro")
                - f1_score(yb, (pb >= 10.0).astype(int), average="macro")
            )
        )
    out = {}
    for k, vals in diffs.items():
        arr = np.array(vals)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        # Two-sided bootstrap p-value
        p_two = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
        out[k] = {
            "delta": float(
                compute_metrics(pred_a, gold_score, y)[k]
                - compute_metrics(pred_b, gold_score, y)[k]
            ),
            "ci95": [float(lo), float(hi)],
            "p": min(1.0, p_two),
        }
    return out


def item_level_missing_metrics(
    imputed_items: np.ndarray, gold_items: np.ndarray, has_ev: np.ndarray
) -> dict:
    mask = (~has_ev) & (~np.isnan(gold_items))
    pred_m = imputed_items[mask]
    gold_m = gold_items[mask]
    return {
        "n_cells": int(mask.sum()),
        "pred_mean": float(pred_m.mean()),
        "gold_mean": float(gold_m.mean()),
        "bias": float(np.mean(pred_m - gold_m)),
        "mae": float(np.mean(np.abs(pred_m - gold_m))),
        "rho": float(spearmanr(pred_m, gold_m).statistic) if np.std(pred_m) > 0 else float("nan"),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gold_td = load_gold_traindev()
    gold_te = load_gold_test()
    pred_td = load_qwen_preds(QWEN_DIR / "zs_traindev142/responses.jsonl")
    pred_te = load_qwen_preds(QWEN_DIR / "zs_test47/responses.jsonl")

    sids_td = sorted(s for s in pred_td if s in gold_td)
    sids_te = sorted(s for s in pred_te if s in gold_te)
    assert len(sids_td) == 142, f"Expected 142 train+dev, got {len(sids_td)}"
    assert len(sids_te) == 47, f"Expected 47 test, got {len(sids_te)}"

    S_td = np.stack([pred_td[s][0] for s in sids_td])
    E_td = np.stack([pred_td[s][1] for s in sids_td])
    G_items_td = np.stack([gold_td[s]["items"] for s in sids_td])
    G_tot_td = np.array([gold_td[s]["score"] for s in sids_td])
    Y_td = np.array([gold_td[s]["y"] for s in sids_td])

    S_te = np.stack([pred_te[s][0] for s in sids_te])
    E_te = np.stack([pred_te[s][1] for s in sids_te])
    G_tot_te = np.array([gold_te[s]["score"] for s in sids_te])
    Y_te = np.array([gold_te[s]["y"] for s in sids_te])

    # -----------------------------------------------------------------------
    # 5-fold Stratified CV on train+dev (n=142)
    # -----------------------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_tot = {
        "Raw": predict_raw(S_td),
        "Prorate": predict_prorate(S_td, E_td),
        "A_CondCov": np.zeros(len(sids_td)),
        "B_RegItemsEv": np.zeros(len(sids_td)),
        "B0_RegItemsOnly": np.zeros(len(sids_td)),
        "C_IRT_GRM": np.zeros(len(sids_td)),
    }
    oof_items = {
        "Raw": S_td.copy(),
        "Prorate": predict_prorate_items(S_td, E_td),
        "A_CondCov": np.zeros_like(S_td),
        "C_IRT_GRM": np.zeros_like(S_td),
    }

    fold_alphas_B: List[float] = []
    fold_alphas_B0: List[float] = []
    for fold, (tr, va) in enumerate(skf.split(S_td, Y_td)):
        # A: CondCov
        imp_a = CondCovImputer().fit(G_items_td[tr])
        oof_items["A_CondCov"][va] = imp_a.impute_items(S_td[va], E_td[va])
        oof_tot["A_CondCov"][va] = oof_items["A_CondCov"][va].sum(axis=1)

        # B: Ridge(items + evidence)
        mod_b = RidgeTotalModel(include_evidence=True).fit(S_td[tr], E_td[tr], G_tot_td[tr])
        oof_tot["B_RegItemsEv"][va] = mod_b.predict_total(S_td[va], E_td[va])
        fold_alphas_B.append(float(mod_b.model_.alpha_))

        # B0: Ridge(items only)
        mod_b0 = RidgeTotalModel(include_evidence=False).fit(S_td[tr], E_td[tr], G_tot_td[tr])
        oof_tot["B0_RegItemsOnly"][va] = mod_b0.predict_total(S_td[va], E_td[va])
        fold_alphas_B0.append(float(mod_b0.model_.alpha_))

        # C: IRT GRM
        mod_c = GradedResponseIRT().fit(G_items_td[tr])
        oof_items["C_IRT_GRM"][va] = mod_c.impute_items(S_td[va], E_td[va])
        oof_tot["C_IRT_GRM"][va] = oof_items["C_IRT_GRM"][va].sum(axis=1)

    # -----------------------------------------------------------------------
    # Fit once on full train+dev (n=142), evaluate once on test47 (n=47)
    # -----------------------------------------------------------------------
    full_a = CondCovImputer().fit(G_items_td)
    full_b = RidgeTotalModel(include_evidence=True).fit(S_td, E_td, G_tot_td)
    full_b0 = RidgeTotalModel(include_evidence=False).fit(S_td, E_td, G_tot_td)
    full_c = GradedResponseIRT().fit(G_items_td)

    te_tot = {
        "Raw": predict_raw(S_te),
        "Prorate": predict_prorate(S_te, E_te),
        "A_CondCov": full_a.predict_total(S_te, E_te),
        "B_RegItemsEv": full_b.predict_total(S_te, E_te),
        "B0_RegItemsOnly": full_b0.predict_total(S_te, E_te),
        "C_IRT_GRM": full_c.predict_total(S_te, E_te),
    }

    # -----------------------------------------------------------------------
    # Collect metrics and paired bootstraps
    # -----------------------------------------------------------------------
    methods = ["Raw", "Prorate", "A_CondCov", "C_IRT_GRM", "B0_RegItemsOnly", "B_RegItemsEv"]
    results = {
        "protocol": {
            "traindev_n": len(sids_td),
            "test_n": len(sids_te),
            "cv": "5-fold StratifiedKFold (PHQ8_Binary, seed=42)",
            "bootstrap": "B=5000, seed=0, paired",
            "cutoff": 10.0,
            "sources": {
                "traindev_preds": str(QWEN_DIR / "zs_traindev142/responses.jsonl"),
                "test_preds": str(QWEN_DIR / "zs_test47/responses.jsonl"),
                "gold_dir": str(DATA_DIR),
            },
        },
        "traindev_cv": {},
        "test47": {},
        "bootstrap_vs_raw_td": {},
        "bootstrap_vs_prorate_td": {},
        "bootstrap_vs_raw_te": {},
        "bootstrap_vs_prorate_te": {},
        "missing_item_cells_td": {},
        "full_fit_params": {
            "B_alpha": float(full_b.model_.alpha_),
            "B_cv_alphas": fold_alphas_B,
            "B_intercept": float(full_b.model_.intercept_),
            "B_coef_std": {
                **{f"score_{c.split('_')[1]}": float(w) for c, w in zip(ITEM_COLS, full_b.model_.coef_[:8])},
                **{f"has_ev_{c.split('_')[1]}": float(w) for c, w in zip(ITEM_COLS, full_b.model_.coef_[8:])},
            },
            "B0_alpha": float(full_b0.model_.alpha_),
            "B0_cv_alphas": fold_alphas_B0,
            "B0_intercept": float(full_b0.model_.intercept_),
            "B0_coef_std": {
                f"score_{c.split('_')[1]}": float(w) for c, w in zip(ITEM_COLS, full_b0.model_.coef_)
            },
            "C_irt_a": {c.split("_")[1]: float(v) for c, v in zip(ITEM_COLS, full_c.a_)},
            "C_irt_b": {c.split("_")[1]: [float(x) for x in row] for c, row in zip(ITEM_COLS, full_c.b_)},
        },
    }

    for m in methods:
        results["traindev_cv"][m] = compute_metrics(oof_tot[m], G_tot_td, Y_td)
        results["test47"][m] = compute_metrics(te_tot[m], G_tot_te, Y_te)
        if m != "Raw":
            results["bootstrap_vs_raw_td"][m] = paired_bootstrap(oof_tot[m], oof_tot["Raw"], G_tot_td, Y_td)
            results["bootstrap_vs_raw_te"][m] = paired_bootstrap(te_tot[m], te_tot["Raw"], G_tot_te, Y_te)
        if m != "Prorate":
            results["bootstrap_vs_prorate_td"][m] = paired_bootstrap(oof_tot[m], oof_tot["Prorate"], G_tot_td, Y_td)
            results["bootstrap_vs_prorate_te"][m] = paired_bootstrap(te_tot[m], te_tot["Prorate"], G_tot_te, Y_te)

    for m in ("Raw", "Prorate", "A_CondCov", "C_IRT_GRM"):
        results["missing_item_cells_td"][m] = item_level_missing_metrics(oof_items[m], G_items_td, E_td)

    # Also check B vs B0 directly (does adding evidence flags help over item-only Ridge?)
    results["bootstrap_B_vs_B0_td"] = paired_bootstrap(oof_tot["B_RegItemsEv"], oof_tot["B0_RegItemsOnly"], G_tot_td, Y_td)
    results["bootstrap_B_vs_B0_te"] = paired_bootstrap(te_tot["B_RegItemsEv"], te_tot["B0_RegItemsOnly"], G_tot_te, Y_te)

    # Save JSON
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print readable summary
    def fmt_table(title: str, d: dict) -> None:
        print(f"\n=== {title} ===")
        print(f"{'Method':<18} {'Bias':>7} {'MAE':>6} {'rho':>6} {'AUROC':>7} {'MacF1':>7} {'PosF1':>7} {'UAR':>7} {'Pos':>7}")
        for m in methods:
            r = d[m]
            print(
                f"{m:<18} {r['bias']:+7.2f} {r['mae']:6.2f} {r['rho']:6.3f} "
                f"{r['auroc']:7.4f} {r['macro_f1']:7.4f} {r['pos_f1']:7.4f} "
                f"{r['uar']:7.4f} {r['pred_pos']:3d}/{r['true_pos']:<3d}"
            )

    fmt_table("DAIC train+dev (n=142, 5-fold OOF)", results["traindev_cv"])
    fmt_table("DAIC official test (n=47, single-shot)", results["test47"])

    print("\n=== Missing-evidence item cells (train+dev OOF, n=373) ===")
    for m, r in results["missing_item_cells_td"].items():
        print(f"{m:<14} pred_mean={r['pred_mean']:.3f} gold_mean={r['gold_mean']:.3f} bias={r['bias']:+.3f} MAE={r['mae']:.3f} rho={r['rho']:.3f}")

    print("\n=== Paired bootstrap vs Raw (train+dev 142 OOF) ===")
    for m in methods[1:]:
        b = results["bootstrap_vs_raw_td"][m]
        print(
            f"{m:<18} dMAE={b['mae']['delta']:+.2f} [{b['mae']['ci95'][0]:+.2f},{b['mae']['ci95'][1]:+.2f}] p={b['mae']['p']:.3f} | "
            f"dRho={b['rho']['delta']:+.3f} [{b['rho']['ci95'][0]:+.3f},{b['rho']['ci95'][1]:+.3f}] | "
            f"dAUC={b['auroc']['delta']:+.4f} [{b['auroc']['ci95'][0]:+.4f},{b['auroc']['ci95'][1]:+.4f}] | "
            f"dMF1={b['macro_f1']['delta']:+.4f} [{b['macro_f1']['ci95'][0]:+.4f},{b['macro_f1']['ci95'][1]:+.4f}] p={b['macro_f1']['p']:.3f}"
        )

    print("\n=== Paired bootstrap vs Raw (test47) ===")
    for m in methods[1:]:
        b = results["bootstrap_vs_raw_te"][m]
        print(
            f"{m:<18} dMAE={b['mae']['delta']:+.2f} [{b['mae']['ci95'][0]:+.2f},{b['mae']['ci95'][1]:+.2f}] p={b['mae']['p']:.3f} | "
            f"dRho={b['rho']['delta']:+.3f} [{b['rho']['ci95'][0]:+.3f},{b['rho']['ci95'][1]:+.3f}] | "
            f"dAUC={b['auroc']['delta']:+.4f} [{b['auroc']['ci95'][0]:+.4f},{b['auroc']['ci95'][1]:+.4f}] | "
            f"dMF1={b['macro_f1']['delta']:+.4f} [{b['macro_f1']['ci95'][0]:+.4f},{b['macro_f1']['ci95'][1]:+.4f}] p={b['macro_f1']['p']:.3f}"
        )

    print("\n=== Paired bootstrap B (items+ev) vs B0 (items only) ===")
    for name, b in [("train+dev", results["bootstrap_B_vs_B0_td"]), ("test47", results["bootstrap_B_vs_B0_te"])]:
        print(
            f"{name:<10} dMAE={b['mae']['delta']:+.2f} [{b['mae']['ci95'][0]:+.2f},{b['mae']['ci95'][1]:+.2f}] | "
            f"dRho={b['rho']['delta']:+.3f} [{b['rho']['ci95'][0]:+.3f},{b['rho']['ci95'][1]:+.3f}] | "
            f"dMF1={b['macro_f1']['delta']:+.4f} [{b['macro_f1']['ci95'][0]:+.4f},{b['macro_f1']['ci95'][1]:+.4f}]"
        )

    print("\n=== Full-fit Ridge B standardized coefficients ===")
    print(f"alpha={full_b.model_.alpha_:.2f}, intercept={full_b.model_.intercept_:.2f}")
    for k, v in results["full_fit_params"]["B_coef_std"].items():
        print(f"  {k:<22}: {v:+.3f}")

    print("\n=== Full-fit IRT GRM parameters ===")
    for c, a_v, b_v in zip(ITEM_COLS, full_c.a_, full_c.b_):
        print(f"  {c:<20}: a={a_v:.2f}, b=[{b_v[0]:+.2f}, {b_v[1]:+.2f}, {b_v[2]:+.2f}]")


if __name__ == "__main__":
    main()
