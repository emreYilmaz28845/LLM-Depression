#!/usr/bin/env python3
"""Reproducible decide-only vs explain-first flip and mechanism analysis (Item #6).

Compares matched decide-only (v3_decide) and explain-first (v3_advisor) responses on the same subjects,
reporting flip counts, new FN/FP breakdown, and contrastive/threshold/context cue rates without exporting raw text.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.metrics import f1_score

CUES = {
    "positive_balance_or_coping": r"\b(positive|optimistic|coping|resilien|supportive|enjoys|happy|good mood|normal|healthy|functional|well-adjusted|bright|hopeful|grateful|social support|friends|family support)\b",
    "clinical_threshold_or_insufficient": r"\b(insufficient|not enough|lack of|no clear|does not meet|not clinical|mild|situational|normal stress|everyday|temporary|transient|no explicit|does not mention|absence of|no evidence)\b",
    "contrastive_hedge": r"\b(however|although|despite|while|on the other hand|even though|yet|but also)\b",
    "mentions_negative_set": r"negative question|negative set|negative prompt|negative section",
}


def load_map(path: Path) -> dict[str, dict]:
    return {str(r["subject_id"]): r for r in map(json.loads, path.read_text().splitlines()) if r}


def cue_rates(records: list[dict]) -> dict:
    if not records:
        return {}
    out = {k: round(100.0 * sum(bool(re.search(pat, r.get("explanation", ""), re.I)) for r in records) / len(records), 1)
           for k, pat in CUES.items()}
    out["mean_words"] = round(sum(len(r.get("explanation", "").split()) for r in records) / len(records), 1)
    return out


def analyze_pair(dec_path: Path, exp_path: Path) -> dict:
    dec, exp = load_map(dec_path), load_map(exp_path)
    sids = sorted(set(dec) & set(exp))
    y = [int(dec[s]["label"]) for s in sids]
    pd = [int(dec[s]["pred"]) for s in sids]
    pe = [int(exp[s]["pred"]) for s in sids]
    flips = Counter((a, b, c) for a, b, c in zip(y, pd, pe))
    hurts = [exp[s] for s in sids if int(dec[s]["pred"]) == int(dec[s]["label"]) and int(exp[s]["pred"]) != int(dec[s]["label"])]
    new_fp = [exp[s] for s in sids if int(dec[s]["label"]) == 0 and int(dec[s]["pred"]) == 0 and int(exp[s]["pred"]) == 1]
    new_fn = [exp[s] for s in sids if int(dec[s]["label"]) == 1 and int(dec[s]["pred"]) == 1 and int(exp[s]["pred"]) == 0]
    kept_tp = [exp[s] for s in sids if int(dec[s]["label"]) == 1 and int(dec[s]["pred"]) == 1 and int(exp[s]["pred"]) == 1]
    kept_tn = [exp[s] for s in sids if int(dec[s]["label"]) == 0 and int(dec[s]["pred"]) == 0 and int(exp[s]["pred"]) == 0]
    return {
        "n": len(sids), "true_pos": sum(y),
        "decide_only_macro_f1": round(float(f1_score(y, pd, average="macro")), 4),
        "explain_first_macro_f1": round(float(f1_score(y, pe, average="macro")), 4),
        "pred_pos_decide": sum(pd), "pred_pos_explain": sum(pe),
        "hurts_total": len(hurts), "new_fn": flips[(1, 1, 0)], "new_fp": flips[(0, 0, 1)],
        "helps_total": flips[(1, 0, 1)] + flips[(0, 1, 0)],
        "fixed_fn": flips[(1, 0, 1)], "fixed_fp": flips[(0, 1, 0)],
        "cues_hurts": cue_rates(hurts), "cues_new_fp": cue_rates(new_fp),
        "cues_new_fn": cue_rates(new_fn), "cues_kept_tp": cue_rates(kept_tp), "cues_kept_tn": cue_rates(kept_tn),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decide", type=Path, required=True)
    ap.add_argument("--explain", type=Path, required=True)
    ap.add_argument("--name", default="pair")
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)
    res = {a.name: analyze_pair(a.decide, a.explain)}
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
