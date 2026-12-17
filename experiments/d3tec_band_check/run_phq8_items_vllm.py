#!/usr/bin/env python3
"""Todo #17: PHQ-8 item-scoring with per-item verbatim evidence (phq8_items_v1) for
D3TEC (pid 0-14 primary + all 27 sensitivity), Turkish (120), and Androids (116).

Uses the exact same 8 PHQ-8 items and JSON schema as DAIC `phq8_items_v1`
(`prompt_phq8_items.py`), so per-item evidence rates and 0-3 item totals are directly
comparable across DAIC, Turkish, D3TEC, and Androids.

Subcommands:
  build : manifest -> prompts_<arm>.jsonl (+ .meta.json)
  parse : prompts + raw vLLM JSONs -> responses.jsonl (non-private) + aggregate_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.manyshot_claude.run_claude_manyshot import PHQ8_ITEMS  # noqa: E402
from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import DATASET_CONTEXT, target_block  # noqa: E402

PROMPT_VERSION = "phq8_items_v1"
NO_EVIDENCE = "none"
PHQ8_THRESHOLD = 10
D3TEC_PERSONAL_PIDS = tuple(range(15))  # 0-4 pos, 5-9 neutral, 10-14 neg personal open-ended prompts
D3TEC_ALL_PIDS = tuple(range(27))       # all 27 tasks (adds 15-17 word lists, 18-20 reading, 21-26 images)

ARMS = ("d3tec_p0_14", "d3tec_all27", "turkish", "androids")
ARM_BASE_DATASET = {
    "d3tec_p0_14": "d3tec",
    "d3tec_all27": "d3tec",
    "turkish": "turkish",
    "androids": "androids",
}

ARM_HEAD = {
    "d3tec_p0_14": (
        "You are assisting a research study on depression screening from interview transcripts. "
        "Each transcript contains a participant's spoken responses, in Spanish, to 15 open-ended personal "
        "slideshow prompts (D3TEC: 5 positive, 5 neutral, and 5 negative everyday questions; reading and "
        "image-description tasks excluded). Some emotion in a response may come from the assigned prompt. "
        "Labels come from the PHQ-9 questionnaire: Depressed means PHQ-9 >= 10.\n\n"
    ),
    "d3tec_all27": (
        "You are assisting a research study on depression screening from interview transcripts. "
        + DATASET_CONTEXT["d3tec"]
        + "\n\n"
    ),
    "turkish": (
        "You are assisting a research study on depression screening from interview transcripts. "
        + DATASET_CONTEXT["turkish"]
        + "\n\n"
    ),
    "androids": (
        "You are assisting a research study on depression screening from interview transcripts. "
        + DATASET_CONTEXT["androids"]
        + "\n\n"
    ),
}

PHQ8_ITEMS_BODY = (
    "Fill in the PHQ-8 questionnaire for this participant. For each item, estimate how the participant would "
    "have answered it about the last two weeks, using what the transcript says. Score each item 0 = not at all, "
    "1 = several days, 2 = more than half the days, 3 = nearly every day.\n\nItems:\n"
    + "\n".join(f"{i}. {t}" for i, t in enumerate(PHQ8_ITEMS, 1))
    + "\n\n"
    "For every item give the score, a short verbatim quote from the participant's transcript that supports it "
    f'("{NO_EVIDENCE}" if the transcript has no direct evidence for the item), and one sentence on why you gave '
    "this score. If there is no direct evidence, give your best estimate and say so in the reason.\n\n"
    "Answer with exactly one JSON object and nothing else:\n"
    '{"items": [{"item": 1, "score": <0-3>, "evidence": "<quote or none>", "reason": "<one sentence>"}, '
    '..., {"item": 8, ...}], "explanation": "<2-4 sentences: the overall picture behind the total score>"}'
)


def system_prompt_for_arm(arm: str) -> str:
    if arm not in ARM_HEAD:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}.")
    return ARM_HEAD[arm] + PHQ8_ITEMS_BODY


def _last_json_object(text: str) -> dict[str, Any] | None:
    """Last decodable top-level JSON object containing 'items'."""
    dec = json.JSONDecoder()
    found = None
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "items" in obj:
            found = obj
    return found


def parse_phq8_items_answer(text: str) -> tuple[int | None, str, list[dict[str, Any]] | None]:
    """Return (label, explanation, items) where items = [{item, score, evidence, reason}] x 8; None = INVALID."""
    obj = _last_json_object(text)
    if obj is None:
        return None, "", None
    items = obj.get("items")
    if not isinstance(items, list) or len(items) != len(PHQ8_ITEMS):
        return None, "", None
    out: list[dict[str, Any]] = []
    for k, it in enumerate(items, 1):
        if not isinstance(it, dict):
            return None, "", None
        s = it.get("score")
        if not (isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= 3):
            return None, "", None
        ev = str(it.get("evidence", "")).strip() or NO_EVIDENCE
        reason = str(it.get("reason", "")).strip()
        out.append({"item": k, "score": s, "evidence": ev, "reason": reason})
    total = sum(x["score"] for x in out)
    explanation = str(obj.get("explanation", "")).strip()
    return int(total >= PHQ8_THRESHOLD), explanation, out


def has_item_evidence(evidence: str) -> bool:
    ev = (evidence or "").strip().lower().strip("\"'`., ")
    return bool(ev) and ev not in {"none", "n/a", "na", "null", "no evidence", "no direct evidence"}


def load_d3tec_subjects(manifest: Path, allowed_pids: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    """Load D3TEC subjects from canonical manifest, restricted to allowed prompt_ids."""
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    allowed = set(allowed_pids)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row.get("dataset", "")).lower() != "d3tec":
            raise ValueError(f"Unexpected dataset {row.get('dataset')!r} in D3TEC manifest.")
        grouped[str(row["subject_id"])].append(row)

    subjects: dict[str, dict[str, Any]] = {}
    for sid in sorted(grouped):
        srows = grouped[sid]
        labels = {int(r["label"]) for r in srows}
        scores = {float(r["phq9_score"] if r.get("phq9_score") is not None else r["score"]) for r in srows}
        if len(labels) != 1 or len(scores) != 1:
            raise ValueError(f"D3TEC subject {sid}: inconsistent label or PHQ-9 score.")
        label, score = labels.pop(), scores.pop()
        if label != int(score >= PHQ8_THRESHOLD):
            raise ValueError(f"D3TEC subject {sid}: label {label} != (score {score} >= 10).")

        by_pid: dict[int, str] = {}
        for r in srows:
            pid = int(r["prompt_id"])
            if pid not in allowed:
                continue
            txt = str(r.get("full_response_transcript", r.get("transcript", ""))).strip()
            prev = by_pid.setdefault(pid, txt)
            if prev != txt:
                raise ValueError(f"D3TEC subject {sid} prompt_id={pid}: disagreeing full_response_transcript.")
        missing_pids = [pid for pid in allowed_pids if pid not in by_pid]
        if missing_pids:
            raise ValueError(f"D3TEC subject {sid}: missing prompt_ids {missing_pids}.")

        text = "\n\n".join(f"[Response {pid}]\n{by_pid[pid]}" for pid in allowed_pids if by_pid[pid])
        subjects[sid] = {
            "subject_id": sid,
            "split": "all",
            "label": label,
            "score": score,
            "text": text,
            "n_prompts": len(allowed_pids),
        }
    return subjects


def _load_fold_map(folds_csv: Path, base_dataset: str) -> dict[str, int]:
    key = ms.FOLD_DATASET_KEY[base_dataset]
    out: dict[str, int] = {}
    with folds_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("dataset") or "").strip().lower() != key:
                continue
            if (row.get("role") or "").strip().lower() != "test":
                continue
            out[str(row["subject_id"]).strip()] = int(row["fold"])
    return out


def build(arm: str, manifest: Path, out: Path, folds_csv: Path | None = None,
          allow_other_manifest: bool = False) -> dict[str, Any]:
    base_ds = ARM_BASE_DATASET[arm]
    sha = ms.sha256_file(manifest)
    if sha != ms.REFERENCE_MANIFEST_SHA256[base_ds] and not allow_other_manifest:
        raise SystemExit(
            f"Manifest sha256 {sha[:12]} != {base_ds} reference {ms.REFERENCE_MANIFEST_SHA256[base_ds][:12]}."
        )

    if arm == "d3tec_p0_14":
        subjects = load_d3tec_subjects(manifest, D3TEC_PERSONAL_PIDS)
    elif arm == "d3tec_all27":
        subjects = load_d3tec_subjects(manifest, D3TEC_ALL_PIDS)
    else:
        subjects = ms.load_subjects(base_ds, manifest)

    fold_map = _load_fold_map(folds_csv, base_ds) if folds_csv else {}
    if fold_map and set(fold_map) != set(subjects):
        raise ValueError(f"Fold map ({len(fold_map)}) and subjects ({len(subjects)}) mismatch for {arm}.")

    system = system_prompt_for_arm(arm)
    sys_sha = ms.sha256_text(system)
    rows: list[dict[str, Any]] = []
    for sid in sorted(subjects):
        subj = subjects[sid]
        row: dict[str, Any] = {
            "key": f"{arm}_{sid}",
            "arm": arm,
            "dataset": base_ds,
            "subject_id": sid,
            "label": int(subj["label"]),
            "score": subj.get("score"),
            "prompt": PROMPT_VERSION,
            "system": system,
            "user": target_block(subj, zero_shot=True),
            "system_sha256": sys_sha,
        }
        if sid in fold_map:
            row["fold"] = fold_map[sid]
        rows.append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {
        "arm": arm,
        "dataset": base_ds,
        "prompt": PROMPT_VERSION,
        "n": len(rows),
        "manifest": str(manifest),
        "manifest_sha256": sha,
        "system_sha256": sys_sha,
        "allowed_prompt_ids": list(D3TEC_PERSONAL_PIDS) if arm == "d3tec_p0_14" else (
            list(D3TEC_ALL_PIDS) if arm == "d3tec_all27" else None
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    return meta


def _binary_metrics(y: list[int], p: list[int | None]) -> dict[str, Any]:
    """Strict binary metrics (INVALID = wrong class)."""
    tp = fp = fn = tn = inv = 0
    for yi, pi in zip(y, p):
        if pi is None:
            inv += 1
            pi_eff = 1 - yi
        else:
            pi_eff = pi
        if yi == 1 and pi_eff == 1:
            tp += 1
        elif yi == 0 and pi_eff == 1:
            fp += 1
        elif yi == 1 and pi_eff == 0:
            fn += 1
        else:
            tn += 1
    f1_1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    f1_0 = (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
    rec_1 = (tp / (tp + fn)) if (tp + fn) else 0.0
    rec_0 = (tn / (tn + fp)) if (tn + fp) else 0.0
    n = len(y)
    return {
        "n": n,
        "n_valid": n - inv,
        "n_invalid": inv,
        "pred_pos": sum(1 for pi in p if pi == 1),
        "gold_pos": sum(y),
        "macro_f1": round((f1_0 + f1_1) / 2.0, 4),
        "positive_f1": round(f1_1, 4),
        "uar": round((rec_0 + rec_1) / 2.0, 4),
        "acc": round((tp + tn) / n, 4) if n else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _roc_auc(y: list[int], scores: list[float]) -> float | None:
    pos = [s for yi, s in zip(y, scores) if yi == 1]
    neg = [s for yi, s in zip(y, scores) if yi == 0]
    if not pos or not neg:
        return None
    wins = sum((1.0 if sp > sn else (0.5 if sp == sn else 0.0)) for sp in pos for sn in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def _rank(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    rx, ry = _rank(x), _rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def _error_by_distance(records: list[dict[str, Any]], cutoff: float = 9.5) -> list[dict[str, Any]]:
    """Aggregate error rate by |item_total - cutoff| bins (no subject IDs)."""
    bins = [
        ("0.5-1.5 (tot 8-11)", 0.0, 1.51),
        ("2.5-3.5 (tot 6-7, 12-13)", 1.51, 3.51),
        ("4.5-6.5 (tot 3-5, 14-16)", 3.51, 6.51),
        (">=7.5 (tot <=2, >=17)", 6.51, 99.0),
    ]
    valid = [r for r in records if r["item_total"] is not None]
    out = []
    for name, lo, hi in bins:
        sub = [r for r in valid if lo <= abs(r["item_total"] - cutoff) < hi]
        n = len(sub)
        err = sum(1 for r in sub if r["pred"] != r["label"])
        out.append({
            "bin": name,
            "n": n,
            "errors": err,
            "error_rate": round(err / n, 4) if n else None,
        })
    return out


def parse(prompts: Path, raw_dir: Path, out_dir: Path, model_name: str,
          folds_csv: Path | None = None) -> dict[str, Any]:
    rows = [json.loads(line) for line in prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("Empty prompts file.")
    arm = rows[0]["arm"]
    base_ds = rows[0]["dataset"]
    fold_map = _load_fold_map(folds_csv, base_ds) if folds_csv else {}

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    missing: list[str] = []

    for r in rows:
        f = raw_dir / f"{r['key']}.json"
        if not f.exists():
            missing.append(r["subject_id"])
            continue
        res = json.loads(f.read_text(encoding="utf-8"))
        msg = res["choices"][0]["message"]
        answer = (msg.get("content") or "").strip()
        pred, explanation, items = parse_phq8_items_answer(answer)
        item_scores = [x["score"] for x in items] if items else None
        item_ev_flags = [has_item_evidence(x["evidence"]) for x in items] if items else None
        item_total = sum(item_scores) if item_scores is not None else None
        rec = {
            "arm": arm,
            "dataset": base_ds,
            "subject_id": r["subject_id"],
            "fold": r.get("fold", fold_map.get(r["subject_id"])),
            "label": int(r["label"]),
            "score": r.get("score"),
            "pred": pred,
            "item_total": item_total,
            "item_scores": item_scores,
            "item_has_evidence": item_ev_flags,
            "n_items_with_evidence": sum(item_ev_flags) if item_ev_flags is not None else None,
            "items": items,
            "explanation": explanation,
            "finish_reason": res["choices"][0].get("finish_reason"),
            "seconds": res.get("_seconds"),
            "usage": res.get("usage"),
        }
        records.append(rec)

    (out_dir / "responses.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records), encoding="utf-8"
    )

    y_all = [r["label"] for r in records]
    p_all = [r["pred"] for r in records]
    pooled = _binary_metrics(y_all, p_all)

    valid = [r for r in records if r["item_total"] is not None]
    auroc = _roc_auc([r["label"] for r in valid], [float(r["item_total"]) for r in valid])
    with_score = [r for r in valid if r.get("score") is not None]
    spearman = (
        _spearman([float(r["item_total"]) for r in with_score], [float(r["score"]) for r in with_score])
        if with_score else None
    )

    # Fold-mean metrics if folds exist
    fold_summary = None
    folds_present = sorted({r["fold"] for r in records if r.get("fold") is not None})
    if folds_present:
        per_fold = {}
        for k in folds_present:
            sub = [r for r in records if r.get("fold") == k]
            per_fold[str(k)] = _binary_metrics([r["label"] for r in sub], [r["pred"] for r in sub])
        fold_summary = {
            "n_folds": len(folds_present),
            "fold_mean_macro_f1": round(sum(v["macro_f1"] for v in per_fold.values()) / len(per_fold), 4),
            "fold_mean_positive_f1": round(sum(v["positive_f1"] for v in per_fold.values()) / len(per_fold), 4),
            "fold_mean_uar": round(sum(v["uar"] for v in per_fold.values()) / len(per_fold), 4),
            "per_fold": per_fold,
        }

    # Per-item evidence rate & mean score (aggregate only)
    item_stats = []
    n_valid = len(valid)
    for idx, item_text in enumerate(PHQ8_ITEMS):
        ev_cnt = sum(1 for r in valid if r["item_has_evidence"][idx])
        pos_valid = [r for r in valid if r["label"] == 1]
        neg_valid = [r for r in valid if r["label"] == 0]
        ev_pos = sum(1 for r in pos_valid if r["item_has_evidence"][idx])
        ev_neg = sum(1 for r in neg_valid if r["item_has_evidence"][idx])
        mean_sc = sum(r["item_scores"][idx] for r in valid) / n_valid if n_valid else None
        mean_sc_ev = [r["item_scores"][idx] for r in valid if r["item_has_evidence"][idx]]
        mean_sc_noev = [r["item_scores"][idx] for r in valid if not r["item_has_evidence"][idx]]
        item_stats.append({
            "item": idx + 1,
            "name": item_text.split(",")[0][:40],
            "evidence_count": ev_cnt,
            "evidence_rate": round(ev_cnt / n_valid, 4) if n_valid else None,
            "evidence_rate_depressed": round(ev_pos / len(pos_valid), 4) if pos_valid else None,
            "evidence_rate_non_depressed": round(ev_neg / len(neg_valid), 4) if neg_valid else None,
            "mean_score": round(mean_sc, 4) if mean_sc is not None else None,
            "mean_score_when_evidence": round(sum(mean_sc_ev) / len(mean_sc_ev), 4) if mean_sc_ev else None,
            "mean_score_when_no_evidence": round(sum(mean_sc_noev) / len(mean_sc_noev), 4) if mean_sc_noev else None,
        })

    mean_items_with_ev = (
        round(sum(r["n_items_with_evidence"] for r in valid) / n_valid, 4) if n_valid else None
    )
    mean_total = round(sum(r["item_total"] for r in valid) / n_valid, 4) if n_valid else None

    # Aggregate-only summary (safe to sync off MN5 even for Turkish: zero subject IDs or text)
    summary = {
        "arm": arm,
        "dataset": base_ds,
        "model": model_name,
        "prompt": PROMPT_VERSION,
        "system_sha256": rows[0]["system_sha256"],
        "n_expected": len(rows),
        "n_parsed": len(records),
        "n_missing": len(missing),
        "pooled": pooled,
        "auroc": auroc,
        "spearman": spearman,
        "mean_item_total": mean_total,
        "mean_items_with_evidence": mean_items_with_ev,
        "folds": fold_summary,
        "item_evidence_stats": item_stats,
        "error_by_distance_from_9_5": _error_by_distance(records, cutoff=9.5),
        "parsed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "aggregate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "arm": arm,
        "n_parsed": len(records),
        "n_invalid": pooled["n_invalid"],
        "macro_f1": pooled["macro_f1"],
        "positive_f1": pooled["positive_f1"],
        "auroc": auroc,
        "spearman": spearman,
        "mean_items_with_evidence": mean_items_with_ev,
    }))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--arm", choices=ARMS, required=True)
    pb.add_argument("--manifest", type=Path, required=True)
    pb.add_argument("--out", type=Path, required=True)
    pb.add_argument("--folds-csv", type=Path, default=None)
    pb.add_argument("--allow-other-manifest", action="store_true")

    pp = sub.add_parser("parse")
    pp.add_argument("--prompts", type=Path, required=True)
    pp.add_argument("--raw-dir", type=Path, required=True)
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--model-name", default="Qwen3.8-27B (BF16, no thinking, greedy)")
    pp.add_argument("--folds-csv", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "build":
        build(args.arm, args.manifest, args.out, args.folds_csv, args.allow_other_manifest)
    else:
        parse(args.prompts, args.raw_dir, args.out_dir, args.model_name, args.folds_csv)


if __name__ == "__main__":
    main()
