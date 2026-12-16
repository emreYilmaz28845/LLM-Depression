#!/usr/bin/env python3
"""PHQ-8 topic-coverage audit on DAIC-WOZ participant-only transcripts (Todo #19).

Independently checks whether each of the 8 PHQ-8 symptom domains is actually
mentioned in the exact participant-only transcript seen by the scoring models
(NO Ellie turns, NO severity scoring, NO depression classification).

Subcommands:
  build   : Build prompts_daic_all189.jsonl from the canonical DAIC manifest.
  parse   : Parse raw vLLM/chat JSON outputs into responses.jsonl + summary.json.
  analyze : Join topic coverage with DAIC gold item scores, Qwen0 evidence flags,
            and (optionally) Kimi0 item scores; emit report.md + human_validation_sheet.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms  # noqa: E402

ITEM_SPECS: list[tuple[str, str, str]] = [
    ("anhedonia", "PHQ8_NoInterest", "1. Anhedonia"),
    ("depressed_mood", "PHQ8_Depressed", "2. Depressed mood"),
    ("sleep", "PHQ8_Sleep", "3. Sleep"),
    ("tired_energy", "PHQ8_Tired", "4. Tired / energy"),
    ("appetite", "PHQ8_Appetite", "5. Appetite"),
    ("failure_guilt", "PHQ8_Failure", "6. Failure / guilt"),
    ("concentrating", "PHQ8_Concentrating", "7. Concentrating"),
    ("psychomotor", "PHQ8_Moving", "8. Psychomotor"),
]
ITEM_KEYS = [k for k, _, _ in ITEM_SPECS]
VALID_STATUSES = ("not_mentioned", "symptom_present", "symptom_absent_or_normal", "ambiguous")

# Same regex used in analyze_phq8_imputation.py to classify Qwen's own evidence field.
QWEN_NONE_RE = re.compile(
    r"^\s*(none|n/?a|no evidence|not (mentioned|discussed|reported)|-)?\s*\.?\s*$",
    re.I,
)

SYSTEM_PROMPT = """You are auditing interview transcripts for topic coverage.
You will read a participant-only transcript from an interview (the interviewer's turns are omitted).
Your ONLY job is to determine, for each of the 8 PHQ-8 topic domains below, whether that topic is mentioned or discussed anywhere in the participant's words.

Rules:
- Do NOT score severity (do NOT output 0-3 scores) and do NOT judge whether the participant is depressed.
- Base your decision strictly on what is written in the transcript. Never infer or guess unmentioned topics.
- A topic counts as mentioned (`mentioned: true`) even if the participant says it is fine or denies any problem (for example, "I sleep great" -> `mentioned: true`, `status: "symptom_absent_or_normal"`).
- Use `status: "not_mentioned"` (`mentioned: false`, `quote: ""`) when the participant never talks about that topic.
- Use `status: "symptom_present"` when the participant describes a problem, difficulty, or distress in that domain.
- Use `status: "symptom_absent_or_normal"` when the participant explicitly says that domain is fine, normal, or denies difficulty.
- Use `status: "ambiguous"` when the topic is touched on briefly, unclearly, or only in the distant past.
- When `mentioned` is true, copy a short verbatim quote (at most 20 words) directly from the transcript that best shows the topic was discussed.

The 8 topic domains:
1. `anhedonia`: interest or pleasure in doing things, enjoying hobbies/activities, boredom, apathy, loss of interest.
2. `depressed_mood`: feeling down, sad, depressed, hopeless, empty, crying, low mood, or explicitly describing good/happy mood.
3. `sleep`: falling asleep, staying asleep, insomnia, waking up, sleeping too much, sleep quality, nightmares, sleep schedule.
4. `tired_energy`: feeling tired, fatigued, exhausted, low energy, drained, sluggish, or describing high/good energy.
5. `appetite`: poor appetite, not eating, skipping meals, overeating, eating habits, weight loss or weight gain related to eating.
6. `failure_guilt`: feeling bad about oneself, feeling like a failure, guilt, shame, self-blame, regret, letting oneself or family down.
7. `concentrating`: trouble concentrating, focus, attention, distraction, brain fog while reading, watching TV, working, or studying.
8. `psychomotor`: moving or speaking noticeably slowly, physical restlessness, fidgeting, pacing, inability to sit still, feeling physically slowed down or agitated.

Return ONLY a single valid JSON object with the exact 8 keys above, no markdown commentary outside the JSON:
{
  "anhedonia": {"mentioned": false, "status": "not_mentioned", "quote": ""},
  "depressed_mood": {"mentioned": true, "status": "symptom_present", "quote": "verbatim snippet"},
  "sleep": {"mentioned": false, "status": "not_mentioned", "quote": ""},
  "tired_energy": {"mentioned": false, "status": "not_mentioned", "quote": ""},
  "appetite": {"mentioned": false, "status": "not_mentioned", "quote": ""},
  "failure_guilt": {"mentioned": false, "status": "not_mentioned", "quote": ""},
  "concentrating": {"mentioned": false, "status": "not_mentioned", "quote": ""},
  "psychomotor": {"mentioned": false, "status": "not_mentioned", "quote": ""}
}"""


def user_prompt_for(subject_id: str, transcript: str) -> str:
    return (
        f"Participant ID: {subject_id}\n\n"
        f"Participant transcript:\n{transcript.strip()}\n\n"
        "Return ONLY the JSON object with the 8 topic domains."
    )


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", text.lower())).strip()


def quote_in_transcript(quote: str, transcript: str) -> bool:
    nq = _norm_text(quote)
    if not nq:
        return False
    nt = _norm_text(transcript)
    if nq in nt:
        return True
    # Allow minor ellipsis splits ("..." or "..")
    parts = [p.strip() for p in re.split(r"\.{2,}|…", quote) if _norm_text(p)]
    if len(parts) > 1 and all(_norm_text(p) in nt for p in parts):
        return True
    return False


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_topic_response(raw_text: str, transcript: str) -> tuple[dict[str, dict[str, Any]] | None, list[str]]:
    errors: list[str] = []
    obj = extract_json_object(raw_text)
    if obj is None:
        return None, ["invalid_json"]
    parsed: dict[str, dict[str, Any]] = {}
    for key in ITEM_KEYS:
        entry = obj.get(key)
        if not isinstance(entry, dict):
            errors.append(f"missing_or_bad_{key}")
            continue
        mentioned = entry.get("mentioned")
        status = str(entry.get("status", "")).strip().lower()
        quote = str(entry.get("quote", "") or "").strip()
        if not isinstance(mentioned, bool):
            errors.append(f"non_bool_mentioned_{key}")
            continue
        if status not in VALID_STATUSES:
            errors.append(f"invalid_status_{key}:{status}")
            continue
        if mentioned and status == "not_mentioned":
            errors.append(f"contradiction_mentioned_true_but_not_mentioned_{key}")
            continue
        if (not mentioned) and status != "not_mentioned":
            errors.append(f"contradiction_mentioned_false_but_{status}_{key}")
            continue
        grounded = quote_in_transcript(quote, transcript) if mentioned and quote else None
        parsed[key] = {
            "mentioned": mentioned,
            "status": status,
            "quote": quote if mentioned else "",
            "quote_grounded": grounded,
        }
    if errors:
        return None, errors
    return parsed, []


def build(manifest: Path, out: Path, split: str = "all", allow_other_manifest: bool = False) -> None:
    sha = ms.sha256_file(manifest)
    if sha != ms.REFERENCE_MANIFEST_SHA256["daic"] and not allow_other_manifest:
        raise SystemExit(
            f"Manifest sha256 {sha[:12]} != DAIC reference {ms.REFERENCE_MANIFEST_SHA256['daic'][:12]}."
        )
    subjects = ms.load_subjects("daic", manifest)
    selected = []
    for sid in sorted(subjects, key=lambda x: int(x)):
        rec = subjects[sid]
        sp = rec["split"]
        if split == "traindev" and sp not in ("train", "dev"):
            continue
        if split == "test" and sp != "test":
            continue
        selected.append(rec)

    sys_sha = ms.sha256_text(SYSTEM_PROMPT)
    rows = []
    for rec in selected:
        sid = rec["subject_id"]
        rows.append(
            {
                "key": f"daic_{sid}",
                "dataset": "daic",
                "subject_id": sid,
                "split": rec["split"],
                "label": rec["label"],
                "transcript_words": len(rec["text"].split()),
                "system": SYSTEM_PROMPT,
                "user": user_prompt_for(sid, rec["text"]),
                "transcript": rec["text"],
                "system_sha256": sys_sha,
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {
        "task": "phq8_topic_coverage",
        "dataset": "daic",
        "split": split,
        "n": len(rows),
        "n_traindev": sum(1 for r in rows if r["split"] in ("train", "dev")),
        "n_test": sum(1 for r in rows if r["split"] == "test"),
        "manifest": str(manifest),
        "manifest_sha256": sha,
        "manifest_is_reference": sha == ms.REFERENCE_MANIFEST_SHA256["daic"],
        "system_sha256": sys_sha,
        "built_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def parse(prompts_path: Path, raw_dir: Path, out_dir: Path, model_name: str) -> None:
    prompt_rows = [json.loads(line) for line in prompts_path.read_text().splitlines() if line.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    responses = []
    checks = []
    n_valid = 0
    n_missing = 0
    n_invalid = 0

    for pr in prompt_rows:
        key = pr["key"]
        raw_path = raw_dir / f"{key}.json"
        if not raw_path.exists():
            n_missing += 1
            checks.append({"key": key, "subject_id": pr["subject_id"], "valid": False, "errors": ["missing_raw"]})
            continue
        raw_obj = json.loads(raw_path.read_text())
        msg = raw_obj["choices"][0]["message"]
        content = msg.get("content") or ""
        finish = raw_obj["choices"][0].get("finish_reason")
        parsed, errors = parse_topic_response(content, pr["transcript"])
        if parsed is None:
            n_invalid += 1
            checks.append(
                {
                    "key": key,
                    "subject_id": pr["subject_id"],
                    "valid": False,
                    "finish_reason": finish,
                    "errors": errors,
                    "raw_preview": content[:400],
                }
            )
            continue
        n_valid += 1
        checks.append(
            {
                "key": key,
                "subject_id": pr["subject_id"],
                "valid": True,
                "finish_reason": finish,
                "n_mentioned": sum(1 for k in ITEM_KEYS if parsed[k]["mentioned"]),
                "n_grounded": sum(1 for k in ITEM_KEYS if parsed[k]["quote_grounded"] is True),
            }
        )
        responses.append(
            {
                "key": key,
                "subject_id": pr["subject_id"],
                "split": pr["split"],
                "label": pr["label"],
                "transcript_words": pr["transcript_words"],
                "items": parsed,
                "finish_reason": finish,
                "usage": raw_obj.get("usage", {}),
                "seconds": raw_obj.get("_seconds"),
                "raw_answer": content,
            }
        )

    (out_dir / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in responses))
    (out_dir / "checks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in checks))

    per_item_summary = {}
    for key, col, label in ITEM_SPECS:
        statuses = Counter(r["items"][key]["status"] for r in responses)
        n_m = sum(1 for r in responses if r["items"][key]["mentioned"])
        n_g = sum(1 for r in responses if r["items"][key]["quote_grounded"] is True)
        per_item_summary[key] = {
            "label": label,
            "col": col,
            "n_valid": n_valid,
            "mentioned": n_m,
            "mentioned_rate": round(n_m / n_valid, 4) if n_valid else None,
            "not_mentioned_rate": round(1.0 - (n_m / n_valid), 4) if n_valid else None,
            "quote_grounded_rate": round(n_g / n_m, 4) if n_m else None,
            "status_counts": {s: statuses.get(s, 0) for s in VALID_STATUSES},
        }

    meta_path = prompts_path.with_suffix(".meta.json")
    prompt_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    summary = {
        "model_name": model_name,
        "parsed_utc": datetime.now(timezone.utc).isoformat(),
        "prompts_path": str(prompts_path),
        "manifest_sha256": prompt_meta.get("manifest_sha256"),
        "system_sha256": prompt_meta.get("system_sha256"),
        "n_expected": len(prompt_rows),
        "n_valid": n_valid,
        "n_missing": n_missing,
        "n_invalid": n_invalid,
        "per_item": per_item_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _cohen_kappa_binary(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def _extract_qwen_evidence_flags(raw_answer: str) -> list[bool] | None:
    """Parse Qwen's JSON raw_answer to extract 8 boolean has_evidence flags using QWEN_NONE_RE."""
    obj = extract_json_object(raw_answer)
    if obj is None:
        return None
    items = obj.get("items") or obj.get("phq8_items")
    if isinstance(items, list) and len(items) == 8:
        flags = []
        for it in items:
            if isinstance(it, dict):
                ev = str(it.get("evidence", "") or "").strip()
                flags.append(not bool(QWEN_NONE_RE.match(ev)))
            else:
                return None
        return flags
    # Fallback: dict keyed by item name or 1..8
    return None


def _load_qwen_phq8(qwen_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sub in ("zs_traindev142", "zs_test47"):
        p = qwen_dir / sub / "responses.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r["subject_id"])
            flags = _extract_qwen_evidence_flags(r.get("raw_answer", ""))
            out[sid] = {
                "phq8_items": r.get("phq8_items"),
                "phq8_total": r.get("phq8_total"),
                "has_evidence": flags,
            }
    return out


def _load_gold_daic(daic_dir: Path) -> dict[str, dict[str, Any]]:
    gold: dict[str, dict[str, Any]] = {}
    for fn, sp in (
        ("train_split_Depression_AVEC2017.csv", "train"),
        ("dev_split_Depression_AVEC2017.csv", "dev"),
    ):
        with (daic_dir / fn).open(newline="") as f:
            for r in csv.DictReader(f):
                sid = str(r["Participant_ID"]).strip()
                vals = [int(float(r[col].strip())) if r[col].strip() != "" else None for _, col, _ in ITEM_SPECS]
                gold[sid] = {
                    "split": sp,
                    "items": vals,
                    "score": int(float(r["PHQ8_Score"])),
                    "binary": int(float(r["PHQ8_Binary"])),
                }
    with (daic_dir / "full_test_split.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            sid = str(r["Participant_ID"]).strip()
            gold[sid] = {
                "split": "test",
                "items": None,
                "score": int(float(r["PHQ_Score"])),
                "binary": int(float(r["PHQ_Binary"])),
            }
    return gold


def analyze(
    responses_path: Path,
    daic_gold_dir: Path,
    qwen_phq8_dir: Path,
    out_dir: Path,
    kimi_traindev_path: Path | None = None,
    ellie_audit_path: Path | None = None,
    human_sample_n: int = 20,
    seed: int = 42,
) -> None:
    import random

    out_dir.mkdir(parents=True, exist_ok=True)
    cov = {str(r["subject_id"]): r for r in map(json.loads, responses_path.read_text().splitlines()) if r}
    gold = _load_gold_daic(daic_gold_dir)
    qwen = _load_qwen_phq8(qwen_phq8_dir)
    kimi_td = {}
    if kimi_traindev_path and kimi_traindev_path.exists():
        kimi_td = {str(r["subject_id"]): r for r in map(json.loads, kimi_traindev_path.read_text().splitlines()) if r}
    ellie_audit = None
    if ellie_audit_path and ellie_audit_path.exists():
        ellie_audit = json.loads(ellie_audit_path.read_text())

    sids_all = sorted(cov.keys(), key=int)
    sids_td = [s for s in sids_all if s in gold and gold[s]["items"] is not None]
    sids_test = [s for s in sids_all if s in gold and gold[s]["split"] == "test"]

    per_item_rows = []
    for idx, (key, col, label) in enumerate(ITEM_SPECS):
        m_all = [1 if cov[s]["items"][key]["mentioned"] else 0 for s in sids_all]
        m_td = [1 if cov[s]["items"][key]["mentioned"] else 0 for s in sids_td]
        m_test = [1 if cov[s]["items"][key]["mentioned"] else 0 for s in sids_test]
        statuses = Counter(cov[s]["items"][key]["status"] for s in sids_all)
        n_m_all = sum(m_all)
        n_g_all = sum(1 for s in sids_all if cov[s]["items"][key]["quote_grounded"] is True)

        # Gold > 0 and model error split by mentioned vs not_mentioned on train+dev 142
        g_not_m, g_m = [], []
        q_err_not_m, q_err_m = [], []
        q_bias_not_m, q_bias_m = [], []
        k_err_not_m, k_err_m = [], []
        for s in sids_td:
            gv = gold[s]["items"][idx]
            if gv is None:
                continue
            is_m = cov[s]["items"][key]["mentioned"]
            (g_m if is_m else g_not_m).append(gv)
            if s in qwen and qwen[s]["phq8_items"]:
                qv = qwen[s]["phq8_items"][idx]
                (q_err_m if is_m else q_err_not_m).append(abs(qv - gv))
                (q_bias_m if is_m else q_bias_not_m).append(qv - gv)
            if s in kimi_td and kimi_td[s].get("phq8_items"):
                kv = kimi_td[s]["phq8_items"][idx]
                (k_err_m if is_m else k_err_not_m).append(abs(kv - gv))

        # Agreement with Qwen's own evidence flag across all matched subjects
        q_agree_g, q_agree_q = [], []
        for s in sids_all:
            if s in qwen and qwen[s]["has_evidence"] is not None:
                q_agree_g.append(1 if cov[s]["items"][key]["mentioned"] else 0)
                q_agree_q.append(1 if qwen[s]["has_evidence"][idx] else 0)
        tp = sum(1 for g, q in zip(q_agree_g, q_agree_q) if g == 1 and q == 1)
        tn = sum(1 for g, q in zip(q_agree_g, q_agree_q) if g == 0 and q == 0)
        g1_q0 = sum(1 for g, q in zip(q_agree_g, q_agree_q) if g == 1 and q == 0)
        g0_q1 = sum(1 for g, q in zip(q_agree_g, q_agree_q) if g == 0 and q == 1)
        agree_rate = (tp + tn) / len(q_agree_g) if q_agree_g else float("nan")
        kappa = _cohen_kappa_binary(q_agree_g, q_agree_q)

        row = {
            "key": key,
            "col": col,
            "label": label,
            "n_all": len(sids_all),
            "mentioned_rate_all": round(n_m_all / len(sids_all), 4) if sids_all else None,
            "not_mentioned_rate_all": round(1.0 - n_m_all / len(sids_all), 4) if sids_all else None,
            "mentioned_rate_traindev": round(sum(m_td) / len(m_td), 4) if m_td else None,
            "mentioned_rate_test": round(sum(m_test) / len(m_test), 4) if m_test else None,
            "quote_grounded_rate": round(n_g_all / n_m_all, 4) if n_m_all else None,
            "status_counts": {st: statuses.get(st, 0) for st in VALID_STATUSES},
            "not_mentioned_td_n": len(g_not_m),
            "not_mentioned_gold_gt0_rate": round(sum(1 for x in g_not_m if x > 0) / len(g_not_m), 4) if g_not_m else None,
            "not_mentioned_gold_mean": round(sum(g_not_m) / len(g_not_m), 4) if g_not_m else None,
            "mentioned_td_n": len(g_m),
            "mentioned_gold_gt0_rate": round(sum(1 for x in g_m if x > 0) / len(g_m), 4) if g_m else None,
            "mentioned_gold_mean": round(sum(g_m) / len(g_m), 4) if g_m else None,
            "qwen_mae_not_mentioned": round(sum(q_err_not_m) / len(q_err_not_m), 4) if q_err_not_m else None,
            "qwen_bias_not_mentioned": round(sum(q_bias_not_m) / len(q_bias_not_m), 4) if q_bias_not_m else None,
            "qwen_mae_mentioned": round(sum(q_err_m) / len(q_err_m), 4) if q_err_m else None,
            "qwen_bias_mentioned": round(sum(q_bias_m) / len(q_bias_m), 4) if q_bias_m else None,
            "kimi_mae_not_mentioned": round(sum(k_err_not_m) / len(k_err_not_m), 4) if k_err_not_m else None,
            "kimi_mae_mentioned": round(sum(k_err_m) / len(k_err_m), 4) if k_err_m else None,
            "qwen_evidence_n": len(q_agree_g),
            "qwen_no_evidence_rate": round((tn + g1_q0) / len(q_agree_g), 4) if q_agree_g else None,
            "qwen_agree_rate": round(agree_rate, 4) if not math.isnan(agree_rate) else None,
            "qwen_kappa": round(kappa, 4) if not math.isnan(kappa) else None,
            "qwen_confusion": {"both_yes": tp, "both_no": tn, "auditor_yes_qwen_no": g1_q0, "auditor_no_qwen_yes": g0_q1},
        }
        if ellie_audit and key in ellie_audit.get("per_item", {}):
            row["ellie_asked_rate"] = ellie_audit["per_item"][key]["asked_rate"]
        per_item_rows.append(row)

    # Overall agreement across all 8 * N cells
    all_g, all_q = [], []
    for s in sids_all:
        if s in qwen and qwen[s]["has_evidence"] is not None:
            for idx, (key, _, _) in enumerate(ITEM_SPECS):
                all_g.append(1 if cov[s]["items"][key]["mentioned"] else 0)
                all_q.append(1 if qwen[s]["has_evidence"][idx] else 0)
    overall_agree = sum(1 for x, y in zip(all_g, all_q) if x == y) / len(all_g) if all_g else float("nan")
    overall_kappa = _cohen_kappa_binary(all_g, all_q)

    metrics = {
        "n_all": len(sids_all),
        "n_traindev": len(sids_td),
        "n_test": len(sids_test),
        "overall_qwen_cells": len(all_g),
        "overall_qwen_agree_rate": round(overall_agree, 4) if not math.isnan(overall_agree) else None,
        "overall_qwen_kappa": round(overall_kappa, 4) if not math.isnan(overall_kappa) else None,
        "per_item": per_item_rows,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Build stratified human validation sheet (20 subjects: 10 depressed, 10 non-depressed; mix of test + traindev)
    rng = random.Random(seed)
    dep_sids = [s for s in sids_all if s in gold and gold[s]["binary"] == 1]
    non_sids = [s for s in sids_all if s in gold and gold[s]["binary"] == 0]
    rng.shuffle(dep_sids)
    rng.shuffle(non_sids)
    half = human_sample_n // 2
    sample_sids = sorted(dep_sids[:half] + non_sids[: (human_sample_n - half)], key=int)

    sheet_path = out_dir / "human_validation_sheet.csv"
    with sheet_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "subject_id",
                "split",
                "item_key",
                "item_label",
                "human_mentioned_0_1",
                "human_notes",
                "auditor_mentioned",
                "auditor_status",
                "auditor_quote",
                "qwen_has_evidence",
            ]
        )
        for s in sample_sids:
            for idx, (key, _, label) in enumerate(ITEM_SPECS):
                it = cov[s]["items"][key]
                qev = qwen[s]["has_evidence"][idx] if (s in qwen and qwen[s]["has_evidence"] is not None) else ""
                w.writerow([s, cov[s]["split"], key, label, "", "", int(it["mentioned"]), it["status"], it["quote"], qev])

    # Write concise markdown report
    lines = [
        "# DAIC-WOZ PHQ-8 Topic-Coverage Audit (Participant-Only Transcripts)",
        "",
        f"- Subjects audited: **{len(sids_all)}** (train+dev {len(sids_td)}, test {len(sids_test)}).",
        f"- Overall agreement with Qwen0 evidence flag ({len(all_g)} cells): **{overall_agree:.1%}** (Cohen's κ = **{overall_kappa:.3f}**).",
        "",
        "## Per-Item Coverage and Qwen Evidence Agreement",
        "",
        "| Item | Not mentioned (All 189) | Mentioned (All 189) | Quote grounded | Qwen no-ev rate | Agree / κ | Not-mentioned gold>0 (TD 142) | Qwen bias (not-m / m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in per_item_rows:
        nm = f"{r['not_mentioned_rate_all']:.1%}" if r["not_mentioned_rate_all"] is not None else "—"
        mn = f"{r['mentioned_rate_all']:.1%}" if r["mentioned_rate_all"] is not None else "—"
        qg = f"{r['quote_grounded_rate']:.1%}" if r["quote_grounded_rate"] is not None else "—"
        qn = f"{r['qwen_no_evidence_rate']:.1%}" if r["qwen_no_evidence_rate"] is not None else "—"
        ak = (
            f"{r['qwen_agree_rate']:.1%} / {r['qwen_kappa']:.2f}"
            if r["qwen_agree_rate"] is not None and r["qwen_kappa"] is not None
            else "—"
        )
        gt0 = (
            f"{r['not_mentioned_gold_gt0_rate']:.1%} (n={r['not_mentioned_td_n']})"
            if r["not_mentioned_gold_gt0_rate"] is not None
            else "—"
        )
        qb = (
            f"{r['qwen_bias_not_mentioned']:+.2f} / {r['qwen_bias_mentioned']:+.2f}"
            if r["qwen_bias_not_mentioned"] is not None and r["qwen_bias_mentioned"] is not None
            else "—"
        )
        lines.append(f"| {r['label']} | {nm} | {mn} | {qg} | {qn} | {ak} | {gt0} | {qb} |")
    lines.append("")
    lines.append(f"Human validation sheet written to `{sheet_path.name}` ({len(sample_sids)} subjects × 8 items).")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_dir / 'metrics.json'}, {out_dir / 'report.md'}, {sheet_path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PHQ-8 topic-coverage audit on DAIC participant-only transcripts.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build")
    p_b.add_argument("--manifest", required=True, type=Path)
    p_b.add_argument("--out", required=True, type=Path)
    p_b.add_argument("--split", default="all", choices=("all", "traindev", "test"))
    p_b.add_argument("--allow-other-manifest", action="store_true")

    p_p = sub.add_parser("parse")
    p_p.add_argument("--prompts", required=True, type=Path)
    p_p.add_argument("--raw-dir", required=True, type=Path)
    p_p.add_argument("--out-dir", required=True, type=Path)
    p_p.add_argument("--model-name", required=True)

    p_a = sub.add_parser("analyze")
    p_a.add_argument("--responses", required=True, type=Path)
    p_a.add_argument("--daic-gold-dir", required=True, type=Path)
    p_a.add_argument("--qwen-phq8-dir", required=True, type=Path)
    p_a.add_argument("--out-dir", required=True, type=Path)
    p_a.add_argument("--kimi-traindev", type=Path, default=None)
    p_a.add_argument("--ellie-audit", type=Path, default=None)
    p_a.add_argument("--human-sample-n", type=int, default=20)
    p_a.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(args.manifest, args.out, split=args.split, allow_other_manifest=args.allow_other_manifest)
    elif args.cmd == "parse":
        parse(args.prompts, args.raw_dir, args.out_dir, model_name=args.model_name)
    elif args.cmd == "analyze":
        analyze(
            args.responses,
            args.daic_gold_dir,
            args.qwen_phq8_dir,
            args.out_dir,
            kimi_traindev_path=args.kimi_traindev,
            ellie_audit_path=args.ellie_audit,
            human_sample_n=args.human_sample_n,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
