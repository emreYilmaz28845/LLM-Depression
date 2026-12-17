#!/usr/bin/env python3
"""0-GPU CPU audit of Ellie's interviewer questions across all 189 DAIC-WOZ transcripts.

Descriptive corpus-protocol audit ONLY (never used as model input or for prediction):
counts in how many of the 189 DAIC-WOZ interviews Ellie's scripted turns ask about
each of the 8 PHQ-8 domains, and lists the exact matched stock utterances so the
mapping is 100% transparent and auditable.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

ELLIE_DOMAIN_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "anhedonia",
        "1. Anhedonia",
        re.compile(
            r"\b(do for fun|enjoy|hobbies|hobby|relax|free time|interest|passionate|like doing|things you like)\b",
            re.I,
        ),
    ),
    (
        "depressed_mood",
        "2. Depressed mood",
        re.compile(
            r"\b(depress|sad|down|happy|happiest|mood|feeling lately|feelings|diagnosed|ptsd|therapy|counselor|upset|cry)\b",
            re.I,
        ),
    ),
    (
        "sleep",
        "3. Sleep",
        re.compile(r"\b(sleep|sleeping|insomnia|nightmare|bedtime|wake up|rested)\b", re.I),
    ),
    (
        "tired_energy",
        "4. Tired / energy",
        re.compile(r"\b(tired|energy|fatigue|exhaust|sluggish|drained)\b", re.I),
    ),
    (
        "appetite",
        "5. Appetite",
        re.compile(r"\b(appetite|eat|eating|food|weight|meal|hungry|diet)\b", re.I),
    ),
    (
        "failure_guilt",
        "6. Failure / guilt",
        re.compile(r"\b(regret|guilt|guilty|failure|proud|mistake|shame|blame|hard on yourself)\b", re.I),
    ),
    (
        "concentrating",
        "7. Concentrating",
        re.compile(r"\b(concentrat|focus|attention|distract|forgetful)\b", re.I),
    ),
    (
        "psychomotor",
        "8. Psychomotor",
        re.compile(r"\b(restless|fidget|agitat|slowed down|moving slowly|sit still|pacing)\b", re.I),
    ),
]


def _normalize_ellie(text: str) -> str:
    # Strip parenthetical canonical prompt tags if any, normalize whitespace
    t = re.sub(r"\s+", " ", text.strip().lower())
    return t


def audit_ellie_transcripts(daic_root: Path) -> dict:
    files = sorted(daic_root.rglob("*_TRANSCRIPT.csv"))
    if not files:
        raise SystemExit(f"No *_TRANSCRIPT.csv files found under {daic_root}")

    per_domain_subjects: dict[str, set[str]] = {k: set() for k, _, _ in ELLIE_DOMAIN_PATTERNS}
    per_domain_utterances: dict[str, Counter[str]] = {k: Counter() for k, _, _ in ELLIE_DOMAIN_PATTERNS}
    all_ellie_questions: Counter[str] = Counter()
    subjects_seen: list[str] = []

    for fpath in files:
        m = re.match(r"(\d+)_TRANSCRIPT\.csv$", fpath.name)
        sid = m.group(1) if m else fpath.stem
        subjects_seen.append(sid)
        with fpath.open(newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                spk = (row.get("speaker") or "").strip().lower()
                if spk != "ellie":
                    continue
                val = (row.get("value") or "").strip()
                if not val:
                    continue
                norm = _normalize_ellie(val)
                all_ellie_questions[norm] += 1
                for key, _, pat in ELLIE_DOMAIN_PATTERNS:
                    if pat.search(norm):
                        per_domain_subjects[key].add(sid)
                        per_domain_utterances[key][norm] += 1

    n_subj = len(subjects_seen)
    per_item = {}
    for key, label, _ in ELLIE_DOMAIN_PATTERNS:
        cnt = len(per_domain_subjects[key])
        per_item[key] = {
            "label": label,
            "n_interviews_asked": cnt,
            "n_interviews_total": n_subj,
            "asked_rate": round(cnt / n_subj, 4) if n_subj else 0.0,
            "top_ellie_utterances": [
                {"utterance": u, "count": c} for u, c in per_domain_utterances[key].most_common(8)
            ],
        }

    return {
        "daic_root": str(daic_root),
        "n_interviews": n_subj,
        "n_unique_ellie_utterances": len(all_ellie_questions),
        "per_item": per_item,
    }


def write_outputs(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ellie_question_audit.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# DAIC-WOZ Ellie Question Coverage Audit (0-GPU Descriptive Protocol Check)",
        "",
        f"- Interviews scanned: **{result['n_interviews']}** (`*_TRANSCRIPT.csv`, Ellie turns only).",
        f"- Unique normalized Ellie utterances: **{result['n_unique_ellie_utterances']}**.",
        "",
        "| PHQ-8 Domain | Interviews where Ellie asks | Rate | Top matched Ellie utterances |",
        "|---|---:|---:|---|",
    ]
    for key, _, _ in ELLIE_DOMAIN_PATTERNS:
        it = result["per_item"][key]
        top_u = "; ".join(f"`{x['utterance'][:60]}` ({x['count']})" for x in it["top_ellie_utterances"][:3]) or "—"
        lines.append(f"| {it['label']} | {it['n_interviews_asked']}/{it['n_interviews_total']} | {it['asked_rate']:.1%} | {top_u} |")
    lines.append("")
    (out_dir / "ellie_question_audit.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="0-GPU CPU audit of Ellie's questions in DAIC-WOZ.")
    ap.add_argument("--daic-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(argv)
    res = audit_ellie_transcripts(args.daic_root)
    write_outputs(res, args.out_dir)
    print(f"Scanned {res['n_interviews']} interviews; wrote {args.out_dir / 'ellie_question_audit.md'}")


if __name__ == "__main__":
    main()
