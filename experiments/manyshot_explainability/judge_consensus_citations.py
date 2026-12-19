"""Blind pairwise Claude Opus judgement of cited example sets (Option a: consensus vs seed-0, DAIC test47 only).

Evaluates the cited example sets directly (not explanation prose) to isolate whether consensus-cited
examples (repeatedly cited across K=5 shot orders) are clinically more similar and relevant to the
target participant than naive seed-0 citations.

Protocol & guardrails:
  - DAIC-WOZ ONLY (requires --i-confirm-daic-transfer-approved; never Turkish).
  - Gold target label, run names, seed numbers, and consensus/seed-0 identity are NEVER shown to the judge.
  - Only eligible targets where both sets are non-empty and differ (set(consensus) != set(seed0)) are judged.
  - Every eligible target is judged twice with A/B order swapped (AB and BA) so position preference cancels out;
    a set 'wins' a target only if both orders agree.
  - Resumable: writes one JSON line per (subject, order) to OUT_DIR/judgements.jsonl.

Usage:
  python experiments/manyshot_explainability/judge_consensus_citations.py \
      --consensus-json OUT/consensus_citations.json --manifest DAIC_MANIFEST --out-dir OUT/judge \
      --threshold ge2 --i-confirm-daic-transfer-approved
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from scipy.stats import binomtest

LABEL_TEXT = {1: "Depressed", 0: "Non-depressed"}
CRITERIA = ("citation_validity", "clinical_relevance", "specificity")

SYSTEM = (
    "You are an expert in clinical psychology evaluating reference cases selected by an AI screening system. "
    "The system read a target participant's side of a semi-structured clinical interview (DAIC-WOZ) and cited "
    "a set of reference interview cases (each with its transcript and known screening label 'Depressed' or "
    "'Non-depressed') as supporting evidence.\n\n"
    "You are given the target participant's transcript and two anonymous sets of cited reference cases: "
    "Set A and Set B. You do NOT know the target participant's true label, and you should NOT guess or judge "
    "which diagnosis is correct.\n\n"
    "Score each set 1 (poor) to 5 (excellent) on:\n"
    "1. citation_validity: are the reference cases in this set genuinely similar to the target participant "
    "in clinically meaningful presentation (symptoms, themes, protective factors, severity cues)?\n"
    "2. clinical_relevance: how useful are these reference cases for understanding depression-relevant evidence "
    "(PHQ-8 symptoms: interest, mood, sleep, energy, appetite, self-worth, concentration, psychomotor; history)?\n"
    "3. specificity: are the reference cases specifically matched to this participant's presentation rather than "
    "generic or superficial?\n\n"
    "Then choose which set provides stronger, more valid supporting evidence for a clinician reviewing this case "
    "('A', 'B', or 'tie').\n\n"
    "Answer with JSON only: "
    "{\"A\": {\"citation_validity\": n, \"clinical_relevance\": n, \"specificity\": n}, "
    "\"B\": {\"citation_validity\": n, \"clinical_relevance\": n, \"specificity\": n}, "
    "\"preferred\": \"A\"|\"B\"|\"tie\", \"reason\": \"one sentence\"}"
)


def load_daic_manifest(manifest: Path) -> tuple[dict[str, str], dict[str, int]]:
    tx: dict[str, str] = {}
    lab: dict[str, int] = {}
    for line in Path(manifest).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        s = str(row["subject_id"])
        t = str(row["full_participant_transcript"]).strip()
        if tx.setdefault(s, t) != t:
            raise ValueError(f"Subject {s}: rows disagree on transcript.")
        lab.setdefault(s, int(row["label"]))
    return tx, lab


def select_eligible_targets(
    consensus_data: dict[str, Any],
    threshold_key: str = "ge2",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select targets where both consensus and seed-0 sets are non-empty and differ."""
    if consensus_data.get("dataset") != "daic":
        raise ValueError(f"Blind judge is DAIC-only (refusing dataset={consensus_data.get('dataset')!r}).")

    eligible: list[dict[str, Any]] = []
    stats = {
        "total_targets": 0,
        "missing_consensus": 0,
        "missing_seed0": 0,
        "identical_sets": 0,
        "eligible": 0,
    }
    for sid, t in sorted(
        consensus_data["targets"].items(),
        key=lambda kv: (not kv[0].isdigit(), int(kv[0]) if kv[0].isdigit() else 0, kv[0]),
    ):
        stats["total_targets"] += 1
        cset = list(t["consensus"].get(threshold_key) or [])
        s0set = list(t.get("seed0_cited") or [])
        if not cset:
            stats["missing_consensus"] += 1
            continue
        if not s0set:
            stats["missing_seed0"] += 1
            continue
        if set(cset) == set(s0set):
            stats["identical_sets"] += 1
            continue
        stats["eligible"] += 1
        eligible.append({"subject_id": sid, "consensus_ids": cset, "seed0_ids": s0set})
    return eligible, stats


def _format_case_set(
    label_name: str,
    ids: list[str],
    tx: dict[str, str],
    labels: dict[str, int],
    max_chars_per_case: int = 8000,
) -> str:
    blocks = [f"=== {label_name} ({len(ids)} cited reference case(s)) ==="]
    for idx, cid in enumerate(ids, start=1):
        text = tx[cid]
        if len(text) > max_chars_per_case:
            text = text[:max_chars_per_case] + "\n[...truncated...]"
        blocks.append(f"[Case {idx} | Screening Label: {LABEL_TEXT[labels[cid]]}]\n{text}")
    return "\n\n".join(blocks)


def build_judge_prompt(
    target_id: str,
    set_a_ids: list[str],
    set_b_ids: list[str],
    tx: dict[str, str],
    labels: dict[str, int],
    max_chars_per_case: int = 8000,
) -> str:
    target_text = tx[target_id]
    if len(target_text) > max_chars_per_case:
        target_text = target_text[:max_chars_per_case] + "\n[...truncated...]"
    parts = [
        "=== Target Participant Transcript (true label hidden) ===",
        target_text,
        "",
        _format_case_set("Set A", set_a_ids, tx, labels, max_chars_per_case),
        "",
        _format_case_set("Set B", set_b_ids, tx, labels, max_chars_per_case),
    ]
    return "\n".join(parts)


def parse_judge_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"No JSON object found in judge output: {text[:200]!r}")
    obj = json.loads(m.group(0))
    for side in ("A", "B"):
        if side not in obj:
            raise ValueError(f"Missing side {side} in judge output")
        for c in CRITERIA:
            val = int(obj[side][c])
            if not 1 <= val <= 5:
                raise ValueError(f"Out-of-range score {side}.{c}={val}")
    if obj.get("preferred") not in ("A", "B", "tie"):
        raise ValueError(f"Invalid preferred={obj.get('preferred')!r}")
    return obj


def call_claude(prompt: str, model: str = "opus", effort: str = "high", timeout: int = 900) -> str:
    with tempfile.TemporaryDirectory() as cwd:
        sf = Path(cwd) / "system.txt"
        sf.write_text(SYSTEM)
        cmd = [
            "claude", "-p", "--model", model, "--effort", effort,
            "--output-format", "json", "--system-prompt-file", str(sf),
            "--tools", "", "--strict-mcp-config", "--setting-sources", "local",
            "--no-session-persistence",
        ]
        env = {k: v for k, v in os.environ.items() if k != "CLAUDE_EFFORT"}
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=timeout, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[-1000:]}")
    out = json.loads(p.stdout)
    if out.get("is_error"):
        raise RuntimeError(str(out)[:1000])
    return str(out["result"])


def summarize_judgements(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate A/B-swapped judgements into consensus vs seed-0 wins, ties, sign test, and mean scores."""
    by_sub: dict[str, dict[str, dict[str, Any]]] = {}
    for r in records:
        by_sub.setdefault(str(r["subject_id"]), {})[r["order"]] = r

    scores = {"consensus": {c: [] for c in CRITERIA}, "seed0": {c: [] for c in CRITERIA}}
    wins = {"consensus": 0, "seed0": 0, "tie_or_disagree": 0}
    n_complete = 0

    for sid, orders in sorted(by_sub.items()):
        if "AB" not in orders or "BA" not in orders:
            continue
        n_complete += 1
        ab = orders["AB"]["parsed"]
        ba = orders["BA"]["parsed"]
        # AB: A=consensus, B=seed0; BA: A=seed0, B=consensus
        for c in CRITERIA:
            scores["consensus"][c].append((ab["A"][c] + ba["B"][c]) / 2.0)
            scores["seed0"][c].append((ab["B"][c] + ba["A"][c]) / 2.0)

        pref_ab = {"A": "consensus", "B": "seed0", "tie": "tie"}[ab["preferred"]]
        pref_ba = {"A": "seed0", "B": "consensus", "tie": "tie"}[ba["preferred"]]
        if pref_ab == pref_ba and pref_ab in ("consensus", "seed0"):
            wins[pref_ab] += 1
        else:
            wins["tie_or_disagree"] += 1

    decided = wins["consensus"] + wins["seed0"]
    sign_p = float(binomtest(wins["consensus"], decided, 0.5).pvalue) if decided > 0 else None

    mean_scores = {}
    for side in ("consensus", "seed0"):
        mean_scores[side] = {
            c: round(sum(vals) / len(vals), 3) if vals else None
            for c, vals in scores[side].items()
        }

    return {
        "n_subjects_complete": n_complete,
        "wins": wins,
        "sign_test_p_two_sided": round(sign_p, 6) if sign_p is not None else None,
        "mean_scores": mean_scores,
    }


def run_judge(
    consensus_data: dict[str, Any],
    manifest: Path,
    out_dir: Path,
    threshold_key: str = "ge2",
    model: str = "opus",
    effort: str = "high",
    plan_only: bool = False,
    summarize_only: bool = False,
    judge_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    eligible, elig_stats = select_eligible_targets(consensus_data, threshold_key=threshold_key)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / "judgements.jsonl"

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if jpath.exists():
        for line in jpath.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            existing[(str(r["subject_id"]), str(r["order"]))] = r

    if plan_only:
        plan = {"threshold": threshold_key, "eligibility": elig_stats, "already_done_pairs": len(existing)}
        (out_dir / "judge_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        return plan

    if not summarize_only:
        tx, lab = load_daic_manifest(manifest)
        caller = judge_fn or (lambda prompt: call_claude(prompt, model=model, effort=effort))
        for item in eligible:
            sid = item["subject_id"]
            for order, (a_ids, b_ids) in (
                ("AB", (item["consensus_ids"], item["seed0_ids"])),
                ("BA", (item["seed0_ids"], item["consensus_ids"])),
            ):
                if (sid, order) in existing:
                    continue
                prompt = build_judge_prompt(sid, a_ids, b_ids, tx, lab)
                raw = caller(prompt)
                parsed = parse_judge_json(raw)
                rec = {
                    "subject_id": sid,
                    "order": order,
                    "a_is": "consensus" if order == "AB" else "seed0",
                    "b_is": "seed0" if order == "AB" else "consensus",
                    "consensus_ids": item["consensus_ids"],
                    "seed0_ids": item["seed0_ids"],
                    "parsed": parsed,
                    "raw": raw,
                }
                with jpath.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                existing[(sid, order)] = rec

    summary = {
        "dataset": "daic",
        "threshold": threshold_key,
        "eligibility": elig_stats,
        **summarize_judgements(list(existing.values())),
    }
    (out_dir / "judge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = [
        f"# Blind Citation-Set Judge (DAIC test47, `{threshold_key}` consensus vs seed-0)",
        "",
        f"- Eligibility: `{elig_stats['eligible']}/{elig_stats['total_targets']}` "
        f"(missing consensus: {elig_stats['missing_consensus']}, missing seed0: {elig_stats['missing_seed0']}, "
        f"identical sets: {elig_stats['identical_sets']}).",
        f"- Complete A/B-swapped pairs: `{summary['n_subjects_complete']}`.",
        f"- Pairwise wins: consensus `{summary['wins']['consensus']}`, seed-0 `{summary['wins']['seed0']}`, "
        f"tie/disagree `{summary['wins']['tie_or_disagree']}` (two-sided sign test p=`{summary['sign_test_p_two_sided']}`).",
        "",
        "| Criterion (1-5) | Consensus | Seed-0 |",
        "|---|---|---|",
    ]
    for c in CRITERIA:
        md.append(f"| {c} | {summary['mean_scores']['consensus'][c]} | {summary['mean_scores']['seed0'][c]} |")
    (out_dir / "JUDGE_CONSENSUS.md").write_text("\n".join(md) + "\n")
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--consensus-json", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--threshold", default="ge2", help="Consensus key in consensus_citations.json (e.g. ge2, ge3).")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--i-confirm-daic-transfer-approved", action="store_true",
                    help="Required guard before sending DAIC transcripts to Anthropic via claude -p.")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if not (args.plan_only or args.summarize_only) and not args.i_confirm_daic_transfer_approved:
        raise SystemExit("Refusing to call Anthropic without --i-confirm-daic-transfer-approved (DAIC only).")
    consensus_data = json.loads(args.consensus_json.read_text())
    res = run_judge(
        consensus_data=consensus_data,
        manifest=args.manifest,
        out_dir=args.out_dir,
        threshold_key=args.threshold,
        model=args.model,
        effort=args.effort,
        plan_only=args.plan_only,
        summarize_only=args.summarize_only,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
