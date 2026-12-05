"""Induce a depression-screening rubric from labelled DAIC train+dev transcripts with Claude Opus.

Cenk Hoca (phone, early 2026-12): let Opus extract a rubric from DAIC, then give that rubric to Qwen in the prompt so a
small local model can apply the patterns Opus found. This script does only the first step: one Opus call that sees every
official train + dev subject (transcript + binary PHQ-8 label, same shot block as OZY-162) and writes a rubric.
Official test subjects are never sent (asserted), so the rubric can later be evaluated on the 47 test subjects.

Usage:
  python experiments/manyshot_claude/induce_rubric.py --out-dir OUT --backend dry-run
  python experiments/manyshot_claude/induce_rubric.py --out-dir OUT --backend claude-cli --i-confirm-data-transfer-approved
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_claude_manyshot import (  # noqa: E402
    DEFAULT_MANIFEST, EVAL_SPLIT, LABEL_TEXT, REFERENCE_MANIFEST_SOURCE, SHOT_SPLITS, call_claude_cli,
    check_reference_manifest, load_subjects, sha256_text, shot_block)

SYSTEM_PROMPT = (
    "You are assisting a research study on depression screening from interview transcripts. "
    "Each transcript contains only the participant's side of a semi-structured clinical interview "
    "(DAIC-WOZ). Labels come from the PHQ-8 questionnaire: Depressed means PHQ-8 >= 10.\n\n"
    "Below are all labelled training participants of the study. Your job is not to classify anyone. "
    "Study the examples and write a scoring rubric that captures how the labels relate to the transcripts."
)

TASK_PROMPT = """Write a depression-screening rubric based on the labelled examples above.

Who will use it: a smaller language model (about 8B parameters) will get the rubric and ONE new participant transcript,
with no labelled examples, and must output Depressed or Non-depressed. The same rubric may later be applied to
interviews in another language (Turkish), so keep criteria about what the participant says and how, not about the
exact interviewer questions of this dataset. If a cue is specific to this dataset's interview format, mark it
"(DAIC-specific)".

Requirements:
1. Derive the criteria from the patterns that separate Depressed from Non-depressed participants in the examples,
   not from general textbook knowledge alone. Prefer cues that held across many examples.
2. For each criterion give: a short name; what to look for; evidence that counts for it and evidence that counts
   against it; the related PHQ-8 item if any; and points.
3. Give a scoring procedure and a decision rule (a total-score threshold) that a small model can follow step by step.
   Calibrate the threshold to the examples: about one third of them are Depressed.
4. List the misleading cues you saw in the examples (signals that look like depression but did not go with the
   Depressed label, and the reverse), so the user of the rubric avoids them.
5. Do not quote transcripts verbatim, do not mention example numbers, and do not include anything that could
   identify a participant. Paraphrase.
6. Plain Markdown, at most about 1200 words, no preamble. End with the exact output format the small model must
   use: one JSON object {"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed",
   "explanation": "<3-6 sentences>"}.

After the rubric, add a section "## Notes for the researchers" (at most 200 words, not part of the rubric) on how
confident you are in each criterion and which patterns were weak or inconsistent in the examples."""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--backend", choices=("dry-run", "claude-cli"), default="dry-run")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="high")
    p.add_argument("--shot-seed", type=int, default=0)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--i-confirm-data-transfer-approved", action="store_true",
                   help="Required for claude-cli: DAIC-WOZ transcripts leave this machine.")
    args = p.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest_sha256 = check_reference_manifest(args.manifest)
    subjects = load_subjects(args.manifest)
    shots = sorted((s for s in subjects.values() if s["split"] in SHOT_SPLITS), key=lambda s: s["subject_id"])
    random.Random(args.shot_seed).shuffle(shots)
    test_ids = {s["subject_id"] for s in subjects.values() if s["split"] == EVAL_SPLIT}
    if {s["subject_id"] for s in shots} & test_ids:
        raise AssertionError("A test subject is among the rubric examples.")
    prefix = shot_block(shots)
    system = SYSTEM_PROMPT + "\n\n" + prefix

    run_info = {
        "experiment": "DAIC rubric induction with Claude Opus (train+dev only)", "backend": args.backend,
        "model": args.model, "effort": args.effort, "shot_seed": args.shot_seed,
        "manifest_sha256": manifest_sha256, "manifest_source": REFERENCE_MANIFEST_SOURCE,
        "n_examples": len(shots), "example_label_counts": {LABEL_TEXT[k]: sum(s["label"] == k for s in shots) for k in (1, 0)},
        "n_test_subjects_excluded": len(test_ids), "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "task_prompt_sha256": sha256_text(TASK_PROMPT), "shot_block_sha256": sha256_text(prefix),
        "approx_input_tokens": (len(system) + len(TASK_PROMPT)) // 4,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(json.dumps(run_info, indent=1), flush=True)
    (out / "system_prompt.txt").write_text(SYSTEM_PROMPT)
    (out / "task_prompt.txt").write_text(TASK_PROMPT)
    if args.backend == "dry-run":
        (out / "dry_run.json").write_text(json.dumps(run_info, indent=1))
        print(f"[dry-run] wrote prompts to {out}; nothing was sent.")
        return
    if not args.i_confirm_data_transfer_approved:
        sys.exit("Refusing to send DAIC transcripts: pass --i-confirm-data-transfer-approved.")

    t0 = time.time()
    res = call_claude_cli(system, TASK_PROMPT, args.model, args.effort, args.timeout)
    answer = res.get("result", "").strip()
    run_info.update(seconds=round(time.time() - t0, 1), usage=res.get("usage"), cost_usd=res.get("total_cost_usd"),
                    model_usage=res.get("modelUsage"))
    (out / "run_info.json").write_text(json.dumps(run_info, indent=1))
    (out / "raw_answer.md").write_text(answer + "\n")
    rubric, _, notes = answer.partition("## Notes for the researchers")
    (out / "rubric.md").write_text(rubric.strip() + "\n")
    (out / "notes_for_researchers.md").write_text(notes.strip() + "\n")
    print(f"wrote {out / 'rubric.md'} ({len(rubric.split())} words, {run_info['seconds']}s)")


if __name__ == "__main__":
    main()
