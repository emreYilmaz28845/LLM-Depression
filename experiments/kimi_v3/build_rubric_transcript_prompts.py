#!/usr/bin/env python3
"""Build transcript-grounded rubric-induction prompts for Kimi K3.1 Pro (Item #2, 2026-12-14).

Unlike the earlier explanation-only rubrics, each training example includes the full participant
interview transcript together with Qwen3.8-27B's zero-shot explanation, prediction, and true label.
DAIC train+dev (142) fits in ~265k tokens and each Turkish fold (95-97) fits in ~228k tokens,
so all 6 prompts fit cleanly inside MAX_LEN=327680 on Kimi K3.1 Pro without truncation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms  # noqa: E402

LABEL = {1: "Depressed", 0: "Non-depressed"}

CONTEXT = {
    "daic": ("participant side only, DAIC-WOZ semi-structured interview",
             "the PHQ-8 questionnaire: Depressed means PHQ-8 >= 10",
             "interviews in another language (Turkish)", "DAIC-specific"),
    "turkish": ("the participant's spoken answers, in Turkish, to a positive and a negative question set; "
                "the 27B model explanations are in English and may quote Turkish",
                "the Beck Depression Inventory: Depressed means BDI >= 17",
                "interviews in another language (English)", "dataset-specific"),
}

SYSTEM = (
    "You are assisting a research study on depression screening from clinical interview transcripts. "
    "Below are the training participants' full interview transcripts ({ctx}), together with a 27B model's "
    "(Qwen3.8-27B) zero-shot explanation, prediction, and the true label ({lab}).\n\n"
    "Your job is not to classify anyone. Study BOTH the raw transcripts AND where the 27B model's reasoning "
    "succeeded or misled it, and write an additive scoring rubric grounded directly in what participants say."
)

TASK = """Write a depression-screening rubric based on the labelled transcripts and model explanations above.

Who will use it: a language model (about 27B parameters) will get the rubric and ONE new participant transcript,
with no labelled examples, and must output Depressed or Non-depressed. The same rubric may later be applied to
{other}, so keep criteria about what the participant says and how, not about the
exact interviewer questions of this dataset. If a cue is specific to this dataset's interview format, mark it
"({spec})". Write the rubric in English.

Requirements:
1. Derive the criteria directly from what separates truly Depressed from truly Non-depressed participants in the
   transcripts (and use the 27B model's errors to spot cues it over- or under-weighted), not from textbook
   knowledge alone. Prefer cues that held across many participants.
2. For each criterion give: a short name; what to look for in a transcript; evidence that counts for it and
   evidence that counts against it; the related PHQ-8 item if any; and points (0 to 3 or additive integer points).
3. All criteria are additive with non-negative points. Do not include protective or subtractive adjustments,
   base-rate sanity checks, or conditional overrides of the decision rule.
4. Give a scoring procedure and a single decision rule (a total-score threshold) that the model can follow step by
   step. Calibrate the threshold to the examples: {frac}.
5. List the misleading cues you saw (transcript cues or reasoning patterns that looked like depression but did not
   go with the Depressed label, and the reverse), so the user of the rubric avoids them.
6. Do not quote transcripts or explanations verbatim, do not mention example numbers, and do not include anything
   that could identify a participant. Paraphrase.
7. Plain Markdown, at most about 1200 words, no preamble. Do not use Markdown tables. End with the exact output
   format the model must use: one JSON object {{"criteria_scores": {{...}}, "total": <int>, "label": "Depressed" or
   "Non-depressed", "explanation": "<3-6 sentences>"}}.

After the rubric, add a section "## Notes for the researchers" (at most 200 words, not part of the rubric) on how
confident you are in each criterion and which patterns were weak or inconsistent in the examples."""


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_prompt(out: Path, name: str, dataset: str, train: list[dict], transcripts: dict[str, str],
                 held: set[str], source: str, seed: int, extra: dict) -> dict:
    assert train and not (held & {r["subject_id"] for r in train})
    train = sorted(train, key=lambda r: r["subject_id"])
    random.Random(seed).shuffle(train)
    parts = ["LABELLED TRANSCRIPTS AND 27B MODEL EXPLANATIONS"]
    for i, r in enumerate(train, 1):
        sid = r["subject_id"]
        tx = transcripts[sid].strip()
        exp = str(r.get("explanation", "")).strip()
        assert tx and exp, f"missing transcript or explanation for {sid}"
        parts.append(
            f"### Example {i}\n"
            f"Transcript:\n{tx}\n\n"
            f"27B model explanation: {exp}\n"
            f"27B model prediction: {LABEL[int(r['pred'])]}\n"
            f"True label: {LABEL[int(r['label'])]}"
        )
    block = "\n\n".join(parts)
    ctx, lab, other, spec = CONTEXT[dataset]
    system = SYSTEM.format(ctx=ctx, lab=lab)
    share = sum(int(r["label"]) == 1 for r in train) / len(train)
    task = TASK.format(other=other, spec=spec, frac=f"about {round(100 * share)}% of them are truly Depressed")
    meta = {
        "dataset": dataset, "name": name, "includes_transcripts": True,
        "n_train": len(train), "n_heldout": len(held), "heldout_ids": sorted(held),
        "train_depressed": sum(int(r["label"]) == 1 for r in train),
        "train_pred_correct": sum(int(r["pred"]) == int(r["label"]) for r in train),
        "source": source, "seed": seed,
        "system_sha256": sha(system), "task_sha256": sha(task), "block_sha256": sha(block),
        "approx_tokens": (len(system) + len(block) + len(task)) // 4,
        **extra,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"meta": meta, "system": system + "\n\n" + block, "user": task},
                                                 indent=1))
    summary = {k: meta[k] for k in ("name", "n_train", "n_heldout", "train_depressed", "approx_tokens")}
    print(json.dumps(summary))
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("daic_traindev", "turkish"))
    ap.add_argument("--responses", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--folds-csv", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in a.responses.read_text().splitlines() if l.strip()]
    for r in rows:
        r["subject_id"] = str(r["subject_id"])
    ids = {r["subject_id"] for r in rows}
    assert len(ids) == len(rows), "duplicate subject"
    ds = "daic" if a.dataset == "daic_traindev" else "turkish"
    subjects = ms.load_subjects(ds, a.manifest)
    transcripts = {sid: rec["text"] for sid, rec in subjects.items()}
    if a.dataset == "daic_traindev":
        test = {sid for sid, rec in subjects.items() if rec["split"] == "test"}
        assert len(test) == 47 and len(ids) == 189 and test <= ids
        write_prompt(a.out, "traindev_tx", "daic", [r for r in rows if r["subject_id"] not in test],
                     transcripts, test, str(a.responses), a.seed, {"manifest": str(a.manifest)})
    else:
        assert a.folds_csv is not None
        folds = ms.load_folds(a.folds_csv, "turkish", subjects)
        for k in sorted({v["fold"] for v in folds.values()}):
            held = {sid for sid, v in folds.items() if v["fold"] == k}
            write_prompt(a.out, f"tr_fold{k}_tx", "turkish", [r for r in rows if r["subject_id"] not in held],
                         transcripts, held, str(a.responses), a.seed,
                         {"fold": k, "folds_csv": str(a.folds_csv),
                          "folds_sha256": hashlib.sha256(a.folds_csv.read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
