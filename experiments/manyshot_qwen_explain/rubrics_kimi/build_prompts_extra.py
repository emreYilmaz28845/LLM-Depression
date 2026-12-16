#!/usr/bin/env python3
"""Rubric-induction prompts for Kimi K3.1 Pro, beyond the DAIC CV folds (2026-12-09).

daic_traindev: ONE rubric from the Qwen3.8-27B zero-shot explanations of the 142 official DAIC train+dev subjects
  (rows of daic_cv5/zero minus the official test 47; a zero-shot explanation does not depend on the fold).
  Scored later on the official test 47.
turkish: one rubric per Turkish LoRA outer fold (fold_assignments.csv), from the Qwen zero-shot explanations
  (tr_n0, v3_advisor_zeroshot) + BDI labels of the other four folds. Kimi runs on MN5 (local).
Same SYSTEM/TASK wording as build_prompts.py, adapted to the dataset. Only json/csv/stdlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

LABEL = {1: "Depressed", 0: "Non-depressed"}

CONTEXT = {
    "daic": ("participant side only, DAIC-WOZ semi-structured interview", "the PHQ-8 questionnaire: Depressed means "
             "PHQ-8 >= 10", "interviews in another language (Turkish)", "DAIC-specific"),
    "turkish": ("the participant's spoken answers, in Turkish, to a positive and a negative question set; the "
                "explanations are in English and may quote Turkish", "the Beck Depression Inventory: Depressed means "
                "BDI >= 17", "interviews in another language (English)", "dataset-specific"),
}

SYSTEM = (
    "You are assisting a research study on depression screening from clinical interview transcripts. "
    "A language model (Qwen3.8-27B) read each participant's interview transcript ({ctx}) and wrote a short "
    "explanation of its judgement, then predicted Depressed or Non-depressed. True labels come from {lab}.\n\n"
    "Below are the model's explanations for the training participants, each with the model's prediction and the "
    "true label. You do not see the transcripts. Your job is not to classify anyone. Study which reasoning "
    "patterns in the explanations go with the true labels (including where the model's reasoning misled it) and "
    "write a scoring rubric."
)

TASK = """Write a depression-screening rubric based on the labelled explanations above.

Who will use it: a language model (about 27B parameters) will get the rubric and ONE new participant transcript,
with no labelled examples, and must output Depressed or Non-depressed. The same rubric may later be applied to
{other}, so keep criteria about what the participant says and how, not about the
exact interviewer questions of this dataset. If a cue is specific to this dataset's interview format, mark it
"({spec})". Write the rubric in English.

Requirements:
1. Derive the criteria from the reasoning patterns that separate truly Depressed from truly Non-depressed
   participants in the explanations, not from general textbook knowledge alone. Prefer cues that held across many
   examples. Use the cases where the prediction was wrong to find cues the model over- or under-weighted.
2. For each criterion give: a short name; what to look for in a transcript; evidence that counts for it and
   evidence that counts against it; the related PHQ-8 item if any; and points.
3. All criteria are additive with non-negative points. Do not include protective or subtractive adjustments,
   base-rate sanity checks, or conditional overrides of the decision rule.
4. Give a scoring procedure and a single decision rule (a total-score threshold) that the model can follow step by
   step. Calibrate the threshold to the examples: {frac}.
5. List the misleading cues you saw (reasoning that looked like depression but did not go with the Depressed
   label, and the reverse), so the user of the rubric avoids them.
6. Do not quote explanations verbatim, do not mention example numbers, and do not include anything that could
   identify a participant. Paraphrase.
7. Plain Markdown, at most about 1200 words, no preamble. Do not use Markdown tables. End with the exact output
   format the model must use: one JSON object {{"criteria_scores": {{...}}, "total": <int>, "label": "Depressed" or
   "Non-depressed", "explanation": "<3-6 sentences>"}}.

After the rubric, add a section "## Notes for the researchers" (at most 200 words, not part of the rubric) on how
confident you are in each criterion and which patterns were weak or inconsistent in the examples."""


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def write(out: Path, name: str, dataset: str, train: list[dict], held: set[str], source: str, seed: int, extra: dict):
    assert train and not held & {r["subject_id"] for r in train}
    assert all(str(r.get("explanation", "")).strip() for r in train), "missing explanation"
    train = sorted(train, key=lambda r: r["subject_id"])
    random.Random(seed).shuffle(train)
    parts = ["LABELLED EXPLANATIONS"]
    for i, r in enumerate(train, 1):
        parts.append(f"### Example {i}\nModel explanation: {str(r['explanation']).strip()}\n"
                     f"Model prediction: {LABEL[int(r['pred'])]}\nTrue label: {LABEL[int(r['label'])]}")
    block = "\n\n".join(parts)
    ctx, lab, other, spec = CONTEXT[dataset]
    system = SYSTEM.format(ctx=ctx, lab=lab)
    share = sum(int(r["label"]) == 1 for r in train) / len(train)
    task = TASK.format(other=other, spec=spec, frac=f"about {round(100 * share)}% of them are truly Depressed")
    meta = {"dataset": dataset, "name": name, "n_train": len(train), "n_heldout": len(held),
            "heldout_ids": sorted(held), "train_depressed": sum(int(r["label"]) == 1 for r in train),
            "train_pred_correct": sum(int(r["pred"]) == int(r["label"]) for r in train), "source": source,
            "seed": seed, "system_sha256": sha(system), "task_sha256": sha(task), "block_sha256": sha(block),
            "approx_tokens": (len(system) + len(block) + len(task)) // 4, **extra}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"meta": meta, "system": system + "\n\n" + block, "user": task},
                                                 indent=1))
    print(json.dumps({x: meta[x] for x in ("name", "n_train", "n_heldout", "train_depressed", "approx_tokens")}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("daic_traindev", "turkish"))
    ap.add_argument("--responses", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, help="DAIC manifest jsonl (split field) for daic_traindev")
    ap.add_argument("--folds-csv", type=Path, help="fold_assignments.csv for turkish")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.responses.read_text().splitlines() if l.strip()]
    for r in rows:
        r["subject_id"] = str(r["subject_id"])
    ids = {r["subject_id"] for r in rows}
    assert len(ids) == len(rows), "duplicate subject"
    if a.dataset == "daic_traindev":
        split = {}
        for l in a.manifest.read_text().splitlines():
            if l.strip():
                m = json.loads(l)
                split.setdefault(str(m["subject_id"]), str(m["split_original"]))
        test = {s for s, sp in split.items() if sp == "test"}
        assert len(test) == 47 and len(ids) == 189 and test <= ids, (len(test), len(ids))
        write(a.out, "traindev", "daic", [r for r in rows if r["subject_id"] not in test], test,
              str(a.responses), a.seed, {"manifest": str(a.manifest)})
    else:
        fold = {}
        with a.folds_csv.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["dataset"] == "turkish" and r["role"] == "test":
                    assert r["subject_id"] not in fold
                    fold[r["subject_id"]] = int(r["fold"])
        assert set(fold) == ids and len(ids) == 120, (len(fold), len(ids))
        lab = {r["subject_id"]: int(r["label"]) for r in rows}
        with a.folds_csv.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["dataset"] == "turkish":
                    assert int(r["label"]) == lab[r["subject_id"]], "fold file label differs"
        for k in sorted(set(fold.values())):
            held = {s for s, v in fold.items() if v == k}
            write(a.out, f"tr_fold{k}", "turkish", [r for r in rows if fold[r["subject_id"]] != k], held,
                  str(a.responses), a.seed, {"fold": k, "folds_csv": str(a.folds_csv),
                                             "folds_sha256": hashlib.sha256(a.folds_csv.read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
