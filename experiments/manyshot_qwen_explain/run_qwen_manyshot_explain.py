"""Qwen3.8-27B many-shot classification with a generated explanation (advisor prompt v3_advisor).

No embeddings and no head: the model reads numbered labelled examples (full participant transcript ->
gold label) and then one target transcript, and generates a JSON answer with the explanation first
and the label last (greedy, thinking off). The label is read from the generated answer; an answer
without a valid label is INVALID and scored as the wrong class.

Protocols (agreed with the user, 2026-11-24):
  daic     OZY-159/162 layout: the official train + dev subjects (142) are the shots, in one fixed
           order (one shared prefix); each official test subject (47) is classified after them.
  turkish  LOPO over the 120 pooled_t17 participants: the target is classified after the other 119
           (one prompt per target; both question sets of a participant always travel together).
           Metrics are pooled over the 120 answers (one confusion matrix), not averaged.
  folds    (--protocol folds, 2026-12-01, Cenk Hoca: compare with LoRA on the same sets) for turkish,
           androids, cmdc, d3tec: the LoRA outer folds from --folds-csv (fold_assignments.csv; Androids =
           the merged folds, see configs/README.md "Canonical fold sets"). A target in fold k sees only the
           train subjects of fold k as shots, in one fixed global order (one shared prefix per fold).
           Headline = mean over the 5 folds of the per-fold strict metrics (configs/README.md CV rule);
           pooled metrics are kept as a secondary view.

Text = full transcripts from the reference manifests of the frozen Qwen3.8 text runs (no 4000-char
cap): DAIC ``full_participant_transcript``; Turkish = the positive-set and negative-set subject
transcripts built exactly as the pooled text-only reference (``src/data/runtime``). The manifest file
hash is checked against the reference.

Secondary score: after the answer is generated, the mean log-probability of each label string at the
label slot (same answer text before it) is recorded, giving a continuous margin for AUROC. The
reported label is always the generated one.

Usage:
  python experiments/manyshot_qwen_explain/run_qwen_manyshot_explain.py --dataset daic \
      --manifest M --model-dir D --out-dir OUT --plan-only
  ... (without --plan-only on MN5; resumable: finished targets in responses.jsonl are skipped)
  ... --metrics-only
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.manyshot_claude import run_claude_manyshot as claude_prompts  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import (  # noqa: E402
    LABEL_TEXT, LABEL_VALUE_START, PROMPT_VERSION, REJECT_TEXT, cited_examples, parse_answer, parse_answer_reject,
    parse_confidence, shot_block, system_prompt, system_prompt_reject, system_prompt_zeroshot, system_with_shots,
    system_with_shots_reject, target_block, system_prompt_decide, system_with_shots_decide,
)
from experiments.manyshot_qwen_explain import ozy183, prompt_phq8_yesno, prompt_rubric  # noqa: E402

# Prompts: v3_advisor = many-shot with explanation (this module's main protocol). zeroshot_phq8 = the
# Claude zero-shot v4 prompt imported unchanged (eight PHQ-8 item scores 0-3, label = sum >= 10), DAIC only,
# so Qwen and Opus see byte-identical text.
# rubric_v1 = Opus-induced rubric + one transcript, no examples (prompt_rubric.py); DAIC test 47 or all Turkish.
# OZY-183 (DAIC only, PHQ-8 8-12 = not confident): v3_fourclass / v3_exclude = v3_advisor with four-class example
# labels (answer adds "confidence") or with the not-confident examples removed; rubric_v2_fourclass / rubric_v2_exclude
# = rubrics Opus wrote from the same two example variants.
# rubric_kimi = Kimi K3.1 Pro rubric of the target's CV fold + one transcript, no examples (DAIC 5-fold CV only).
# v3_reject (C1, Cenk Hoca 2026-12-10) = v3_advisor with a third answer label "Can't tell"; binary example labels.
PROMPTS = ("v3_advisor", "zeroshot_phq8", "rubric_v1", "v3_fourclass", "v3_exclude", "rubric_v2_fourclass",
           "rubric_v2_exclude", "rubric_kimi", "v3_reject", "v3_reject_lf", "v3_reject_v2", "zeroshot_phq8_yesno",
           "rubric_kimi_yesno", "rubric_kimi_tx", "manyshot_phq8", "v3_decide",
           "zeroshot_phq8_total", "manyshot_phq8_total")
# v3_decide (Cenk Hoca 2026-12-14): v3 zero-/many-shot text without the explanation request; answer {"label": ...} only.
# zeroshot_phq8_yesno (Cenk Hoca 2026-12-10) = zeroshot_phq8 with Yes/No items instead of 0-3 (prompt_phq8_yesno.py).
PHQ8_PROMPTS = ("zeroshot_phq8", "zeroshot_phq8_yesno", "zeroshot_phq8_total")
PHQ8_TOTAL_PROMPTS = ("zeroshot_phq8_total", "manyshot_phq8_total")
# manyshot_phq8 (user 2026-12-13): the zeroshot_phq8 0-3 item prompt after the same labelled examples as v3_advisor
# (same shots and order: DAIC 142 train+dev, Turkish LOPO 119). Examples carry only the binary label (Turkish has no
# PHQ-8 items); the label rule stays item sum >= 10, fixed before the run (prompt_phq8_yesno.manyshot_phq8_system).
REJECT_PROMPTS = ("v3_reject", "v3_reject_lf", "v3_reject_v2")  # _lf: label first + cost; _v2: explanation first + cost + "Can't tell" is acceptable
RUBRIC_PROMPTS = ("rubric_v1", "rubric_v2_fourclass", "rubric_v2_exclude", "rubric_kimi", "rubric_kimi_yesno", "rubric_kimi_tx")
KIMI_PROMPTS = ("rubric_kimi", "rubric_kimi_yesno", "rubric_kimi_tx")
MANYSHOT_VARIANT = {"v3_fourclass": "fourclass", "v3_exclude": "exclude"}
FOURCLASS_PROMPTS = ("v3_fourclass", "rubric_v2_fourclass")

# Reference manifests of the frozen Qwen3.8 text runs (extraction_metadata manifest_file_sha256).
REFERENCE_MANIFEST_SHA256 = {
    "daic": "8d96abc2a411403f0340792c0906cc1d9d9b8bf6c62ab0b07aa081b42894659d",
    "turkish": "a0daf6658f111f113bcf17231a6abbc0b8a472a3d60d9ddf76cd9ff25eb4e089",
    # extraction_metadata of the frozen Qwen3.8 text_only_native caches (Androids: mergedfolds runtime)
    "androids": "10173b5e5404fa6c8d4fdfe4a3d0a903896dd1688cd9caf2ccba8ee475fec3b0",
    "cmdc": "3a8d54eb80472420bba3ccb51081cdc19c5a6cdff45fbc73b6396e0e171a0a74",
    "d3tec": "39ba372e798c9671418e8882ab9f6a2528a1eb0395c86404e2ae04b345d33107",
}
# Canonical LoRA fold membership (configs/README.md "Canonical fold sets").
REFERENCE_FOLDS_SHA256 = "142dd24e1ac2b732939da79c96161555784f2b2f31e5b6f772d7b7b9cd150549"
# DAIC 5-fold CV over all 189 subjects (Cenk Hoca 2026-12-07: report official test 47 + 5-fold CV 189);
# daic_cv5_seed100_folds.csv = experiments/papermaxxing/make_daic_cv5_folds.py (stratified by PHQ-8 binary, seed 100).
DAIC_CV5_FOLDS_SHA256 = "d03818989e9b05a24527a7731a0f4d4b93834090275529736dc0725e6e4b8ea8"
# DAIC 5-fold CV strictly within official train+dev (n=142, test47 excluded; stratified by PHQ-8 binary, seed 100).
DAIC_TRAINDEV142_FOLDS_SHA256 = "fc7ff580fecef5ce903241b6c0a76fd4a170ab9148e8e21bcd3da54d9f46aa8b"
FOLD_DATASET_KEY = {"daic": "daic", "turkish": "turkish", "androids": "androids_interview", "cmdc": "cmdc",
                    "d3tec": "d3tec"}
HARMONIZED_NAME = {"androids": "androids_interview", "cmdc": "cmdc", "d3tec": "d3tec"}
DATASETS = ("daic", "turkish", "androids", "cmdc", "d3tec")
DAIC_SHOT_SPLITS = ("train", "val")
DAIC_EVAL_SPLIT = "test"
TURKISH_CONDITIONS = (("pos_only_t17", "Positive question set"), ("negative_only_t17", "Negative question set"))
TURKISH_THRESHOLD = 17.0
USER_TURN_MARK = "<|im_start|>user"
CLOSED_THINK = "<think>\n\n</think>\n\n"
ANSWER_ORDER = (1, 0)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_ids(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- data


def load_daic(rows: list[dict]) -> dict[str, dict]:
    subjects: dict[str, dict] = {}
    for row in rows:
        rec = {"subject_id": str(row["subject_id"]), "split": str(row["split_original"]),
               "label": int(row["label"]), "text": str(row["full_participant_transcript"]).strip(),
               "score": None}
        prev = subjects.setdefault(rec["subject_id"], rec)
        if prev != rec:
            raise ValueError(f"DAIC subject {rec['subject_id']}: rows disagree on split/label/text.")
    return subjects


def load_turkish(rows: list[dict]) -> dict[str, dict]:
    from src.data.runtime import _harmonized_subject_transcripts, _ordered_subject_rows  # noqa: PLC0415

    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cond = str(row.get("dataset_variant", "")).strip()
        if cond not in dict(TURKISH_CONDITIONS):
            raise ValueError(f"Unexpected Turkish dataset_variant {cond!r}.")
        grouped[str(row["subject_id"])][cond].append(row)
    subjects: dict[str, dict] = {}
    for sid in sorted(grouped):
        by_cond = grouped[sid]
        if set(by_cond) != set(dict(TURKISH_CONDITIONS)):
            raise ValueError(f"Turkish subject {sid} lacks a question set.")
        all_rows = [r for rs in by_cond.values() for r in rs]
        labels = {int(r["label"]) for r in all_rows}
        scores = {float(r["score"]) for r in all_rows}
        if len(labels) != 1 or len(scores) != 1:
            raise ValueError(f"Turkish subject {sid}: inconsistent label or score.")
        label, score = labels.pop(), scores.pop()
        if label != int(score >= TURKISH_THRESHOLD):
            raise ValueError(f"Turkish subject {sid}: label is not score >= {TURKISH_THRESHOLD}.")
        parts = []
        for cond, title in TURKISH_CONDITIONS:
            text = _harmonized_subject_transcripts(_ordered_subject_rows(by_cond[cond]), "turkish").get(sid, "")
            if not text.strip():
                raise ValueError(f"Turkish subject {sid}: empty {cond} transcript.")
            parts.append(f"[{title}]\n{text.strip()}")
        subjects[sid] = {"subject_id": sid, "split": "all", "label": label, "text": "\n\n".join(parts),
                         "score": score}
    return subjects


def load_harmonized(rows: list[dict], dataset: str) -> dict[str, dict]:
    """Androids / CMDC / D3TEC: the subject transcript exactly as the harmonized text-only reference builds it."""
    from src.data.runtime import _harmonized_subject_transcripts, _ordered_subject_rows  # noqa: PLC0415

    name = HARMONIZED_NAME[dataset]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if str(row.get("dataset", "")).lower() != name:
            raise ValueError(f"Unexpected dataset {row.get('dataset')!r} in a {name} manifest.")
        grouped[str(row["subject_id"])].append(row)
    subjects: dict[str, dict] = {}
    for sid in sorted(grouped):
        labels = {int(r["label"]) for r in grouped[sid]}
        if len(labels) != 1:
            raise ValueError(f"{name} subject {sid}: inconsistent label.")
        text = _harmonized_subject_transcripts(_ordered_subject_rows(grouped[sid]), name).get(sid, "").strip()
        subjects[sid] = {"subject_id": sid, "split": "all", "label": labels.pop(), "text": text, "score": None}
    return subjects


def load_folds(path: Path, dataset: str, subjects: dict[str, dict]) -> dict[str, dict]:
    """fold_assignments.csv -> {subject_id: {"fold": k, "train": set of fold-k train subject ids}}."""
    import csv  # noqa: PLC0415

    key = FOLD_DATASET_KEY[dataset]
    test_of: dict[str, int] = {}
    train: dict[int, set[str]] = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] != key:
                continue
            sid, fold = str(r["subject_id"]), int(r["fold"])
            if sid in subjects and int(r["label"]) != subjects[sid]["label"]:
                raise ValueError(f"Fold file label differs from the manifest for {sid}.")
            if r["role"] == "test":
                if sid in test_of:
                    raise ValueError(f"{sid} is held out twice in the fold file.")
                test_of[sid] = fold
            elif r["role"] == "train":
                train[fold].add(sid)
            else:
                raise ValueError(f"Unknown role {r['role']!r}.")
    if set(test_of) != set(subjects):
        raise ValueError(f"Fold file and manifest subjects differ: {len(set(test_of) ^ set(subjects))} ids.")
    for fold, members in train.items():
        held = {s for s, k in test_of.items() if k == fold}
        if members & held or members | held != set(subjects):
            raise ValueError(f"Fold {fold}: train/test overlap or incomplete cover.")
    return {sid: {"fold": k, "train": train[k]} for sid, k in test_of.items()}


def load_subjects(dataset: str, manifest: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    subjects = (load_daic(rows) if dataset == "daic" else load_turkish(rows) if dataset == "turkish"
                else load_harmonized(rows, dataset))
    for rec in subjects.values():
        if not rec["text"]:
            raise ValueError(f"Subject {rec['subject_id']}: empty transcript.")
    return subjects


def build_fold_tasks(subjects: dict[str, dict], folds: dict[str, dict], shot_seed: int,
                     n_shots: int | None = None) -> list[dict]:
    """--protocol folds: target in fold k gets the train subjects of fold k, in one fixed global order.
    Tasks are grouped by fold, so each fold shares one prefix. --n-shots N = the first N of that order."""
    order = sorted(subjects.values(), key=lambda s: s["subject_id"])
    random.Random(shot_seed).shuffle(order)
    min_train = min(len(v["train"]) for v in folds.values())
    if n_shots is not None and not 0 <= n_shots <= min_train:
        raise ValueError(f"--n-shots must be in 0..{min_train} (smallest fold train set).")
    tasks = []
    for t in sorted(subjects.values(), key=lambda s: (folds[s["subject_id"]]["fold"], s["subject_id"])):
        train = folds[t["subject_id"]]["train"]
        shots = [s for s in order if s["subject_id"] in train]
        if n_shots is not None:
            shots = shots[:n_shots]
        if t["subject_id"] in {s["subject_id"] for s in shots}:
            raise AssertionError("The target is among its own shots.")
        tasks.append({"target": t, "shots": shots, "fold": folds[t["subject_id"]]["fold"]})
    return tasks


def build_nested_pair_tasks(subjects: dict[str, dict], folds: dict[str, dict], shot_seed: int,
                            n_shots: int | None = None) -> list[dict]:
    """--protocol nested-pairs: for every unordered fold pair (a, b) with a < b, shots are the remaining folds
    F \\ {a, b} in the fixed global order. Targets in fold a get outer_fold=b (used to select outer fold b's
    reject band without seeing fold b); targets in fold b get outer_fold=a. Tasks are grouped by pair (a, b),
    so all 10 unordered pairs share 10 contiguous prefixes instead of 20."""
    order = sorted(subjects.values(), key=lambda s: s["subject_id"])
    random.Random(shot_seed).shuffle(order)
    fold_ids = sorted({v["fold"] for v in folds.values()})
    by_fold: dict[int, list[dict]] = {
        k: sorted((subjects[sid] for sid, info in folds.items() if info["fold"] == k), key=lambda s: s["subject_id"])
        for k in fold_ids
    }
    pairs = [(a, b) for idx_a, a in enumerate(fold_ids) for b in fold_ids[idx_a + 1:]]
    tasks: list[dict] = []
    for pair_idx, (a, b) in enumerate(pairs):
        shots = [s for s in order if folds[s["subject_id"]]["fold"] not in (a, b)]
        if n_shots is not None:
            if not 0 <= n_shots <= len(shots):
                raise ValueError(f"--n-shots {n_shots} out of range 0..{len(shots)} for pair ({a},{b}).")
            shots = shots[:n_shots]
        shot_sids = {s["subject_id"] for s in shots}
        for target_fold, outer_fold in ((a, b), (b, a)):
            for t in by_fold[target_fold]:
                if t["subject_id"] in shot_sids:
                    raise AssertionError("Nested-pair target is among its own shots.")
                if any(folds[s["subject_id"]]["fold"] in (target_fold, outer_fold) for s in shots):
                    raise AssertionError("Nested-pair shots leaked target or outer test fold.")
                tasks.append({
                    "target": t,
                    "shots": shots,
                    "fold": target_fold,
                    "inner_fold": target_fold,
                    "outer_fold": outer_fold,
                    "pair": f"{a}_{b}",
                    "pair_idx": pair_idx,
                    "task_key": f"{t['subject_id']}__out{outer_fold}",
                })
    return tasks


def build_tasks(dataset: str, subjects: dict[str, dict], shot_seed: int, prompt: str = "v3_advisor",
                targets_split: str = "test", n_shots: int | None = None) -> list[dict]:
    """One task per target: its shots (fixed global order) and nothing of the target among them."""
    if prompt in PHQ8_PROMPTS:
        if dataset == "turkish":  # zero-shot, so every participant is a target
            return [{"target": t, "shots": []} for t in sorted(subjects.values(), key=lambda s: s["subject_id"])]
        if dataset != "daic":
            raise ValueError("zeroshot_phq8 / zeroshot_phq8_yesno are DAIC or Turkish only (PHQ-8).")
        splits = (DAIC_EVAL_SPLIT,) if targets_split == "test" else DAIC_SHOT_SPLITS
        targets = sorted((s for s in subjects.values() if s["split"] in splits), key=lambda s: int(s["subject_id"]))
        return [{"target": t, "shots": []} for t in targets]
    if prompt in RUBRIC_PROMPTS:
        if prompt in KIMI_PROMPTS and dataset != "daic":
            raise ValueError("rubric_kimi on Turkish needs --protocol folds (one rubric per CV fold).")
        if prompt not in ("rubric_v1",) + KIMI_PROMPTS and dataset != "daic":
            raise ValueError("OZY-183 rubrics are DAIC only.")
        if dataset == "daic":
            splits = (DAIC_EVAL_SPLIT,) if targets_split == "test" else DAIC_SHOT_SPLITS
            targets = sorted((s for s in subjects.values() if s["split"] in splits),
                             key=lambda s: int(s["subject_id"]))
        else:
            if targets_split != "test":
                raise ValueError("--targets traindev is DAIC only.")
            targets = sorted(subjects.values(), key=lambda s: s["subject_id"])
        return [{"target": t, "shots": []} for t in targets]
    if prompt in MANYSHOT_VARIANT and dataset != "daic":
        raise ValueError("OZY-183 variants are DAIC only.")
    if targets_split != "test":
        raise ValueError("--targets traindev needs the zero-shot prompt: train+dev are the many-shot examples.")
    if dataset == "daic":
        shots = sorted((s for s in subjects.values() if s["split"] in DAIC_SHOT_SPLITS),
                       key=lambda s: s["subject_id"])
        random.Random(shot_seed).shuffle(shots)
        if prompt in MANYSHOT_VARIANT:  # same shuffled order as v3_advisor, then the variant's selection
            shots = ozy183.select_shots(shots, MANYSHOT_VARIANT[prompt])
        if n_shots is not None:  # shot-count curve: the first n of the same fixed order (nested sets)
            if not 0 <= n_shots <= len(shots):
                raise ValueError(f"--n-shots must be in 0..{len(shots)}.")
            shots = shots[:n_shots]
        targets = sorted((s for s in subjects.values() if s["split"] == DAIC_EVAL_SPLIT),
                         key=lambda s: int(s["subject_id"]))
        tasks = [{"target": t, "shots": shots} for t in targets]
    else:
        order = sorted(subjects.values(), key=lambda s: s["subject_id"])
        random.Random(shot_seed).shuffle(order)
        targets = sorted(subjects.values(), key=lambda s: s["subject_id"])
        tasks = [{"target": t, "shots": [s for s in order if s["subject_id"] != t["subject_id"]]}
                 for t in targets]
        if n_shots is not None:  # LOPO shot-count curve: first n of the same fixed order, target removed
            if not 0 <= n_shots <= len(order) - 1:
                raise ValueError(f"--n-shots must be in 0..{len(order) - 1}.")
            for task in tasks:
                task["shots"] = task["shots"][:n_shots]
    for task in tasks:
        ids = {s["subject_id"] for s in task["shots"]}
        if task["target"]["subject_id"] in ids:
            raise AssertionError("The target is among its own shots.")
        if dataset == "daic" and ids & {t["subject_id"] for t in targets}:
            raise AssertionError("A DAIC test subject is among the shots.")
    return tasks


# --------------------------------------------------------------------------- prompts


class Renderer:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def render(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                            tokenize=False)
        if not text.endswith(CLOSED_THINK):
            raise ValueError("Generation prompt does not end with the closed thinking block.")
        return text

    def split(self, text: str, verify: bool) -> tuple[list[int], list[int]]:
        cut = text.rfind(USER_TURN_MARK)
        if cut <= 0:
            raise ValueError("User turn not found.")
        prefix = self.tok(text[:cut], add_special_tokens=True)["input_ids"]
        suffix = self.tok(text[cut:], add_special_tokens=False)["input_ids"]
        if verify and self.tok(text, add_special_tokens=True)["input_ids"] != prefix + suffix:
            raise AssertionError("Prefix + suffix tokens differ from the full prompt tokens.")
        return prefix, suffix


def prompt_texts(dataset: str, task: dict, prompt: str = "v3_advisor") -> tuple[str, str]:
    if prompt == "zeroshot_phq8_total":
        return (prompt_phq8_yesno.phq8_total_system_prompt(dataset),
                claude_prompts.target_block(task["target"], zero_shot=True))
    if prompt in PHQ8_PROMPTS:
        return (prompt_phq8_yesno.phq8_system_prompt(dataset, prompt == "zeroshot_phq8_yesno"),
                claude_prompts.target_block(task["target"], zero_shot=True))
    if prompt == "manyshot_phq8":
        return (prompt_phq8_yesno.manyshot_phq8_system(dataset, shot_block(task["shots"])),
                target_block(task["target"], zero_shot=not task["shots"]))
    if prompt == "manyshot_phq8_total":
        return (prompt_phq8_yesno.manyshot_phq8_total_system(dataset, shot_block(task["shots"])),
                target_block(task["target"], zero_shot=not task["shots"]))
    if prompt in RUBRIC_PROMPTS:
        return (prompt_rubric.system_prompt(dataset, prompt, task.get("fold")),
                prompt_rubric.target_block(task["target"]))
    if prompt == "v3_decide":
        return (system_with_shots_decide(dataset, task["shots"]),
                target_block(task["target"], zero_shot=not task["shots"]))
    if prompt in REJECT_PROMPTS:
        return (system_with_shots_reject(dataset, task["shots"], prompt == "v3_reject_lf", prompt == "v3_reject_v2"),
                target_block(task["target"], zero_shot=not task["shots"]))
    return (system_with_shots(dataset, task["shots"], MANYSHOT_VARIANT.get(prompt)),
            target_block(task["target"], zero_shot=not task["shots"]))


def plan(dataset: str, tasks: list[dict], renderer: Renderer, prompt: str = "v3_advisor") -> list[dict]:
    """Token ids per task; DAIC tasks share one prefix (asserted)."""
    planned, prefix_cache = [], {}
    for k, task in enumerate(tasks):
        system, user = prompt_texts(dataset, task, prompt)
        text = renderer.render(system, user)
        key = sha256_text(system)
        if key not in prefix_cache:
            prefix_cache.clear()  # LOPO prefixes are used once; keep memory flat
            prefix, suffix = renderer.split(text, verify=True)
            prefix_cache[key] = prefix
        else:
            prefix = prefix_cache[key]
            cut = text.rfind(USER_TURN_MARK)
            suffix = renderer.tok(text[cut:], add_special_tokens=False)["input_ids"]
            if k < 3:
                full = renderer.tok(text, add_special_tokens=True)["input_ids"]
                if full != prefix + suffix:
                    raise AssertionError("Shared prefix does not tokenize as a prefix.")
        planned.append({**task, "system_sha256": key, "prefix_ids": prefix, "suffix_ids": suffix,
                        "prefix_sha256": sha256_ids(prefix)})
    folds = bool(planned) and ("fold" in planned[0] or "pair" in planned[0])
    one_prefix = len({p["prefix_sha256"] for p in planned}) == 1
    if (dataset == "daic" or prompt in RUBRIC_PROMPTS) and not folds and not one_prefix:
        raise AssertionError("DAIC tasks must share one prefix.")
    if planned and "pair" in planned[0]:
        per_pair = defaultdict(set)
        for p in planned:
            per_pair[p["pair"]].add(p["prefix_sha256"])
        if any(len(v) != 1 for v in per_pair.values()):
            raise AssertionError("Tasks of one nested pair must share one prefix.")
    elif planned and "fold" in planned[0]:
        per_fold = defaultdict(set)
        for p in planned:
            per_fold[p["fold"]].add(p["prefix_sha256"])
        if any(len(v) != 1 for v in per_fold.values()):
            raise AssertionError("Tasks of one fold must share one prefix.")
    return planned


# --------------------------------------------------------------------------- model


class QwenGenerator:
    """Chunked prefill + greedy decoding on the Qwen3.8 language model with a reusable prefix cache."""

    def __init__(self, model_dir: Path, chunk: int):
        import torch  # noqa: PLC0415
        from src.model.qwen38_lora import resolve_qwen38_model_class  # noqa: PLC0415

        self.torch = torch
        self.model = resolve_qwen38_model_class(model_dir).from_pretrained(
            str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto",
            local_files_only=True)
        self.model.eval()
        self.decoder = self.model.model.language_model
        self.head = self.model.lm_head
        self.device = self.decoder.embed_tokens.weight.device
        self.chunk = chunk

    def run(self, ids: list[int], cache):
        """Feed ids on top of cache; return (cache, hidden states of all fed positions)."""
        torch = self.torch
        hidden = []
        with torch.inference_mode():
            for start in range(0, len(ids), self.chunk):
                piece = torch.tensor([ids[start:start + self.chunk]], dtype=torch.long, device=self.device)
                out = self.decoder(input_ids=piece, past_key_values=cache, use_cache=True, return_dict=True)
                cache = out.past_key_values
                hidden.append(out.last_hidden_state[0])
        return cache, torch.cat(hidden, 0)

    def prefill(self, ids: list[int]):
        cache, _ = self.run(ids, None)
        return cache

    def copy(self, cache):
        return copy.deepcopy(cache)

    def peak_gb(self) -> list[float]:
        cuda = self.torch.cuda
        return [round(cuda.max_memory_allocated(i) / 2**30, 1) for i in range(cuda.device_count())]

    def logprobs(self, hidden):
        torch = self.torch
        with torch.inference_mode():
            logits = self.head(hidden.to(self.head.weight.device)).float()
            return torch.log_softmax(logits, dim=-1)

    def generate(self, cache, suffix: list[int], max_new: int, eos: set[int]) -> tuple[list[int], bool]:
        """Greedy decoding after suffix. Consumes cache (pass a copy)."""
        cache, h = self.run(suffix, cache)
        last = h[-1:]
        out: list[int] = []
        for _ in range(max_new):
            nxt = int(self.logprobs(last)[0].argmax().item())
            out.append(nxt)
            if nxt in eos:
                return out, True
            cache, h = self.run([nxt], cache)
            last = h[-1:]
        return out, False

    def candidate_scores(self, cache, context: list[int], candidates: list[list[int]]) -> list[float]:
        """Mean log-probability of each candidate after context. Consumes cache (pass a copy)."""
        cache, h = self.run(context, cache)
        last = h[-1:]
        scores = []
        for k, cand in enumerate(candidates):
            c = cache if k == len(candidates) - 1 else self.copy(cache)
            # Do not bind the returned cache: a live reference keeps this copy alive while the next candidate's
            # copy is made (one extra 250k-token cache at 3 candidates -> OOM on 2x H100).
            hc = self.run(cand, c)[1]
            states = self.torch.cat([last, hc[:-1]], 0)
            lp = self.logprobs(states)
            idx = self.torch.tensor(cand, dtype=self.torch.long, device=lp.device)
            scores.append(float(lp.gather(-1, idx[:, None]).mean().item()))
            del c
        return scores


def label_candidates(tok, answer_text: str, texts: tuple[str, ...] | None = None
                     ) -> tuple[str, list[list[int]]] | None:
    """Answer text up to the label value, and each label's tokens after it (None if not found).
    ``texts``: candidate label strings (default: Depressed, Non-depressed)."""
    matches = list(LABEL_VALUE_START.finditer(answer_text))
    if not matches:
        return None
    before = answer_text[:matches[-1].end()]
    base = tok(before, add_special_tokens=False)["input_ids"]
    cands = []
    for text in (texts or tuple(LABEL_TEXT[k] for k in ANSWER_ORDER)):
        full = tok(before + text, add_special_tokens=False)["input_ids"]
        if full[:len(base)] != base or len(full) == len(base):
            return None
        cands.append(full[len(base):])
    return before, cands


# --------------------------------------------------------------------------- metrics


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def _ranks(v) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _spearman(a, b) -> float:
    ra, rb = _ranks(list(a)), _ranks(list(b))
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else float("nan")


def _auroc(y: list[int], s: list[float]) -> float:
    pos = [v for v, t in zip(s, y) if t == 1]
    neg = [v for v, t in zip(s, y) if t == 0]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def fold_mean_metrics(records: list[dict]) -> dict:
    """configs/README.md CV rule: unweighted mean over folds of the per-fold strict metrics."""
    by_fold: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_fold[int(r["fold"])].append(r)
    per_fold = {k: metrics(v) for k, v in sorted(by_fold.items())}
    keys = ("macro_f1", "positive_f1", "uar")
    return {"n_folds": len(per_fold),
            **{f"fold_mean_{k}": round(sum(m[k] for m in per_fold.values()) / len(per_fold), 4) for k in keys},
            "per_fold": {str(k): {kk: m[kk] for kk in (*keys, "n_subjects", "invalid", "confusion")}
                         for k, m in per_fold.items()}}


def metrics(records: list[dict]) -> dict:
    """Pooled subject-level metrics (no sklearn: the MN5 inference venv may lack it)."""
    y = [r["label"] for r in records]
    pred = [r["pred"] if r["pred"] is not None else 1 - r["label"] for r in records]  # binary_strict
    tp = sum(t == 1 and p == 1 for t, p in zip(y, pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y, pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y, pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y, pred))
    rec_pos = tp / (tp + fn) if tp + fn else 0.0
    rec_neg = tn / (tn + fp) if tn + fp else 0.0
    out = {"n_subjects": len(y), "invalid": sum(r["pred"] is None for r in records),
           "macro_f1": round((_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2, 4),
           "positive_f1": round(_f1(tp, fp, fn), 4),
           "uar": round((rec_pos + rec_neg) / 2, 4),
           "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
           "predicted_positive": int(sum(pred)), "true_positive": int(sum(y))}
    margins = [r.get("label_margin") for r in records]
    if all(m is not None for m in margins) and len(set(y)) == 2:
        out["auroc_label_margin_secondary"] = round(_auroc(y, margins), 4)
    return out


def rubric_rule_metrics(records: list[dict]) -> dict:
    """Secondary rubric results: the rubric's decision rule applied in code, and the rule total as a score."""
    rule = metrics([{**r, "pred": r.get("rule_pred"), "label_margin": None} for r in records])
    rule["n_invalid_criteria"] = rule.pop("invalid")
    out = {"rule_label": rule,
           "rule_vs_generated_label_agree": sum(r.get("rule_pred") == r["pred"] for r in records),
           "model_total_matches_rule_total": sum(r.get("model_total") is not None
                                                 and r.get("model_total") == r.get("rule_total") for r in records)}
    y = [r["label"] for r in records]
    totals = [r.get("rule_total") for r in records]
    if all(t is not None for t in totals) and len(set(y)) == 2:
        out["auroc_rule_total"] = round(_auroc(y, totals), 4)
    return out


def confidence_metrics(records: list[dict]) -> dict:
    """Four-class view: stated confidence vs correctness and vs the PHQ-8 band (if PHQ-8 is known)."""
    out: dict[str, Any] = {"missing": sum(r.get("confidence") is None for r in records)}
    for c in ("confident", "not confident"):
        rs = [r for r in records if r.get("confidence") == c]
        out[c] = {"n": len(rs), "correct": sum(r["pred"] == r["label"] for r in rs)}
        if rs and all("phq8" in r or "bdi" in r for r in rs):
            out[c]["in_band"] = sum(not ozy183.subject_confident(r) for r in rs)
    return out


def reject_metrics(records: list[dict], dataset: str) -> dict:
    """C1 view. Top-level metrics count "Can't tell" as wrong (strict). Here: coverage, metrics on the decided
    subjects, the forced decision (higher summed log-prob of Depressed vs Non-depressed) at full coverage, and how
    many abstentions fall in the cut-off band (PHQ-8 8-12 / BDI-II 15-19)."""
    abst = [r for r in records if r.get("abstained")]
    decided = [r for r in records if not r.get("abstained")]
    out: dict[str, Any] = {"n_abstained": len(abst), "coverage": round(len(decided) / len(records), 4)}
    if decided and len({r["label"] for r in decided}) == 2:
        out["decided"] = {k: v for k, v in metrics([{**r, "label_margin": None} for r in decided]).items()}
    forced = []
    for r in records:
        s = r.get("label_logprob_sum") or {}
        if r.get("abstained") and LABEL_TEXT[1] in s and LABEL_TEXT[0] in s:
            forced.append({**r, "pred": int(s[LABEL_TEXT[1]] > s[LABEL_TEXT[0]]), "label_margin": None})
        else:
            forced.append({**r, "label_margin": None})
    out["forced_full_coverage"] = metrics(forced)
    if all("phq8" in r or "bdi" in r for r in records):
        band = ozy183.BANDS.get(dataset, ozy183.BAND)
        in_band = [r for r in records if not ozy183.subject_confident(r)]
        out["band"] = {"range": list(band), "n_in_band": len(in_band),
                       "abstained_in_band": sum(bool(r.get("abstained")) for r in in_band),
                       "abstained_out_of_band": sum(bool(r.get("abstained")) for r in records
                                                    if ozy183.subject_confident(r))}
    return out


# --------------------------------------------------------------------------- main


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--protocol", choices=("default", "folds", "traindev-folds", "nested-pairs"), default="default",
                   help="default: DAIC official test / Turkish LOPO. folds: LoRA outer folds from --folds-csv "
                        "(required for androids, cmdc, d3tec). traindev-folds: DAIC 5-fold CV strictly inside "
                        "official train+dev (n=142, test47 excluded). nested-pairs: Turkish 10-pair 3-fold nested CV.")
    p.add_argument("--folds-csv", type=Path, help="fold_assignments.csv (sha256 checked).")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--allow-other-manifest", action="store_true",
                   help="Tests only: skip the reference manifest hash check (never reportable).")
    p.add_argument("--shot-seed", type=int, default=0)
    p.add_argument("--prompt", choices=PROMPTS, default="v3_advisor")
    p.add_argument("--n-shots", type=int, default=None,
                   help="v3_advisor (and v3_fourclass N>0 for DAIC CV): use the first N shots of the fixed order (0 = zero-shot twin prompt). "
                        "DAIC: same N shots for every test subject (default all 142). Turkish LOPO: the first N of "
                        "the fixed order with the target removed (default all 119).")
    p.add_argument("--targets", choices=("test", "traindev"), default="test",
                   help="traindev: score the 142 official train+dev subjects (zeroshot_phq8 only, for calibration).")
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--prefill-chunk", type=int, default=8192)
    p.add_argument("--limit", type=int, help="Smoke: only the first N targets.")
    p.add_argument("--shard", help="i/n: run only targets with index %% n == i, writing responses.shard<i>of<n>.jsonl "
                                   "(parallel jobs never share a file; metrics read every responses*.jsonl).")
    p.add_argument("--check-uncached", type=int, default=0,
                   help="For the first N targets also decode from a fresh full-prompt prefill and compare.")
    p.add_argument("--check-determinism", type=int, default=0,
                   help="For the first N targets decode twice from the prefix cache and compare.")
    p.add_argument("--no-label-scores", action="store_true")
    p.add_argument("--phq-dir", type=Path, default=ozy183.DEFAULT_PHQ_DIR,
                   help="Official AVEC2017 split csv files (PHQ-8 scores); OZY-183 prompts only.")
    p.add_argument("--time-budget-min", type=float, default=0,
                   help="Stop cleanly (before starting a target) when elapsed time since start plus 1.15x the "
                        "slowest target so far would pass this many minutes; rerun with the same --out-dir to "
                        "resume. For short Slurm limits (acc_debug: 2h). 0 = no budget.")
    p.add_argument("--plan-only", action="store_true", help="Build prompts, count tokens; no model.")
    p.add_argument("--metrics-only", action="store_true")
    return p.parse_args(argv)


def parse_shard(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    i, n = (int(x) for x in text.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"Bad --shard {text!r}.")
    return i, n


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=PROJECT_ROOT).stdout.strip()
    except OSError:
        return ""


_clock = time.monotonic  # module attribute so tests can fake the clock


def main(argv=None, generator_factory=None) -> None:
    started = _clock()
    args = parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    shard = parse_shard(args.shard)
    resp_path = out / (f"responses.shard{shard[0]}of{shard[1]}.jsonl" if shard else "responses.jsonl")

    manifest_sha = sha256_file(args.manifest)
    if manifest_sha != REFERENCE_MANIFEST_SHA256[args.dataset] and not args.allow_other_manifest:
        raise SystemExit(f"Manifest sha256 {manifest_sha[:12]} is not the {args.dataset} reference "
                         f"({REFERENCE_MANIFEST_SHA256[args.dataset][:12]}).")
    subjects = load_subjects(args.dataset, args.manifest)
    fourclass_cv_cap = (args.prompt == "v3_fourclass" and args.protocol == "folds" and args.dataset == "daic"
                        and args.n_shots is not None and args.n_shots > 0)
    if args.n_shots is not None and args.prompt not in ("v3_advisor", "v3_decide") + REJECT_PROMPTS and not fourclass_cv_cap:
        raise SystemExit("--n-shots needs --prompt v3_advisor or v3_reject (or v3_fourclass with N>0 for DAIC CV).")
    folds_protocol = args.protocol in ("folds", "traindev-folds", "nested-pairs")
    nested_pairs_protocol = args.protocol == "nested-pairs"
    traindev_folds_protocol = args.protocol == "traindev-folds"
    if args.dataset in HARMONIZED_NAME and args.protocol != "folds":
        raise SystemExit(f"--dataset {args.dataset} needs --protocol folds.")
    if args.prompt in REJECT_PROMPTS:  # scores only for the band analysis; never shown in the prompt
        if args.dataset == "turkish":
            ozy183.attach_bdi(subjects)
        elif args.dataset == "daic":
            ozy183.attach_phq(subjects, args.phq_dir)
    if args.prompt in MANYSHOT_VARIANT or args.prompt in ("rubric_v2_fourclass", "rubric_v2_exclude"):
        if args.dataset == "turkish":
            if args.prompt != "v3_fourclass":
                raise SystemExit("Turkish: only v3_fourclass of the OZY-183 prompts.")
            ozy183.attach_bdi(subjects)
        else:
            ozy183.attach_phq(subjects, args.phq_dir)
    if traindev_folds_protocol:
        if args.dataset != "daic" or args.prompt not in ("manyshot_phq8", "manyshot_phq8_total"):
            raise SystemExit("--protocol traindev-folds is DAIC manyshot_phq8 / manyshot_phq8_total only.")
        if not args.folds_csv:
            raise SystemExit("--protocol traindev-folds needs --folds-csv.")
        folds_sha = sha256_file(args.folds_csv)
        if folds_sha != DAIC_TRAINDEV142_FOLDS_SHA256 and not args.allow_other_manifest:
            raise SystemExit(f"Fold file sha256 {folds_sha[:12]} is not the traindev142 reference "
                             f"({DAIC_TRAINDEV142_FOLDS_SHA256[:12]}).")
        td_subjects = {sid: s for sid, s in subjects.items() if s["split"] in DAIC_SHOT_SPLITS}
        tasks = build_fold_tasks(td_subjects, load_folds(args.folds_csv, args.dataset, td_subjects),
                                 args.shot_seed, args.n_shots)
    elif nested_pairs_protocol:
        if args.dataset != "turkish" or args.prompt not in ("manyshot_phq8", "manyshot_phq8_total"):
            raise SystemExit("--protocol nested-pairs is Turkish manyshot_phq8 / manyshot_phq8_total only.")
        if not args.folds_csv:
            raise SystemExit("--protocol nested-pairs needs --folds-csv.")
        folds_sha = sha256_file(args.folds_csv)
        if folds_sha != REFERENCE_FOLDS_SHA256 and not args.allow_other_manifest:
            raise SystemExit(f"Fold file sha256 {folds_sha[:12]} is not the reference ({REFERENCE_FOLDS_SHA256[:12]}).")
        tasks = build_nested_pair_tasks(subjects, load_folds(args.folds_csv, args.dataset, subjects),
                                        args.shot_seed, args.n_shots)
    elif folds_protocol:
        allowed = (("v3_advisor", "v3_decide", "v3_fourclass", "manyshot_phq8", "manyshot_phq8_total")
                   + KIMI_PROMPTS + REJECT_PROMPTS
                   if args.dataset in ("daic", "turkish") else ("v3_advisor",))
        if args.prompt not in allowed or args.targets != "test":
            raise SystemExit("--protocol folds: v3_advisor (all datasets), v3_fourclass (DAIC CV, Turkish), "
                             "v3_reject, rubric_kimi or manyshot_phq8 (DAIC CV, Turkish) only.")
        if not args.folds_csv:
            raise SystemExit("--protocol folds needs --folds-csv.")
        folds_sha = sha256_file(args.folds_csv)
        ref_folds = DAIC_CV5_FOLDS_SHA256 if args.dataset == "daic" else REFERENCE_FOLDS_SHA256
        if folds_sha != ref_folds and not args.allow_other_manifest:
            raise SystemExit(f"Fold file sha256 {folds_sha[:12]} is not the reference ({ref_folds[:12]}).")
        tasks = build_fold_tasks(subjects, load_folds(args.folds_csv, args.dataset, subjects), args.shot_seed,
                                 0 if args.prompt in KIMI_PROMPTS else args.n_shots)
    else:
        tasks = build_tasks(args.dataset, subjects, args.shot_seed, args.prompt, args.targets, args.n_shots)
    fold_name = ("DAIC 5-fold CV inside official train+dev 142 (daic_traindev142_cv5_seed100_folds.csv)"
                 if traindev_folds_protocol else
                 "Turkish nested 10-pair 3-fold CV (fold_assignments.csv)"
                 if nested_pairs_protocol else
                 "DAIC 5-fold CV over all 189 (daic_cv5_seed100_folds.csv)" if args.dataset == "daic"
                 else "LoRA outer folds (fold_assignments.csv)")
    ms_phq8 = args.prompt in ("manyshot_phq8", "manyshot_phq8_total")
    phq8_total_only = args.prompt in PHQ8_TOTAL_PROMPTS
    zs_phq8 = args.prompt in PHQ8_PROMPTS or ms_phq8  # PHQ-8 score parsing and metrics
    yesno = args.prompt == "zeroshot_phq8_yesno"
    zs_v3 = args.n_shots == 0
    rubric = args.prompt in RUBRIC_PROMPTS
    fourclass = args.prompt in FOURCLASS_PROMPTS
    reject = args.prompt in REJECT_PROMPTS
    sys_text = (system_prompt_decide(args.dataset, 0 if args.n_shots == 0 else 1) if args.prompt == "v3_decide" else
                system_prompt_reject(args.dataset, 0 if zs_v3 else 1, args.prompt == "v3_reject_lf", args.prompt == "v3_reject_v2") if reject else
                prompt_phq8_yesno.manyshot_phq8_total_system(args.dataset, "<examples>") if args.prompt == "manyshot_phq8_total" else
                prompt_phq8_yesno.manyshot_phq8_system(args.dataset, "<examples>") if args.prompt == "manyshot_phq8" else
                prompt_phq8_yesno.phq8_total_system_prompt(args.dataset) if args.prompt == "zeroshot_phq8_total" else
                prompt_phq8_yesno.phq8_system_prompt(args.dataset, yesno) if zs_phq8 else
                prompt_rubric.system_prompt(args.dataset, args.prompt, tasks[0].get("fold")) if rubric else
                system_prompt_zeroshot(args.dataset) if zs_v3 else
                system_prompt(args.dataset, MANYSHOT_VARIANT.get(args.prompt)))
    if args.limit:
        tasks = tasks[:args.limit]

    done: dict[str, dict] = {}
    for path in sorted(out.glob("responses*.jsonl")):
        lines = path.read_text().splitlines()
        for n, line in enumerate(lines):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                if n == len(lines) - 1 and path != resp_path:
                    continue  # another shard is writing its last line right now
                raise
            tkey = r.get("task_key", r["subject_id"])
            if tkey in done:
                raise ValueError(f"{tkey} answered twice (second in {path.name}).")
            done[tkey] = r

    if not args.metrics_only:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        renderer = Renderer(tok)
        planned = plan(args.dataset, tasks, renderer, args.prompt)
        prompt_tokens = [len(p["prefix_ids"]) + len(p["suffix_ids"]) for p in planned]
        info = {
            "experiment": ("" if args.prompt != "rubric_kimi_yesno" else "Yes/No rubric: ") + (
                           ("Qwen3.8-27B with the Kimi K3.1 rubric of the target's CV fold (no examples)"
                            if folds_protocol else
                            "Qwen3.8-27B with the Kimi K3.1 rubric from DAIC train+dev (no examples)")
                           if args.prompt in KIMI_PROMPTS else
                           "Qwen3.8-27B with the Opus rubric (no examples)" if rubric else
                           "Qwen3.8-27B many-shot direct PHQ-8 total score 0-24 (label = total >= 10)"
                           if args.prompt == "manyshot_phq8_total" else
                           "Qwen3.8-27B zero-shot direct PHQ-8 total score 0-24 (label = total >= 10)"
                           if args.prompt == "zeroshot_phq8_total" else
                           "Qwen3.8-27B many-shot PHQ-8 item scores 0-3 (label = sum >= 10)" if ms_phq8 else
                           "Qwen3.8-27B v3 prompt, decide only (no explanation)" if args.prompt == "v3_decide" else
                           "Qwen3.8-27B many-shot with generated explanation (advisor prompt)"),
            "dataset": args.dataset,
            "protocol": (((f"{fold_name}: target in fold k after all fold-k train subjects (fixed global order)"
                           if folds_protocol else
                           "official train+dev shots (fixed order), official test targets" if args.dataset == "daic"
                           else "LOPO: each participant classified after the other 119")
                          + ("; examples with binary labels, answer = direct PHQ-8 total 0-24, label = total >= 10"
                             if phq8_total_only else
                             "; examples with binary labels, answer = PHQ-8 item scores 0-3, label = sum >= 10"))
                         if ms_phq8 else
                         "zero-shot direct PHQ-8 total 0-24 (label = total >= 10), "
                         + (f"official {args.targets} subjects" if args.dataset == "daic" else "all participants")
                         if phq8_total_only else
                         f"zero-shot PHQ-8 items Yes/No (label = Yes count >= {prompt_phq8_yesno.YES_THRESHOLD}), "
                         + (f"official {args.targets} subjects" if args.dataset == "daic" else "all participants")
                         if yesno else
                         "zero-shot PHQ-8 item scores (label = sum >= 10), "
                         + (f"official {args.targets} subjects" if args.dataset == "daic" else "all participants")
                         if zs_phq8 else
                         ((f"{fold_name}: Kimi K3.1 rubric written from the other folds' zero-shot explanations + one "
                           "transcript, no examples") if folds_protocol else
                          f"Kimi K3.1 rubric written from the 142 DAIC train+dev zero-shot explanations + one "
                          f"transcript, no examples; official {args.targets} subjects")
                         if args.prompt in KIMI_PROMPTS else
                         f"{args.prompt} (Opus rubric from DAIC train+dev) + one transcript, no examples; "
                         + (f"official {args.targets} subjects" if args.dataset == "daic" else "all participants")
                         if rubric else
                         ("official train+dev shots (fixed order), official test targets" if args.n_shots is None
                          else f"first {args.n_shots} official train+dev shots (fixed order), official test targets")
                         if args.dataset == "daic" and not folds_protocol
                         else (f"{fold_name}: target in fold k after "
                               f"{'all' if args.n_shots is None else f'the first {args.n_shots} of the'} fold-k train "
                               "subjects (fixed global order)") if folds_protocol
                         else ("LOPO: each participant classified after the other 119" if args.n_shots is None
                               else f"LOPO: each participant classified after the first {args.n_shots} of the other "
                                    "119 (fixed order, target removed)")),
            "prompt_version": args.prompt if (ms_phq8 or phq8_total_only) else ((("zeroshot_phq8_yesno" if yesno else "claude_zeroshot_v4")
                                if args.dataset == "daic" else args.prompt + "_turkish") if zs_phq8 else args.prompt if rubric
                               else (args.prompt + "_zeroshot" if zs_v3 else args.prompt) if reject
                               else f"{PROMPT_VERSION}_zeroshot" if zs_v3
                               else PROMPT_VERSION if args.prompt == "v3_advisor" else args.prompt),
            "system_prompt": sys_text, "n_shots_arg": args.n_shots,
            "shot_label_counts": {LABEL_TEXT[k]: sum(s["label"] == k for s in tasks[0]["shots"]) for k in (1, 0)},
            "system_prompt_sha256": sha256_text(sys_text), "targets": args.targets,
            "manifest": str(args.manifest.resolve()), "manifest_sha256": manifest_sha,
            "manifest_is_reference": manifest_sha == REFERENCE_MANIFEST_SHA256[args.dataset],
            "model_dir": str(args.model_dir), "shot_seed": args.shot_seed, "protocol_arg": args.protocol,
            "folds_csv": str(args.folds_csv.resolve()) if args.folds_csv else None,
            "folds_sha256": sha256_file(args.folds_csv) if args.folds_csv else None,
            "decoding": {"greedy": True, "enable_thinking": False, "max_new_tokens": args.max_new_tokens},
            "prefill_chunk": args.prefill_chunk, "n_subjects": len(subjects), "n_targets": len(planned),
            "n_shots": {"min": min(len(p["shots"]) for p in planned),
                        "max": max(len(p["shots"]) for p in planned)},
            "label_counts": {LABEL_TEXT[k]: sum(s["label"] == k for s in subjects.values()) for k in (1, 0)},
            "transcript_chars": {"max": max(len(s["text"]) for s in subjects.values()),
                                 "n_exactly_4000": sum(len(s["text"]) == 4000 for s in subjects.values())},
            "prompt_tokens": {"min": min(prompt_tokens), "max": max(prompt_tokens)},
            "prefix_sha256_unique": len({p["prefix_sha256"] for p in planned}),
            "git_commit": git_commit(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": {"python": platform.python_version()},
        }
        if rubric:
            info["rubric_sha256"] = (prompt_rubric.KIMI_RUBRICS if args.prompt == "rubric_kimi"
                                     else prompt_rubric.KIMI_YESNO_RUBRICS if args.prompt == "rubric_kimi_yesno"
                                     else prompt_rubric.KIMI_TX_RUBRICS if args.prompt == "rubric_kimi_tx"
                                     else prompt_rubric.RUBRICS[args.prompt][1])
        if args.prompt in MANYSHOT_VARIANT or args.prompt in ("rubric_v2_fourclass", "rubric_v2_exclude"):
            info["ozy183"] = {"band_not_confident": list(ozy183.BANDS.get(args.dataset, ozy183.BAND)),
                              "band_scale": "BDI-II" if args.dataset == "turkish" else "PHQ-8",
                              "phq_dir": None if args.dataset == "turkish" else str(args.phq_dir),
                              "example_class_counts": ozy183.shot_counts(planned[0]["shots"])
                              if planned[0]["shots"] and not folds_protocol else None}
        if args.dataset == "daic" and (ms_phq8 or not zs_phq8) and not rubric and not folds_protocol:  # CV: per record
            info["example_subjects"] = [s["subject_id"] for s in planned[0]["shots"]]
        print("PLAN", json.dumps({k: v for k, v in info.items() if k not in ("system_prompt", "example_subjects")}),
              flush=True)
        info_name = "plan.json" if args.plan_only else (f"run_info.shard{shard[0]}of{shard[1]}.json" if shard else "run_info.json")
        info["shard"] = args.shard
        (out / info_name).write_text(json.dumps(info, indent=1))
        if args.plan_only:
            return

        import transformers  # noqa: PLC0415

        info["versions"]["transformers"] = transformers.__version__
        (out / info_name).write_text(json.dumps(info, indent=1))
        gen = (generator_factory or QwenGenerator)(args.model_dir, args.prefill_chunk)
        eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)}
        checks = []
        prefix_key, prefix_cache = None, None
        slowest = None
        for k, p in enumerate(planned):
            sid = p["target"]["subject_id"]
            tkey = p.get("task_key", sid)
            shard_idx = p["pair_idx"] if nested_pairs_protocol else k
            if tkey in done or (shard and shard_idx % shard[1] != shard[0]):
                continue
            if args.time_budget_min and slowest is not None and \
                    _clock() - started + 1.15 * slowest > args.time_budget_min * 60:
                print(f"TIME BUDGET: stopping before {sid} ({(_clock() - started) / 60:.1f} of "
                      f"{args.time_budget_min} min used, slowest target {slowest / 60:.1f} min); "
                      f"rerun with the same --out-dir to resume.", flush=True)
                break
            t_start = _clock()
            t0 = time.time()
            if p["prefix_sha256"] != prefix_key:
                prefix_cache = None
                prefix_cache = gen.prefill(p["prefix_ids"])
                prefix_key = p["prefix_sha256"]
            t_prefix = time.time() - t0
            gen_ids, finished = gen.generate(gen.copy(prefix_cache), p["suffix_ids"], args.max_new_tokens, eos)
            t_gen = time.time() - t0 - t_prefix
            answer = tok.decode([i for i in gen_ids if i not in eos], skip_special_tokens=False)
            items = None
            direct_total = None
            crit, model_total = None, None
            if yesno:
                pred, explanation, items = prompt_phq8_yesno.parse_yesno_answer(answer)
            elif phq8_total_only:
                pred, explanation, direct_total = prompt_phq8_yesno.parse_total_answer(answer)
            elif zs_phq8:
                pred, explanation, items = claude_prompts.parse_items_answer(answer)
            elif rubric:
                pred, explanation, crit, model_total = prompt_rubric.parse_answer(answer)
            elif reject:
                pred, explanation, abstained = parse_answer_reject(answer)
            else:
                pred, explanation = parse_answer(answer)
            margin, scores, sums = None, None, None
            if not args.no_label_scores and (pred is not None or (reject and abstained)) and not zs_phq8:
                texts = tuple(LABEL_TEXT[c] for c in ANSWER_ORDER) + ((REJECT_TEXT,) if reject else ())
                lc = label_candidates(tok, answer, texts)
                if lc is not None:
                    before_ids = tok(lc[0], add_special_tokens=False)["input_ids"]
                    sc = gen.candidate_scores(gen.copy(prefix_cache), p["suffix_ids"] + before_ids, lc[1])
                    scores = dict(zip(texts, sc))
                    # summed sequence log-prob (mean x n_tokens): the mean margin is biased by label length
                    sums = {t: s * len(c) for t, s, c in zip(texts, sc, lc[1])}
                    margin = sc[0] - sc[1]
            check = {}
            if k < args.check_determinism:
                again, _ = gen.generate(gen.copy(prefix_cache), p["suffix_ids"], args.max_new_tokens, eos)
                check["determinism_identical"] = again == gen_ids
            if k < args.check_uncached:
                fresh = gen.prefill(p["prefix_ids"])
                ref, _ = gen.generate(fresh, p["suffix_ids"], args.max_new_tokens, eos)
                del fresh
                same = next((j for j, (a, b) in enumerate(zip(ref, gen_ids)) if a != b), None)
                check["uncached_identical"] = ref == gen_ids
                check["uncached_first_divergence"] = same
            if check:
                checks.append({"subject_id": sid, **check})
                print("CHECK", json.dumps(checks[-1]), flush=True)
            shot_ids = [s["subject_id"] for s in p["shots"]]
            cites = [] if zs_phq8 or rubric else cited_examples(explanation)
            rec = {"subject_id": sid, "label": p["target"]["label"], "score": p["target"]["score"],
                   "pred": pred, "pred_text": LABEL_TEXT.get(pred, "INVALID"), "explanation": explanation,
                   "raw_answer": answer, "finished": finished, "n_generated_tokens": len(gen_ids),
                   "label_logprob": scores, "label_margin": margin, "label_logprob_sum": sums,
                   "cited_examples": [{"number": n, "subject_id": shot_ids[n - 1] if 0 < n <= len(shot_ids) else None,
                                       "label": (LABEL_TEXT[p["shots"][n - 1]["label"]]
                                                 if 0 < n <= len(shot_ids) else None)} for n in cites],
                   "prompt_tokens": len(p["prefix_ids"]) + len(p["suffix_ids"]),
                   "prefix_sha256": p["prefix_sha256"], "suffix_sha256": sha256_ids(p["suffix_ids"]),
                   "seconds": {"prefix": round(t_prefix, 1), "generate": round(t_gen, 1),
                               "total": round(time.time() - t0, 1)}}
            if hasattr(gen, "peak_gb"):
                rec["peak_gpu_gb"] = gen.peak_gb()
            if phq8_total_only:
                rec["phq8_total"] = direct_total
            elif zs_phq8:
                rec["phq8_items"], rec["phq8_total"] = items, (sum(items) if items is not None else None)
            if rubric:
                rule_pred, rule_total = (prompt_rubric.rule_label(crit) if args.prompt == "rubric_v1"
                                         else (None, None))
                rec.update(criteria_scores=crit, model_total=model_total, rule_total=rule_total, rule_pred=rule_pred,
                           criteria_sum=prompt_rubric.criteria_sum(crit))
            if fourclass:
                rec["confidence"] = parse_confidence(answer)
            if reject:
                rec["abstained"] = abstained
                if abstained:
                    rec["pred_text"] = REJECT_TEXT
            if "phq8" in p["target"]:
                rec["phq8"] = p["target"]["phq8"]
            if "bdi" in p["target"]:
                rec["bdi"] = p["target"]["bdi"]
            if args.dataset != "daic" or "fold" in p:
                rec["example_subjects"] = shot_ids
            if "fold" in p:
                rec["fold"] = p["fold"]
            for extra_k in ("task_key", "inner_fold", "outer_fold", "pair"):
                if extra_k in p:
                    rec[extra_k] = p[extra_k]
            with resp_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done[tkey] = rec
            slowest = max(slowest or 0.0, _clock() - t_start)
            print(f"[{k + 1}/{len(planned)}] {sid}: gold={LABEL_TEXT[rec['label']]} pred={rec['pred_text']} "
                  f"tokens={rec['prompt_tokens']}+{len(gen_ids)} {rec['seconds']}", flush=True)
        if checks:
            with (out / (f"checks.shard{shard[0]}of{shard[1]}.jsonl" if shard else "checks.jsonl")).open("a") as f:
                for c in checks:
                    f.write(json.dumps(c) + "\n")

    targets = [t.get("task_key", t["target"]["subject_id"]) for t in tasks]
    records = [done[s] for s in targets if s in done]
    if records and not (shard and len(records) < len(targets)):
        m = {"dataset": args.dataset,
             "split": (fold_name if args.dataset == "daic" and folds_protocol
                       else f"official_{args.targets}" if args.dataset == "daic" else
                       "LoRA outer folds (fold_assignments.csv)" if folds_protocol else "LOPO, all participants"),
             "aggregation": ("headline = fold mean of per-fold strict metrics; top-level = pooled (secondary)"
                             if folds_protocol else
                             "pooled subject-level, one generated answer per subject (INVALID = wrong)"),
             **metrics(records), "complete": len(records) == len(targets),
             "unfinished_answers": sum(not r["finished"] for r in records)}
        if zs_phq8:  # threshold-free view of the item total (Yes count for yesno)
            tot = [r.get("phq8_total") for r in records]
            m["n_phq8_total_missing"] = sum(x is None for x in tot)
            if all(x is not None for x in tot) and len({r["label"] for r in records}) == 2:
                m["auroc_phq8_total"] = round(_auroc([r["label"] for r in records], tot), 4)
            pairs = [(r["phq8_total"], r.get("score") if r.get("score") is not None else r.get("phq8"))
                     for r in records if r.get("phq8_total") is not None]
            pairs = [p for p in pairs if p[1] is not None]
            if len(pairs) > 2:  # questionnaire score: BDI-II (Turkish) or PHQ-8 (DAIC, when attached)
                m["spearman_phq8_total_vs_score"] = round(_spearman(*zip(*pairs)), 4)
                m["n_spearman"] = len(pairs)
        if args.prompt == "rubric_v1":
            m["rubric_rule_secondary"] = rubric_rule_metrics(records)
        elif rubric:
            tot = [r.get("model_total") for r in records]
            m["n_model_total_missing"] = sum(x is None for x in tot)
            if all(x is not None for x in tot) and len({r["label"] for r in records}) == 2:
                m["auroc_model_total"] = round(_auroc([r["label"] for r in records], tot), 4)
            m["n_criteria_sum_missing"] = sum(r.get("criteria_sum") is None for r in records)
        if fourclass:
            m["ozy183_confidence"] = confidence_metrics(records)
        if reject:
            m["reject"] = reject_metrics(records, args.dataset)
        if folds_protocol:
            m.update(fold_mean_metrics(records))
        (out / "metrics.json").write_text(json.dumps(m, indent=1))
        print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
