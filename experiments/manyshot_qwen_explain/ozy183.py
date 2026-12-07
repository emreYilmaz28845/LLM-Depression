"""OZY-183 example variants: confident / not-confident x depressed / non-depressed (DAIC only).

Cenk Hoca (2026-12-06): the many-shot examples treat every participant the same, but there are four classes;
participants near the PHQ-8 cut-off (10) are the not-confident ones. The user fixed the band on 2026-12-06:
PHQ-8 8-12 = not confident. Two variants of the labelled examples, used both for the Opus rubric induction
and for the Qwen many-shot prompt:

  fourclass  every example keeps its binary label and also says whether it is a confident or a
             not-confident case (the PHQ-8 score itself is never shown).
  exclude    not-confident examples (PHQ-8 8-12) are removed; the rest keep their binary label.

Binary labels stay the dataset labels (DAIC erratum: one train subject has PHQ-8 10 with label 0; it is in
the band, so it is "not confident" either way and is dropped by ``exclude``). PHQ-8 scores are read from the
official AVEC2017 split files; only train+dev examples are ever marked.
"""
from __future__ import annotations

import csv
from pathlib import Path

VARIANTS = ("fourclass", "exclude")
BAND = (8, 12)  # PHQ-8 total, inclusive: not confident
SPLIT_FILES = ("train_split_Depression_AVEC2017 (1).csv", "dev_split_Depression_AVEC2017.csv",
               "full_test_split (1).csv")
DEFAULT_PHQ_DIR = Path("/gpfs/projects/etur92/ozu647717/AudioLLM/Datasets/DAIC-WOZ/minimal_zips")
LABEL_TEXT = {1: "Depressed", 0: "Non-depressed"}
CONFIDENCE_TEXT = {True: "confident", False: "not confident"}

FOURCLASS_NOTE = (
    "Each example label also says whether the case is confident or not confident. Not confident means the "
    "participant's PHQ-8 total is close to the cut-off (8 to 12), so the binary label could easily have gone "
    "the other way; confident means the score is clearly below or clearly above the cut-off.")
EXCLUDE_NOTE = (
    "Only clear cases are shown as examples: participants whose PHQ-8 total is close to the cut-off (8 to 12) "
    "were left out, so every example is clearly Depressed or clearly Non-depressed.")


def load_phq8(phq_dir: Path) -> dict[str, int]:
    scores: dict[str, int] = {}
    for name in SPLIT_FILES:
        with (Path(phq_dir) / name).open(newline="") as f:
            for row in csv.DictReader(f):
                col = next(c for c in row if c.startswith("PHQ") and "Score" in c)
                scores[str(int(row["Participant_ID"]))] = int(row[col])
    return scores


def confident(score: int) -> bool:
    return not (BAND[0] <= score <= BAND[1])


def label_text(subject: dict, variant: str | None) -> str:
    base = LABEL_TEXT[subject["label"]]
    if variant == "fourclass":
        return f"{base} ({CONFIDENCE_TEXT[confident(subject['phq8'])]})"
    return base


def attach_phq(subjects: dict[str, dict], phq_dir: Path) -> None:
    """Add ``phq8`` to every subject (asserts every subject has a score)."""
    scores = load_phq8(phq_dir)
    missing = sorted(set(subjects) - set(scores))
    if missing:
        raise ValueError(f"No PHQ-8 score for {len(missing)} subjects, e.g. {missing[:3]}.")
    for sid, s in subjects.items():
        s["phq8"] = scores[sid]


def select_shots(shots: list[dict], variant: str | None) -> list[dict]:
    """Order is kept; ``exclude`` drops the not-confident examples."""
    if variant not in (None, *VARIANTS):
        raise ValueError(f"Unknown OZY-183 variant {variant!r}.")
    if variant == "exclude":
        return [s for s in shots if confident(s["phq8"])]
    return list(shots)


def note(variant: str | None) -> str:
    return {"fourclass": FOURCLASS_NOTE, "exclude": EXCLUDE_NOTE}.get(variant, "")


def shot_counts(shots: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in shots:
        key = f"{LABEL_TEXT[s['label']]} ({CONFIDENCE_TEXT[confident(s['phq8'])]})"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))
