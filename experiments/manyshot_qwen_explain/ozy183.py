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
# Turkish (2026-12-08): BDI-II cut-off 17, same +-2 raw points as DAIC -> 15-19 (27/120 = 22%; DAIC 40/189 = 21%).
# Turkish subjects carry ``bdi`` (= the dataset score) instead of ``phq8``.
BANDS = {"daic": BAND, "turkish": (15, 19)}
SPLIT_FILES = ("train_split_Depression_AVEC2017 (1).csv", "dev_split_Depression_AVEC2017.csv",
               "full_test_split (1).csv")
DEFAULT_PHQ_DIR = Path("/gpfs/projects/etur92/ozu647717/AudioLLM/Datasets/DAIC-WOZ/minimal_zips")
LABEL_TEXT = {1: "Depressed", 0: "Non-depressed"}
CONFIDENCE_TEXT = {True: "confident", False: "not confident"}

FOURCLASS_NOTE = (
    "Each example label also says whether the case is confident or not confident. Not confident means the "
    "participant's PHQ-8 total is close to the cut-off (8 to 12), so the binary label could easily have gone "
    "the other way; confident means the score is clearly below or clearly above the cut-off.")
FOURCLASS_NOTE_TURKISH = FOURCLASS_NOTE.replace("PHQ-8 total", "BDI-II total").replace("(8 to 12)", "(15 to 19)")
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


def confident(score: float, dataset: str = "daic") -> bool:
    lo, hi = BANDS[dataset]
    return not (lo <= score <= hi)


def subject_confident(subject: dict) -> bool:
    """DAIC subjects carry ``phq8``, Turkish subjects ``bdi``."""
    if "bdi" in subject:
        return confident(subject["bdi"], "turkish")
    return confident(subject["phq8"], "daic")


def label_text(subject: dict, variant: str | None) -> str:
    base = LABEL_TEXT[subject["label"]]
    if variant == "fourclass":
        return f"{base} ({CONFIDENCE_TEXT[subject_confident(subject)]})"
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
        return [s for s in shots if subject_confident(s)]
    return list(shots)


def note(variant: str | None, dataset: str = "daic") -> str:
    if dataset == "turkish":
        if variant not in (None, "fourclass"):
            raise ValueError("Turkish: only the fourclass variant.")
        return FOURCLASS_NOTE_TURKISH if variant else ""
    return {"fourclass": FOURCLASS_NOTE, "exclude": EXCLUDE_NOTE}.get(variant, "")


def attach_bdi(subjects: dict[str, dict]) -> None:
    """Turkish: the dataset score is the BDI-II total."""
    for s in subjects.values():
        s["bdi"] = float(s["score"])


def shot_counts(shots: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in shots:
        key = f"{LABEL_TEXT[s['label']]} ({CONFIDENCE_TEXT[subject_confident(s)]})"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))
