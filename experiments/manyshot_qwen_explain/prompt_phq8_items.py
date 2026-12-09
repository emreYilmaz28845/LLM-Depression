"""PHQ-8 item scoring with a per-item justification (zero-shot, DAIC only).

User idea (2026-12-09): instead of a rubric induced from model explanations, give the model the PHQ-8
questionnaire itself, let it score every item from the transcript and justify each score with a quote.
The label is computed by code (sum >= 10), as in the Claude zero-shot v4 prompt (``zeroshot_phq8``),
whose head and item wording this prompt reuses unchanged. Only the answer format differs: v4 asks for
one free explanation; this asks for score + evidence quote + reason per item.
"""
from __future__ import annotations

import json
import re

from experiments.manyshot_claude.run_claude_manyshot import _ZS_HEAD, PHQ8_ITEMS

PROMPT_VERSION = "phq8_items_v1"
NO_EVIDENCE = "none"

SYSTEM_PROMPT = _ZS_HEAD + (
    "Fill in the PHQ-8 questionnaire for this participant. For each item, estimate how the participant would "
    "have answered it about the last two weeks, using what the transcript says. Score each item 0 = not at all, "
    "1 = several days, 2 = more than half the days, 3 = nearly every day.\n\nItems:\n"
    + "\n".join(f"{i}. {t}" for i, t in enumerate(PHQ8_ITEMS, 1)) + "\n\n"
    "For every item give the score, a short verbatim quote from the participant's transcript that supports it "
    f'("{NO_EVIDENCE}" if the transcript has no direct evidence for the item), and one sentence on why you gave '
    "this score. If there is no direct evidence, give your best estimate and say so in the reason.\n\n"
    "Answer with exactly one JSON object and nothing else:\n"
    '{"items": [{"item": 1, "score": <0-3>, "evidence": "<quote or none>", "reason": "<one sentence>"}, '
    '..., {"item": 8, ...}], "explanation": "<2-4 sentences: the overall picture behind the total score>"}'
)


def _last_json_object(text: str) -> dict | None:
    """Last decodable top-level JSON object in ``text`` (the answer nests objects, so no lazy regex)."""
    dec = json.JSONDecoder()
    found = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "items" in obj:
            found = obj
    return found


def parse_answer(text: str) -> tuple[int | None, str, list[dict] | None]:
    """(label, explanation, items) with items = [{item, score, evidence, reason}] x 8; None = INVALID."""
    obj = _last_json_object(text)
    if obj is None:
        return None, "", None
    items = obj.get("items")
    if not isinstance(items, list) or len(items) != len(PHQ8_ITEMS):
        return None, "", None
    out = []
    for k, it in enumerate(items, 1):
        if not isinstance(it, dict):
            return None, "", None
        s = it.get("score")
        if not (isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= 3):
            return None, "", None
        if it.get("item", k) != k:
            return None, "", None
        out.append({"item": k, "score": s, "evidence": str(it.get("evidence", "")).strip(),
                    "reason": str(it.get("reason", "")).strip()})
    return int(sum(i["score"] for i in out) >= 10), str(obj.get("explanation", "")).strip(), out


# --------------------------------------------------------------------------- many-shot (phq8_items_ms)
# User (2026-12-09): the many-shot examples carry each participant's own PHQ-8 item answers (AVEC 2017
# train/dev csv), so the model can learn from this dataset how transcripts map to item scores, and can cite
# examples with their scores. Instructions follow v3_advisor (dataset context, advisor sentence, numbered
# examples, same fixed shot order); the answer is the per-item format above.

MS_PROMPT_VERSION = "phq8_items_ms_v1"
ITEM_COLUMNS = ("PHQ8_NoInterest", "PHQ8_Depressed", "PHQ8_Sleep", "PHQ8_Tired", "PHQ8_Appetite",
                "PHQ8_Failure", "PHQ8_Concentrating", "PHQ8_Moving")
ITEM_SPLIT_FILES = ("train_split_Depression_AVEC2017 (1).csv", "dev_split_Depression_AVEC2017.csv")


def load_phq8_items(phq_dir) -> tuple[dict[str, list[int]], list[dict]]:
    """Real PHQ-8 item scores of the DAIC train+dev subjects (the official test csv has totals only).

    One empty cell may be filled from the total (user decision 2026-12-09: total minus the other seven);
    every fill is returned so the run records it. More than one empty cell, or a fill outside 0-3, fails.
    """
    import csv
    from pathlib import Path

    items: dict[str, list[int]] = {}
    filled: list[dict] = []
    for name in ITEM_SPLIT_FILES:
        with (Path(phq_dir) / name).open(newline="") as f:
            for row in csv.DictReader(f):
                sid = str(int(row["Participant_ID"]))
                total = int(row["PHQ8_Score"])
                vals = [row[c].strip() for c in ITEM_COLUMNS]
                empty = [k for k, v in enumerate(vals) if v == ""]
                if len(empty) > 1:
                    raise ValueError(f"Subject {sid}: {len(empty)} empty PHQ-8 items.")
                nums = [int(v) if v else 0 for v in vals]
                if empty:
                    k = empty[0]
                    nums[k] = total - sum(nums)
                    filled.append({"subject_id": sid, "item": k + 1, "value": nums[k]})
                if not all(0 <= x <= 3 for x in nums) or sum(nums) != total:
                    raise ValueError(f"Subject {sid}: item scores {nums} do not match total {total}.")
                items[sid] = nums
    return items, filled


def _ms_instructions(dataset_context: str, advisor_sentence: str) -> str:
    return (
        "You are assisting a research study on depression screening from interview transcripts. "
        + dataset_context + "\n\n"
        "You will first see numbered labelled examples: transcripts of other participants of this study, each "
        "followed by that participant's own PHQ-8 answers (item scores 0-3), the total and the label. Then fill in "
        "the PHQ-8 questionnaire for the final participant: for each item, estimate how the participant would "
        "have answered it about the last two weeks. Score each item 0 = not at all, 1 = several days, 2 = more "
        "than half the days, 3 = nearly every day.\n\nItems:\n"
        + "\n".join(f"{i}. {t}" for i, t in enumerate(PHQ8_ITEMS, 1)) + "\n\n"
        + advisor_sentence + "\n\n"
        "For every item give the score, a short verbatim quote from the final participant's transcript that "
        f'supports it ("{NO_EVIDENCE}" if the transcript has no direct evidence for the item), and one sentence '
        "on why you gave this score. If there is no direct evidence, give your best estimate and say so in the "
        "reason. You may refer to the labelled examples by their number.\n\n"
        "Answer with exactly one JSON object and nothing else:\n"
        '{"items": [{"item": 1, "score": <0-3>, "evidence": "<quote or none>", "reason": "<one sentence>"}, '
        '..., {"item": 8, ...}], "explanation": "<2-4 sentences: the overall picture behind the total score>"}'
    )


def ms_shot_block(shots: list[dict]) -> str:
    parts = ["LABELLED EXAMPLES"]
    for i, s in enumerate(shots, 1):
        it = s["phq8_items_true"]
        scores = ", ".join(f"{k}: {v}" for k, v in enumerate(it, 1))
        lab = "Depressed" if s["label"] == 1 else "Non-depressed"
        parts.append(f"### Example {i}\nTranscript:\n{s['text']}\n"
                     f"PHQ-8 item scores: {scores} (total {sum(it)})\nLabel: {lab}")
    return "\n\n".join(parts)


def ms_system(dataset_context: str, advisor_sentence: str, shots: list[dict]) -> str:
    if not shots:
        raise ValueError("phq8_items_ms needs examples; use phq8_items for zero-shot.")
    return _ms_instructions(dataset_context, advisor_sentence) + "\n\n" + ms_shot_block(shots)
