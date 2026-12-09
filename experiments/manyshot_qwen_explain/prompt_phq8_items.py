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
