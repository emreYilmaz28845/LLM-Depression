"""PHQ-8 items answered Yes/No (Cenk Hoca, 2026-12-10: switch the 0-3 item scoring to Yes/No).

Twin of the zero-shot 0-3 item prompt (claude_zeroshot_v4, run as ``zeroshot_phq8``): same head, same eight items,
same "best estimate" rule; only the answer scale changes. Yes = bothered on more than half the days in the last two
weeks (PHQ-8 option 2 or 3). Label rule, fixed before any run: Depressed if at least 5 Yes. Five items at "more than
half the days" give a PHQ-8 total of at least 10 (the DAIC cut-off) and match the DSM-5 count of five symptoms.
The threshold is not tuned on model results; the threshold-free view is the AUROC of the Yes count.
"""
from __future__ import annotations

import json
import re

from experiments.manyshot_claude import run_claude_manyshot as claude_prompts
from experiments.manyshot_qwen_explain.prompt_v3 import DATASET_CONTEXT

YES_THRESHOLD = 5
SYSTEM_PROMPT_YESNO = claude_prompts._ZS_HEAD + (
    "Estimate how the participant would have answered each PHQ-8 item about the last two weeks, using what the "
    "transcript says. For each item answer \"Yes\" if the participant was bothered by it on more than half the days, "
    "otherwise \"No\". If the transcript has no direct evidence for an item, give your best estimate and say so in "
    "the explanation.\n\nItems:\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(claude_prompts.PHQ8_ITEMS, 1))
    + "\n\nAnswer with exactly one JSON object and nothing else:\n"
    '{"items": [<item 1 "Yes" or "No">, ..., <item 8 "Yes" or "No">], "explanation": "<3-6 sentences>"}\n'
    "The explanation must cite the transcript evidence behind the Yes answers."
)


def parse_yesno_answer(text: str) -> tuple[int | None, str, list[int] | None]:
    """Eight Yes/No items (as 1/0) from the last JSON object; label = Yes count >= 5. None = INVALID."""
    for m in reversed(list(re.finditer(r"\{.*?\}", text, flags=re.S))):
        try:
            obj = json.loads(re.sub(r",\s*\}$", "}", m.group(0)))
        except json.JSONDecodeError:
            continue
        items = obj.get("items") if isinstance(obj, dict) else None
        if isinstance(items, list) and len(items) == len(claude_prompts.PHQ8_ITEMS):
            vals = [{"yes": 1, "no": 0}.get(str(x).strip().lower()) for x in items]
            if None not in vals:
                return int(sum(vals) >= YES_THRESHOLD), str(obj.get("explanation", "")).strip(), vals
    return None, "", None


# Turkish (2026-12-12, user: the BDI-II has many items, so try the 8 PHQ-8 items on Turkish too). Same item text and
# answer format; only the head says what the Turkish transcripts and labels are (BDI-II >= 17). The label rules stay
# the PHQ-8 ones (sum >= 10 / Yes count >= 5), fixed before any run; the main Turkish view is threshold-free
# (AUROC of the item total against the BDI label, Spearman with the BDI-II score).
TURKISH_HEAD = ("You are assisting a research study on depression screening from interview transcripts. "
                + DATASET_CONTEXT["turkish"] + "\n\n")


def phq8_system_prompt(dataset: str, yesno: bool) -> str:
    daic = SYSTEM_PROMPT_YESNO if yesno else claude_prompts.SYSTEM_PROMPT_ZEROSHOT_V4
    if dataset == "daic":
        return daic
    if dataset == "turkish":
        assert daic.startswith(claude_prompts._ZS_HEAD)
        return TURKISH_HEAD + daic[len(claude_prompts._ZS_HEAD):]
    raise ValueError("PHQ-8 item prompts: DAIC or Turkish only.")


# Many-shot PHQ-8 0-3 (user 2026-12-13): the 0-3 item prompt above (DAIC: claude_zeroshot_v4 unchanged; Turkish:
# TURKISH_HEAD), then one paragraph on the examples, then the v3_advisor labelled-example block. The examples have
# binary labels only; the answer format and the label rule (item sum >= 10) are the zero-shot ones.
MANYSHOT_NOTE = ("Below are numbered labelled examples: transcripts of other participants of this study, each followed "
                 "by that participant's true label. Use them to see what the evidence for each label looks like in "
                 "these interviews, then score the final participant's PHQ-8 items in the format above.")


def manyshot_phq8_system(dataset: str, examples: str) -> str:
    return phq8_system_prompt(dataset, False) + "\n\n" + MANYSHOT_NOTE + "\n\n" + examples


# Direct PHQ-8 total score (2026-12-22): controlled ablation against item-by-item PHQ-8 scoring
# (zeroshot_phq8 / manyshot_phq8). Same head, same binary-labelled examples and order, same label rule
# (phq8_total >= 10 computed in code); only the 8-item breakdown is replaced by a single 0-24 integer total.
PHQ8_TOTAL_THRESHOLD = 10
SYSTEM_PROMPT_PHQ8_TOTAL = claude_prompts._ZS_HEAD + (
    "Estimate the participant's overall PHQ-8 total score (an integer from 0 to 24) about the last two weeks, "
    "using what the transcript says. Do not score the 8 items separately; give a single PHQ-8 total score directly. "
    "If the transcript has limited direct evidence for some symptoms, give your best overall estimate and say so in "
    "the explanation.\n\n"
    "Answer with exactly one JSON object and nothing else:\n"
    '{"phq8_total": <integer 0-24>, "explanation": "<3-6 sentences>"}\n'
    "The explanation must cite the transcript evidence behind the score."
)
MANYSHOT_TOTAL_NOTE = (
    "Below are numbered labelled examples: transcripts of other participants of this study, each followed "
    "by that participant's true label. Use them to see what the evidence for each label looks like in "
    "these interviews, then estimate the final participant's PHQ-8 total score in the format above."
)


def phq8_total_system_prompt(dataset: str) -> str:
    if dataset == "daic":
        return SYSTEM_PROMPT_PHQ8_TOTAL
    if dataset == "turkish":
        assert SYSTEM_PROMPT_PHQ8_TOTAL.startswith(claude_prompts._ZS_HEAD)
        return TURKISH_HEAD + SYSTEM_PROMPT_PHQ8_TOTAL[len(claude_prompts._ZS_HEAD):]
    raise ValueError("PHQ-8 total prompts: DAIC or Turkish only.")


def manyshot_phq8_total_system(dataset: str, examples: str) -> str:
    return phq8_total_system_prompt(dataset) + "\n\n" + MANYSHOT_TOTAL_NOTE + "\n\n" + examples


def parse_total_answer(text: str) -> tuple[int | None, str, int | None]:
    """Direct PHQ-8 total score (int 0..24) from the last JSON object; label = total >= 10. None = INVALID."""
    for m in reversed(list(re.finditer(r"\{.*?\}", text, flags=re.S))):
        try:
            obj = json.loads(re.sub(r",\s*\}$", "}", m.group(0)))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or "phq8_total" not in obj:
            continue
        raw = obj.get("phq8_total")
        val: int | None = None
        if isinstance(raw, int) and not isinstance(raw, bool):
            val = raw
        elif isinstance(raw, str) and re.fullmatch(r"\d+", raw.strip()):
            val = int(raw.strip())
        if val is not None and 0 <= val <= 24:
            return int(val >= PHQ8_TOTAL_THRESHOLD), str(obj.get("explanation", "")).strip(), val
    return None, "", None
