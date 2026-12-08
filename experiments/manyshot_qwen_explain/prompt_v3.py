"""Advisor many-shot prompt (v3_advisor): numbered labelled examples, explanation before the label.

Cenk Hoca, 2026-11-23 (WhatsApp): the prompt says, as is, "Base your answer on the examples in the
prompt and explain your answer". The model is NOT required to name the 2-3 most similar examples
(he: "Benzeri bulmasi zor"), but examples stay numbered so it can cite them. DAIC and Turkish first;
Androids, CMDC and D3TEC added 2026-12-01. The dataset context sentences follow ``src/data/prompt_context.py`` (promptcontext_v1).

Shared by the Qwen3.8 runner and, if wanted, the Claude runner, so both see the same text.
"""
from __future__ import annotations

import json
import re

from experiments.manyshot_qwen_explain import ozy183

PROMPT_VERSION = "v3_advisor"
ADVISOR_SENTENCE = "Base your answer on the examples in the prompt and explain your answer."
LABEL_TEXT = {1: "Depressed", 0: "Non-depressed"}
TEXT_LABEL = {v.lower(): k for k, v in LABEL_TEXT.items()}

DATASET_CONTEXT = {
    "daic": (
        "Each transcript contains only the participant's side of an English semi-structured clinical "
        "interview with the virtual interviewer Ellie (DAIC-WOZ). It mixes everyday conversation with "
        "questions about mood, sleep, diagnosis, and treatment. Labels come from the PHQ-8 "
        "questionnaire: Depressed means PHQ-8 >= 10."
    ),
    "turkish": (
        "Each transcript contains a participant's spoken answers, in Turkish, to two question sets: a "
        "positive set and a negative set. The sets concern positive or negative material; the framing "
        "of a set is not the participant's label. The exact question text is not available. Each "
        "participant has one label across both sets. Labels come from the Beck Depression Inventory: "
        "Depressed means BDI >= 17."
    ),
    # Added 2026-12-01 (Cenk Hoca: extend many-shot + explanation to every dataset). Facts follow
    # src/data/prompt_context.py (promptcontext_v1), rewritten in the transcript framing above.
    "androids": (
        "Each transcript contains only the participant's turns, in Italian, from an interview with a human "
        "interviewer (Androids corpus). Questions mainly concern everyday life, including family, work, recent "
        "activities, and hobbies; it is not a systematic symptom questionnaire, and a neutral or cheerful topic "
        "does not determine the label. Labels come from a psychiatrist's DSM-5 diagnosis: Depressed means a "
        "depression patient, Non-depressed a healthy control."
    ),
    "cmdc": (
        "Each transcript contains a participant's answers, in Mandarin, to the questions of a face-to-face, "
        "symptom-focused interview (CMDC). Its topics include mood, sleep, appetite, energy, concentration, "
        "worries, self-harm, and changes in movement or speech; the topic of a question is not itself evidence "
        "of depression. Labels come from a clinical diagnosis: Depressed means major depressive disorder under "
        "DSM-IV, confirmed with the MINI interview; Non-depressed means a healthy control."
    ),
    "d3tec": (
        "Each transcript contains a participant's spoken responses, in Spanish, to a non-interactive slideshow "
        "of 27 tasks (D3TEC): open answers, reading words or passages, and describing images with different "
        "emotional content. Some emotion in a response may come from the assigned task. Labels come from the "
        "PHQ-9 questionnaire: Depressed means PHQ-9 >= 10."
    ),
}


FOURCLASS_FORMAT = (
    "Answer with exactly one JSON object and nothing else, with the explanation first:\n"
    '{"explanation": "<3-6 sentences>", "confidence": "confident" or "not confident", '
    '"label": "Depressed" or "Non-depressed"}\n'
    'The label must be exactly "Depressed" or "Non-depressed"; say in "confidence" whether this participant is a '
    "confident case or a not-confident case near the cut-off, as in the examples.\n"
    "You may refer to the labelled examples by their number."
)


def system_prompt(dataset: str, variant: str | None = None) -> str:
    """Instructions only (the shot block is appended after them). ``variant``: OZY-183 (DAIC only)."""
    if variant is not None and dataset != "daic" and not (dataset == "turkish" and variant == "fourclass"):
        raise ValueError("OZY-183 variants are DAIC only, except fourclass for Turkish (BDI-II band).")
    answer_format = (
        "Answer with exactly one JSON object and nothing else, with the explanation first:\n"
        '{"explanation": "<3-6 sentences>", "label": "Depressed" or "Non-depressed"}\n'
        "You may refer to the labelled examples by their number."
    ) if variant != "fourclass" else FOURCLASS_FORMAT
    return (
        "You are assisting a research study on depression screening from interview transcripts. "
        + DATASET_CONTEXT[dataset] + "\n\n"
        "You will first see numbered labelled examples: transcripts of other participants of this "
        "study, each followed by that participant's true label. "
        + (ozy183.note(variant, dataset) + " " if variant else "")
        + "Then classify the final participant.\n\n"
        + ADVISOR_SENTENCE + "\n\n"
        + answer_format
    )


def system_prompt_zeroshot(dataset: str) -> str:
    """Zero-shot twin of ``system_prompt`` (papermaxxing, 2026-11-29): the same text with only the parts about
    examples removed, so the advisor sentence becomes "Explain your answer." (as Claude zeroshot_advisor).
    Isolates what the labelled examples add for the same model, prompt and answer format."""
    return (
        "You are assisting a research study on depression screening from interview transcripts. "
        + DATASET_CONTEXT[dataset] + "\n\n"
        "Classify the participant whose transcript follows.\n\n"
        "Explain your answer.\n\n"
        "Answer with exactly one JSON object and nothing else, with the explanation first:\n"
        '{"explanation": "<3-6 sentences>", "label": "Depressed" or "Non-depressed"}'
    )


def shot_block(shots: list[dict], variant: str | None = None) -> str:
    parts = ["LABELLED EXAMPLES"]
    for i, s in enumerate(shots, 1):
        lab = ozy183.label_text(s, variant) if variant else LABEL_TEXT[s["label"]]
        parts.append(f"### Example {i}\nTranscript:\n{s['text']}\nLabel: {lab}")
    return "\n\n".join(parts)


def system_with_shots(dataset: str, shots: list[dict], variant: str | None = None) -> str:
    if not shots:
        return system_prompt_zeroshot(dataset)
    return system_prompt(dataset, variant) + "\n\n" + shot_block(shots, variant)


def parse_confidence(text: str) -> str | None:
    """'confident' / 'not confident' from the last JSON object with a valid label (four-class prompts)."""
    dec = json.JSONDecoder()
    for i in reversed([m.start() for m in re.finditer(r"\{", text)]):
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and TEXT_LABEL.get(str(obj.get("label", "")).strip().lower()) is not None:
            c = str(obj.get("confidence", "")).strip().lower()
            return c if c in ("confident", "not confident") else None
    return None


def target_block(target: dict, zero_shot: bool = False) -> str:
    head = "### Participant (classify this one)" if zero_shot else "### Final participant (classify this one)"
    return (head + "\nTranscript:\n" + target["text"]
            + "\n\nReturn the JSON object now.")


def parse_answer(text: str) -> tuple[int | None, str]:
    """Label from the last JSON object with a valid label; None = INVALID (scored as wrong)."""
    for m in reversed(list(re.finditer(r"\{.*?\}", text, flags=re.S))):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        label = TEXT_LABEL.get(str(obj.get("label", "")).strip().lower())
        if label is not None:
            return label, str(obj.get("explanation", "")).strip()
    return None, ""


def cited_examples(explanation: str) -> list[int]:
    """Example numbers named in an explanation ('Example 12', 'Examples 3 and 7', 'Example #5')."""
    found: list[int] = []
    for m in re.finditer(r"Examples?\s*#?\s*((?:\d+)(?:\s*(?:,|and|&|or)\s*#?\s*\d+)*)", explanation,
                         flags=re.I):
        for n in re.findall(r"\d+", m.group(1)):
            if int(n) not in found:
                found.append(int(n))
    return found


LABEL_VALUE_START = re.compile(r'"label"\s*:\s*"')
