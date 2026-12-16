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


DECIDE_FORMAT = ('Answer with exactly one JSON object and nothing else:\n'
                 '{"label": "Depressed" or "Non-depressed"}')


def system_prompt_decide(dataset: str, n_shots: int) -> str:
    """Decide-only twin of the v3 prompts (v3_decide, Cenk Hoca 2026-12-14: "explain and decide" vs "decide"):
    the same text with only the request for an explanation and the explanation field removed. Zero-shot drops
    "Explain your answer."; many-shot keeps "Base your answer on the examples in the prompt." and drops
    "and explain your answer" and the line about referring to examples by number."""
    explain_fmt = ('Answer with exactly one JSON object and nothing else, with the explanation first:\n'
                   '{"explanation": "<3-6 sentences>", "label": "Depressed" or "Non-depressed"}')
    if n_shots == 0:
        base = system_prompt_zeroshot(dataset)
        out = base.replace("Explain your answer.\n\n", "").replace(explain_fmt, DECIDE_FORMAT)
    else:
        base = system_prompt(dataset)
        out = (base.replace(ADVISOR_SENTENCE, "Base your answer on the examples in the prompt.")
               .replace(explain_fmt + "\nYou may refer to the labelled examples by their number.", DECIDE_FORMAT))
    if "xplain" in out or "explanation" in out or DECIDE_FORMAT not in out:
        raise AssertionError("decide-only prompt still asks for an explanation")
    return out


def system_with_shots_decide(dataset: str, shots: list[dict]) -> str:
    if not shots:
        return system_prompt_decide(dataset, 0)
    return system_prompt_decide(dataset, len(shots)) + "\n\n" + shot_block(shots)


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


# --------------------------------------------------------------------------- reject option (C1)
# Cenk Hoca, 2026-12-10: the model must be able to say "I don't know" (reject option). Same v3 prompt and the same
# binary example labels (no PHQ band is shown, unlike v3_fourclass), only the answer adds a third label. The
# instruction is neutral: it does not mention the cut-off, so a "Can't tell" near PHQ 8-12 is the model's own signal.
REJECT_TEXT = "Can't tell"
REJECT_RULE = (f'If the transcript does not give you enough evidence to choose between Depressed and Non-depressed, '
               f'answer "{REJECT_TEXT}" instead of guessing.')
REJECT_FORMAT = (
    "Answer with exactly one JSON object and nothing else, with the explanation first:\n"
    f'{{"explanation": "<3-6 sentences>", "label": "Depressed" or "Non-depressed" or "{REJECT_TEXT}"}}\n'
    + REJECT_RULE
)


# v3_reject_lf (2026-12-12): v3_reject gave 0/47 "Can't tell" at 0 and 142 shots; the hedging stayed inside the
# explanation and the label followed it. Here the label comes BEFORE the explanation and the prompt states the cost
# of a wrong label. Still no cut-off or band hint: "Can't tell" means too little evidence, not a borderline score.
REJECT_COST = 'A wrong label is worse than answering "Can\'t tell".'
REJECT_FORMAT_LF = (
    "Answer with exactly one JSON object and nothing else, with the label first:\n"
    f'{{"label": "Depressed" or "Non-depressed" or "{REJECT_TEXT}", "explanation": "<3-6 sentences>"}}\n'
    + REJECT_RULE + " " + REJECT_COST
)


# v3_reject_v2 (2026-12-13, user): explanation first as in v3_reject (Cenk Hoca: asking for an explanation but
# reading the label first is inconsistent), plus the cost sentence and an explicit statement that "Can't tell" is an
# acceptable answer. Still no cut-off or band hint.
REJECT_ENCOURAGE = (f'"{REJECT_TEXT}" is an acceptable and expected answer. Use it whenever the evidence does not '
                    f'clearly support one label.')
REJECT_FORMAT_V2 = REJECT_FORMAT + " " + REJECT_COST + " " + REJECT_ENCOURAGE


def system_prompt_reject(dataset: str, n_shots: int, label_first: bool = False, v2: bool = False) -> str:
    """v3_advisor (n_shots > 0) or its zero-shot twin (n_shots == 0) with the reject label added.
    ``label_first``: v3_reject_lf answer format (label before explanation, cost of a wrong label stated).
    ``v2``: v3_reject_v2 (explanation first, cost sentence, "Can't tell" stated as acceptable)."""
    if label_first and v2:
        raise ValueError("label_first and v2 are separate prompts.")
    fmt = REJECT_FORMAT_LF if label_first else REJECT_FORMAT_V2 if v2 else REJECT_FORMAT
    if n_shots == 0:
        return (
            "You are assisting a research study on depression screening from interview transcripts. "
            + DATASET_CONTEXT[dataset] + "\n\n"
            "Classify the participant whose transcript follows.\n\n"
            "Explain your answer.\n\n"
            + fmt
        )
    return (
        "You are assisting a research study on depression screening from interview transcripts. "
        + DATASET_CONTEXT[dataset] + "\n\n"
        "You will first see numbered labelled examples: transcripts of other participants of this "
        "study, each followed by that participant's true label. Then classify the final participant.\n\n"
        + ADVISOR_SENTENCE + "\n\n"
        + fmt + "\n"
        "You may refer to the labelled examples by their number."
    )


def system_with_shots_reject(dataset: str, shots: list[dict], label_first: bool = False, v2: bool = False) -> str:
    sys_text = system_prompt_reject(dataset, len(shots), label_first, v2)
    return sys_text + "\n\n" + shot_block(shots) if shots else sys_text


def parse_answer_reject(text: str) -> tuple[int | None, str, bool]:
    """(label, explanation, abstained) from the last JSON object with a valid label; label None if abstained or
    INVALID (abstained=False then). A trailing comma before the closing brace is tolerated: with the label first
    (v3_reject_lf) Qwen sometimes writes '"explanation": "...",\n}' (5/47 at 142 shots)."""
    for m in reversed(list(re.finditer(r"\{.*?\}", text, flags=re.S))):
        try:
            obj = json.loads(re.sub(r",\s*\}$", "}", m.group(0)))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        raw = str(obj.get("label", "")).strip().lower().replace("’", "'")
        if raw in (REJECT_TEXT.lower(), "cannot tell", "can not tell"):
            return None, str(obj.get("explanation", "")).strip(), True
        label = TEXT_LABEL.get(raw)
        if label is not None:
            return label, str(obj.get("explanation", "")).strip(), False
    return None, "", False
