"""Rubric prompt (rubric_v1): Qwen gets the Opus-induced rubric and one transcript, no labelled examples.

Cenk Hoca (phone, 2026-12-05): Opus extracts a rubric from DAIC, then Qwen gets that rubric in its prompt. The rubric
(``rubric_v1.md``) was written by Claude Opus 5.5 from the 142 official DAIC train+dev subjects only
(``experiments/manyshot_claude/induce_rubric.py``); test subjects were never shown to it. Turkish transcripts are
scored with the same English rubric, on MN5 only.

The model's generated label is the reported label (as in the other runs). The rubric's own decision rule is also
applied in code to the model's criterion scores (``rule_label``), as a secondary result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.manyshot_qwen_explain.prompt_v3 import DATASET_CONTEXT, LABEL_TEXT, TEXT_LABEL

PROMPT_VERSION = "rubric_v1"
RUBRIC_PATH = Path(__file__).with_name("rubric_v1.md")
RUBRIC_SHA256 = "1a2eeebb0b7d79ecf6d298f343d848ed82392a2ca6b9ffde41d32d02dbb09f1f"
# OZY-183 rubrics (2026-12-06), written by Opus from DAIC train+dev with four-class labels or with the
# near-cut-off examples (PHQ-8 8-12) removed (induce_rubric.py --variant). Their criteria differ from v1, so the
# decision rule is not re-implemented in code: the generated label is the result, the model total a secondary score.
RUBRICS = {
    "rubric_v1": (RUBRIC_PATH, RUBRIC_SHA256),
    "rubric_v2_fourclass": (Path(__file__).with_name("rubric_v2_fourclass.md"),
                          "1a16c8c90e58324d8999640805ce5945548020feb0f8ee4e324cc35b3dbae263"),
    "rubric_v2_exclude": (Path(__file__).with_name("rubric_v2_exclude.md"),
                          "badd25545fb1509a29ac10ee7b01859825b40b489c95b0bc48ec360190e72505"),
}
# Kimi K3.1 Pro rubrics (2026-12-09), one per DAIC 5-fold CV fold (daic_cv5_seed100_folds.csv), written from the
# Qwen zero-shot CV explanations + gold labels of the OTHER four folds (MN5 kimi_rubric/out/daic_zero_think30k).
# Cenk Hoca 2026-12-07: rubric from the model's explanations, no Opus. Criteria and threshold differ per fold, so the
# generated label is the result and the sum of the model's criterion scores is the secondary score.
KIMI_RUBRICS = {
    "fold0": "896a2bd4de7f53bc801ba9b45ad28f5dd44e3dbe3d29c1262959e1df3220e4c8",
    "fold1": "da00e0f6fa59dbc8b3452a60b0adb11d36b4669a4ab56b3fa8977675f0fe26db",
    "fold2": "ebefabb3c4b14b8855f37c3266cf0727ec910e48669c46a0e3d3dc4c6be2f0e1",
    "fold3": "f6632b717b85001525baff9f8199095b15418d26933e2a3cfa03455f52e3d2a0",
    "fold4": "f1a329ffffee8a3ebe7c2830d653de51aaf7a82f6099972a27764e80abd3b11d",
    "traindev": "222fb8921c6b5b955f4bb94551c6196bd051708eb59713cf1796a69efccef468",
    "tr_fold0": "f0d06ff27364a9fe480d22708024e56c426c1f221a8b8cfaa970f056b12bacdf",
    "tr_fold1": "081a6e564930c85b5956b0d71c2b53c3e8f77cedf442d6d20bfd48da1025abb1",
    "tr_fold2": "84e9f2a40cdb5b65b30ee3dd64827b8a425fb1dc4db796e16e55accdcb8aa398",
    "tr_fold3": "4b68bebb9ce439815d107b65018460f99eb03d8fe77ea1ac8001a915fce01c4c",
    "tr_fold4": "11383a093c6f3a61987b3875b0efa906238338be80547b8858d94a339b49e618",
}
# Added 2026-12-09 (MN5 kimi_rubric/out/extra_think30k, build_prompts_extra.py): "traindev" = ONE rubric from the
# zero-shot explanations + labels of the 142 official DAIC train+dev subjects, for the official test 47;
# "tr_fold{k}" = Turkish LoRA outer fold k (fold_assignments.csv), from the other Turkish folds' zero-shot
# explanations + BDI labels (Kimi runs on MN5, so Turkish data stays local).
# Yes/No versions (2026-12-12, Cenk Hoca 12-10: rubric items Yes/No): same inputs, examples and order as above
# (build_prompts_yesno.py, MN5 kimi_rubric/out/yesno_think30k), every criterion a Yes/No question, rule = Yes count >= K.
# Files rubrics_kimi/<key>_yesno.md = Kimi's rubric.md; in the five Turkish ones Kimi put its "Required output" JSON
# format under "Notes for the researchers", so those lines are appended verbatim from raw_answer.md.
KIMI_YESNO_RUBRICS = {
    "traindev": "3bbda5209cc3bea1866a7808406ad695030729b30e35df457ff83ecb8388921c",
    "tr_fold0": "b2f3fdca9102ca21ca88aab0adbda9699f6051e86d7865c2761ed0deb10a6066",
    "tr_fold1": "4fc51530363d5effaa273bec68d9d9c43130cd1feec711a86308b911c4855035",
    "tr_fold2": "53943d5e02fd14b1a235c1ee7188981a1829b051d52a853128f6f046966614c4",
    "tr_fold3": "ec012180c5b1ad6e88a953c2fe6ec7161a0f7581c3c17fbdf7ae8d7c33aa120e",
    "tr_fold4": "5f7380818473bdab5f8fb61db513ddc1c81a3c9c57373c2ea26b49a5a45c81d6",
}
KIMI_TX_RUBRICS = {
    "traindev": "13b9bc85a780fdf5a673cd28ddc712129f1722baa032ebda6842e41b79a48687",
    "tr_fold0": "9883287f09243b55dc7f45e378652ba04510d3276fba25272b112a84e2b336ee",
    "tr_fold1": "880eced33201ed0e43aae92a9ab9ec8a7209c70cc65faa2ca51a743adc9edebd",
    "tr_fold2": "7bafd7e4da416fc35959629253b5f40b01c9b54106b91d9a19ea634a3b9ad3be",
    "tr_fold3": "8997983300c211188d4dd47ccbab9a930ec5cd2bbf3845938a55358a0ae3f332",
    "tr_fold4": "7e19d91a86fd1e8ca945dd9f0073a96e175b101a1efba725a3ab1bd5e77327e3",
}
KIMI_PROMPTS = ("rubric_kimi", "rubric_kimi_yesno", "rubric_kimi_tx")
KIMI_DIR = Path(__file__).with_name("rubrics_kimi")
# Allowed score range per criterion, as written in the rubric.
CRITERIA_RANGE = {"C1": (0, 3), "C2": (0, 2), "C3": (0, 2), "C4": (0, 1), "C5": (0, 1), "C6": (0, 2),
                  "C7": (0, 1), "C8": (0, 3), "C9": (0, 2), "C10": (0, 1), "C11": (0, 2), "C12": (-2, 0)}
TURKISH_NOTE = ("The rubric was written for English interviews labelled with the PHQ-8. Apply its criteria to what "
                "this participant says in Turkish; its decision rule still gives the label.")


def kimi_key(dataset: str, fold: int | None) -> str:
    """Which Kimi rubric a target gets: its DAIC CV fold, DAIC train+dev (official test), or its Turkish fold."""
    if dataset == "daic":
        return "traindev" if fold is None else f"fold{fold}"
    if dataset == "turkish":
        if fold is None:
            raise ValueError("rubric_kimi on Turkish needs the target's CV fold (0-4).")
        return f"tr_fold{fold}"
    raise ValueError(f"rubric_kimi: no Kimi rubric for {dataset}.")


def rubric_text(version: str = "rubric_v1", fold: int | None = None, dataset: str = "daic") -> str:
    if version in KIMI_PROMPTS:
        key = kimi_key(dataset, fold)
        if version == "rubric_kimi_yesno":
            table, suffix = KIMI_YESNO_RUBRICS, "_yesno"
        elif version == "rubric_kimi_tx":
            table, suffix = KIMI_TX_RUBRICS, "_tx"
        else:
            table, suffix = KIMI_RUBRICS, ""
        if key not in table:
            raise ValueError(f"Kimi rubric {key}{suffix} is not pinned (needs the target's CV fold 0-4, or the file).")
        path, pinned = KIMI_DIR / f"{key}{suffix}.md", table[key]
    else:
        path, pinned = RUBRICS[version]
    text = path.read_text()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != pinned:
        raise ValueError(f"{path.name} sha256 {digest[:12]} is not the pinned rubric {pinned[:12]}.")
    return text.strip()


def system_prompt(dataset: str, version: str = "rubric_v1", fold: int | None = None) -> str:
    if version not in ("rubric_v1",) + KIMI_PROMPTS and dataset != "daic":
        raise ValueError("OZY-183 rubrics are DAIC only.")
    note = dataset == "turkish" and version not in KIMI_PROMPTS  # Kimi's Turkish rubrics were written for Turkish
    return ("You are assisting a research study on depression screening from interview transcripts. "
            + DATASET_CONTEXT[dataset] + "\n\n"
            + "Score the participant whose transcript follows with the rubric below, then give the label the rubric's "
              "decision rule gives. Answer with exactly one JSON object and nothing else, in the rubric's output "
              "format." + ("\n\n" + TURKISH_NOTE if note else "")
            + "\n\nRUBRIC\n\n" + rubric_text(version, fold, dataset))


def target_block(target: dict) -> str:
    return ("### Participant (score this one)\nTranscript:\n" + target["text"] + "\n\nReturn the JSON object now.")


def _json_objects(text: str):
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def parse_answer(text: str) -> tuple[int | None, str, dict | None, int | None]:
    """(label, explanation, criteria scores, model total) from the last JSON object with a valid label."""
    for obj in reversed(list(_json_objects(text))):
        label = TEXT_LABEL.get(str(obj.get("label", "")).strip().lower())
        if label is None:
            continue
        crit = obj.get("criteria_scores", obj.get("criteria"))  # "criteria": Yes/No rubrics
        crit = crit if isinstance(crit, dict) else None
        total = obj.get("total", obj.get("yes_count"))
        total = total if isinstance(total, int) and not isinstance(total, bool) else None
        return label, str(obj.get("explanation", "")).strip(), crit, total
    return None, "", None, None


def valid_criteria(crit: dict | None) -> bool:
    if not isinstance(crit, dict) or set(crit) != set(CRITERIA_RANGE):
        return False
    return all(isinstance(crit[k], int) and not isinstance(crit[k], bool) and lo <= crit[k] <= hi
               for k, (lo, hi) in CRITERIA_RANGE.items())


def rule_label(crit: dict | None) -> tuple[int | None, int | None]:
    """(label, total) from the rubric's decision rule on valid criterion scores; (None, None) otherwise.

    C12 is the rubric's protective adjustment; it may not subtract when C1 >= 2 or C8 >= 2, so it is set to 0 then.
    """
    if not valid_criteria(crit):
        return None, None
    c = dict(crit)
    if c["C1"] >= 2 or c["C8"] >= 2:
        c["C12"] = 0
    total = sum(c.values())
    if total >= 7:
        return 1, total
    if total >= 5:
        return int(c["C1"] >= 2 or c["C8"] >= 2 or (c["C3"] == 2 and c["C2"] >= 1)), total
    return 0, total


def criteria_sum(crit: dict | None) -> int | None:
    """Sum of the model's integer criterion scores (the Kimi rubrics differ per fold, so no range check).
    Yes/No rubrics: the number of "Yes" (None if any answer is not Yes or No)."""
    if not isinstance(crit, dict) or not crit:
        return None
    vals = list(crit.values())
    if all(isinstance(v, str) for v in vals):
        yn = [v.strip().lower() for v in vals]
        return sum(v == "yes" for v in yn) if all(v in ("yes", "no") for v in yn) else None
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in vals):
        return None
    return sum(vals)


__all__ = ["criteria_sum", "LABEL_TEXT", "PROMPT_VERSION", "parse_answer", "rule_label", "system_prompt", "target_block"]
