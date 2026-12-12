#!/usr/bin/env python3
"""Yes/No rubric-induction prompts for Kimi K3.1 Pro (Cenk Hoca, 2026-12-10: rubric items Yes/No, not graded).

Same inputs, examples, order and wording as build_prompts_extra.py (DAIC train+dev 142 for the official test 47, and
the 5 Turkish LoRA folds); only the rubric format changes: every criterion is a Yes/No question about the transcript
and the decision rule is a count of Yes answers. Output names get the suffix "_yesno". Only json/csv/stdlib.

Usage: same arguments as build_prompts_extra.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prompts_extra as bpe  # noqa: E402

OLD_2_TO_4 = bpe.TASK[bpe.TASK.index("2. For each criterion"):bpe.TASK.index("5. List the misleading cues")]
NEW_2_TO_4 = """2. Every criterion is ONE Yes/No question about the transcript (Yes = the participant shows this, No = not
   or not enough evidence). For each criterion give: a short name; the Yes/No question; what counts as Yes and what
   counts as No; the related PHQ-8 item if any. Do not use graded levels or points.
3. Every Yes counts the same. Do not include protective or subtractive criteria, weights, base-rate sanity checks,
   or conditional overrides of the decision rule.
4. Give a scoring procedure and a single decision rule (Depressed if the number of Yes answers is at least K) that
   the model can follow step by step. Calibrate K to the examples: {frac}.
"""
OLD_7 = ('{{"criteria_scores": {{...}}, "total": <int>, "label": "Depressed" or\n'
         '   "Non-depressed", "explanation": "<3-6 sentences>"}}')
NEW_7 = ('{{"criteria": {{"<name>": "Yes" or "No", ...}}, "yes_count": <int>, "label": "Depressed" or\n'
         '   "Non-depressed", "explanation": "<3-6 sentences>"}}')
assert bpe.TASK.count(OLD_2_TO_4) == 1 and bpe.TASK.count(OLD_7) == 1
TASK_YESNO = bpe.TASK.replace(OLD_2_TO_4, NEW_2_TO_4).replace(OLD_7, NEW_7)


def main() -> None:
    bpe.TASK = TASK_YESNO
    orig_write = bpe.write

    def write(out, name, *args, **kw):
        return orig_write(out, f"{name}_yesno", *args, **kw)

    bpe.write = write
    bpe.main()


if __name__ == "__main__":
    main()
