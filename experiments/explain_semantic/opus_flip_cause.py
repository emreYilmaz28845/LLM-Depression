"""Follow-up 5, one question per changed case: what did Kimi do while explaining that changed its answer?

Only the participants whose label-only and explain-first answers differ (Kimi K3.1, DAIC test 47, zero-shot).
Opus sees the transcript, the explanation, both answers and the true label. DAIC only; never Turkish.

  python experiments/explain_semantic/opus_flip_cause.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opus_transcript_review as base  # noqa: E402

OUT = base.OUT.parent / "opus_flip_cause.jsonl"
MOVES = ["positives_used_as_counterweight", "current_symptoms_called_past", "distress_called_situational",
         "not_enough_evidence_rule", "weak_cues_inflated", "key_evidence_left_out", "other"]
SYSTEM = (
    "You study why a depression-screening model changes its answer when asked to explain first. The same model "
    "read the same DAIC-WOZ transcript (participant side only) twice: once it gave only a label, once it wrote an "
    "explanation and then a label. The two answers differ. You see the transcript, the explanation, both answers "
    "and the true label (Depressed means PHQ-8 >= 10).\n\n"
    "Answer one question: what did the model do while writing the explanation that moved it to the other answer? "
    "Name the concrete reasoning moves, in the order they happen in the explanation, and say which one tipped "
    "the decision. Plain, short English, 2-4 sentences, no jargon. Paraphrase; do not quote the transcript."
)
SCHEMA = {"type": "object", "properties": {
    "what_changed_the_answer": {"type": "string"},
    "moves": {"type": "array", "items": {"type": "string", "enum": MOVES}},
    "tipping_move": {"type": "string", "enum": MOVES}},
    "required": ["what_changed_the_answer", "moves", "tipping_move"]}


def main():
    rows = [r for r in base.load() if r["pred_label_only"] != r["pred_explain"]]
    base.SYSTEM, base.SCHEMA = SYSTEM, SCHEMA
    with open(OUT, "w") as f:
        for r in rows:
            user = (f"Transcript (participant side only):\n{r['transcript']}\n\n"
                    f"Explanation (written before the label):\n{r['explanation']}\n\n"
                    f"Answer with label only: {base.lab(r['pred_label_only'])}\n"
                    f"Answer after explaining: {base.lab(r['pred_explain'])}\n"
                    f"True label: {base.lab(r['label'])} (PHQ-8 total {r['phq8']})\n\nReturn the JSON.")
            res = {"subject_id": r["subject_id"], **base.call(user)}
            f.write(json.dumps(res) + "\n"); f.flush()
            print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
