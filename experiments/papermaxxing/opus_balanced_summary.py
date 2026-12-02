"""Balanced Opus 5.5 summary of Qwen decision patterns (DAIC test 47), from the existing OZY-175 coding
(outputs/opus_patterns/coding.jsonl; explanation-level codes only, no transcript sent). The original summary prompt
asked only for weaknesses; this one asks for strengths and weaknesses with equal weight.
Output: outputs/opus_patterns/summary_balanced.jsonl
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
_SRC = (HERE / "judge_explanations.py").read_text()
_NS = {}
exec(_SRC[:_SRC.index("def parse(")], _NS)
call = _NS["call"]

SYS = (
    "You are a clinical psychology researcher. You get coded evidence rows from an AI depression-screening model's "
    "explanations on DAIC-WOZ (one block per subject: model decision, then theme | stance | supports | weight | note). "
    "Give a balanced assessment of the model's decision patterns. Write two sections with equal care: 'Strengths' "
    "(what the model does well or clinically sensibly, e.g. evidence it rightly relies on) and 'Weaknesses' (shortcuts, "
    "biases, clinically questionable reasoning). At most 5 bullets each, concrete, plain English, no preamble. Do not "
    "invent strengths or weaknesses that the rows do not show.")

coded = [json.loads(x) for x in Path("outputs/opus_patterns/coding.jsonl").read_text().splitlines() if x.strip()]
out = Path("outputs/opus_patterns/summary_balanced.jsonl")
lab = lambda p: "Depressed" if p == 1 else "Non-depressed"
for run in ("0-shot", "142-shot"):
    blocks = ["Subject (decision %s):\n" % lab(c["pred"]) + "\n".join(
        f"- {e['theme']} | {e['stance']} | {e['supports']} | {e['weight']} | {e.get('note', '')}" for e in c["evidence"])
        for c in sorted((c for c in coded if c["run"] == run), key=lambda c: int(c["subject"]))]
    text = call("\n\n".join(blocks), sys.argv[1] if len(sys.argv) > 1 else "claude-opus-5-5", "medium", SYS)
    with out.open("a") as f:
        f.write(json.dumps({"key": run, "text": text}) + "\n")
    print(f"=== {run}\n{text}\n")
