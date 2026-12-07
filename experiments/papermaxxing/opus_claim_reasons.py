"""Add Opus 5.5 reasons + transcript evidence to existing claim verdicts (DAIC test 47; never Turkish).
Input: outputs/opus_claims/claims.jsonl (from opus_claims_simulate.py). For each explanation Opus sees the participant
transcript and the numbered claims with their verdicts, and writes per claim: a one-sentence reason, the transcript
evidence (short quote or 'none found'), and whether it still agrees with the verdict. Verdicts are not changed.
Sends DAIC-WOZ transcripts via `claude -p` (DAIC transfer approved for OZY-162). Resumable.
Usage: python experiments/papermaxxing/opus_claim_reasons.py --manifest M --out OUT --i-confirm-daic-transfer-approved
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
_SRC = (HERE / "judge_explanations.py").read_text()
_NS = {}
exec(_SRC[:_SRC.index("def parse(")], _NS)
transcripts, call = _NS["transcripts"], _NS["call"]

SYS = (
    "You checked factual claims from an AI depression-screening model's explanation against a DAIC-WOZ participant "
    "transcript (participant side only; interviewer questions are not shown). Below are the transcript and the numbered "
    "claims with the verdict already given (supported / unsupported / contradicted / not_checkable). For every claim, "
    "explain the verdict: reason = one short sentence; evidence = the shortest transcript quote that supports or "
    "contradicts the claim (max 25 words), or 'none found' if there is none; agree = true if you still agree with the "
    "verdict, false otherwise. Keep the claim numbering. Reply with JSON only: "
    '{"items":[{"n":1,"reason":"...","evidence":"...","agree":true}]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--claims", type=Path, default=Path("outputs/opus_claims/claims.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("outputs/opus_claims/claim_reasons.jsonl"))
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--i-confirm-daic-transfer-approved", action="store_true")
    a = ap.parse_args()
    if not a.i_confirm_daic_transfer_approved:
        sys.exit("Refusing to send DAIC data without --i-confirm-daic-transfer-approved.")
    rows = [json.loads(x) for x in a.claims.read_text().splitlines() if x.strip()]
    tx = transcripts(a.manifest, {r["subject"] for r in rows})
    done = set()
    if a.out.exists():
        done = {json.loads(x)["key"] for x in a.out.read_text().splitlines() if x.strip()}

    def one(r):
        if r["key"] in done:
            return
        lst = "\n".join(f"{i + 1}. [{c['verdict']}] {c['claim']}" for i, c in enumerate(r["claims"]))
        t = call(f"## Participant transcript\n\n{tx[r['subject']]}\n\n## Claims with verdicts\n\n{lst}", a.model, a.effort, SYS)
        items = json.loads(re.search(r"\{.*\}", t, re.S).group(0))["items"]
        by = {int(x["n"]): x for x in items}
        out = {"key": r["key"], "run": r["run"], "subject": r["subject"],
               "items": [{**c, **{k: by.get(i + 1, {}).get(k) for k in ("reason", "evidence", "agree")}}
                         for i, c in enumerate(r["claims"])]}
        with a.out.open("a") as f:
            f.write(json.dumps(out) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, rows))
    print("done", len(rows))


if __name__ == "__main__":
    main()
