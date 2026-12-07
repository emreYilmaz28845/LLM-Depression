"""Blind pairwise Claude Opus judgement of two Qwen explanation runs on the same DAIC test subjects.

For each subject the judge sees the participant transcript and two anonymous explanations (each with the label it
argues for). It never sees the gold label, the run names or the shot count. Every pair is judged twice with the
order swapped (A/B), so a position preference cancels out; a run 'wins' a subject only if both orders agree.
Sends DAIC-WOZ transcripts to Anthropic through `claude -p` (DAIC transfer approved for OZY-162; never Turkish).
Resumable: one JSON line per (subject, order) in OUT/judgements.jsonl.
Usage: python experiments/papermaxxing/judge_explanations.py --run-a NAME=DIR --run-b NAME=DIR --manifest M --out OUT
       --i-confirm-daic-transfer-approved
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SYSTEM = (
    "You are an expert in clinical psychology reviewing explanations written by an AI screening model. "
    "The model read the participant's side of a semi-structured clinical interview (DAIC-WOZ) and decided "
    "'Depressed' (PHQ-8 >= 10) or 'Non-depressed', then explained its decision. Some explanations mention "
    "numbered labelled examples ('Example 12') that the model saw; you cannot see those examples, so neither "
    "reward nor penalise such references, and judge only what can be checked against the transcript.\n\n"
    "Judge each explanation on:\n"
    "1. grounding: are its claims about the participant supported by the transcript (no invented facts)?\n"
    "2. clinical_relevance: does it rest on depression-relevant evidence (PHQ-8 symptoms: interest, mood, sleep, "
    "energy, appetite, self-worth, concentration, psychomotor; plus history and protective factors)?\n"
    "3. specificity: is it specific to this participant rather than generic?\n"
    "4. coherence: does the reasoning actually support the label it argues for?\n"
    "Score each 1 (poor) to 5 (excellent). Count unsupported_claims = statements about the participant that the "
    "transcript does not support. Then say which explanation a clinician would find more useful for understanding "
    "the decision (A, B or tie). Do not judge which label is correct.\n\n"
    "Answer with JSON only: {\"A\": {\"grounding\": n, \"clinical_relevance\": n, \"specificity\": n, "
    "\"coherence\": n, \"unsupported_claims\": n}, \"B\": {...same...}, \"preferred\": \"A\"|\"B\"|\"tie\", "
    "\"reason\": \"one sentence\"}"
)
CRITERIA = ("grounding", "clinical_relevance", "specificity", "coherence", "unsupported_claims")
# --show-cited: the judge also sees the transcript + label of every example an explanation cites.
SYSTEM_CITED = (SYSTEM.replace(
    "you cannot see those examples, so neither reward nor penalise such references, and judge only what can be "
    "checked against the transcript.",
    "the transcripts and labels of exactly the examples each explanation cites are given to you, so check those "
    "references too.")
    .replace("Do not judge which label is correct.",
             "Also score citation_validity 1-5 = are the cited examples really similar to this participant in the way "
             "the explanation claims, and relevant to the decision (use 0 if the explanation cites no example). "
             "Do not judge which label is correct.")
    .replace('\"unsupported_claims\": n}', '\"unsupported_claims\": n, \"citation_validity\": n}'))


def load_runs(spec):
    name, d = spec.split("=", 1)
    rows = [json.loads(x) for x in (Path(d) / "responses.jsonl").read_text().splitlines() if x.strip()]
    return name, {r["subject_id"]: r for r in rows}


def transcripts(manifest, want):
    out = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        s = str(row["subject_id"])
        if s in want:
            t = row["full_participant_transcript"].strip()
            if out.setdefault(s, t) != t:
                raise ValueError(f"subject {s}: rows disagree on transcript")
    missing = want - set(out)
    if missing:
        raise ValueError(f"{len(missing)} subjects missing from manifest")
    return out


def call(prompt, model, effort, system, timeout=900):
    with tempfile.TemporaryDirectory() as cwd:
        sf = Path(cwd) / "system.txt"
        sf.write_text(system)
        cmd = ["claude", "-p", "--model", model, "--effort", effort, "--output-format", "json",
               "--system-prompt-file", str(sf), "--tools", "", "--strict-mcp-config",
               "--setting-sources", "local", "--no-session-persistence"]
        env = {k: v for k, v in os.environ.items() if k != "CLAUDE_EFFORT"}
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=timeout, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[-1000:]}")
    out = json.loads(p.stdout)
    if out.get("is_error"):
        raise RuntimeError(str(out)[:1000])
    return out["result"]


def parse(text, crit):
    m = re.search(r"\{.*\}", text, re.S)
    obj = json.loads(m.group(0))
    for side in ("A", "B"):
        for k in crit:
            obj[side][k] = int(obj[side][k])
    if obj["preferred"] not in ("A", "B", "tie"):
        raise ValueError(obj["preferred"])
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--i-confirm-daic-transfer-approved", action="store_true")
    ap.add_argument("--show-cited", action="store_true", help="give the judge the cited examples' transcripts")
    a = ap.parse_args()
    if not a.i_confirm_daic_transfer_approved:
        sys.exit("Refusing to send DAIC transcripts without --i-confirm-daic-transfer-approved.")
    na, ra = load_runs(a.run_a)
    nb, rb = load_runs(a.run_b)
    subs = sorted(set(ra) & set(rb))
    cited = {c["subject_id"] for r in (ra, rb) for s in subs for c in (r[s].get("cited_examples") or [])
             if c.get("subject_id")} if a.show_cited else set()
    if cited & set(subs):
        raise ValueError("a cited example is a test subject")
    tx = transcripts(a.manifest, set(subs) | cited)
    system = SYSTEM_CITED if a.show_cited else SYSTEM
    crit = CRITERIA + (("citation_validity",) if a.show_cited else ())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "judge_info.json").write_text(json.dumps(
        {"run_a": a.run_a, "run_b": a.run_b, "model": a.model, "effort": a.effort, "n_subjects": len(subs),
         "system_prompt": system, "show_cited": a.show_cited, "n_cited_examples": len(cited),
         "design": "blind, both orders, gold label hidden"}, indent=1))
    path = a.out / "judgements.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["subject_id"], r["order"]))
    with path.open("a") as f:
        for s in subs:
            for order in ("ab", "ba"):
                if (s, order) in done:
                    continue
                first, second = (ra[s], rb[s]) if order == "ab" else (rb[s], ra[s])
                prompt = (f"## Participant transcript\n\n{tx[s]}\n\n"
                          f"## Explanation A (argues: {first['pred_text']})\n\n{first['explanation']}\n\n"
                          f"## Explanation B (argues: {second['pred_text']})\n\n{second['explanation']}\n")
                if a.show_cited:
                    for tag, r in (("A", first), ("B", second)):
                        cs = r.get("cited_examples") or []
                        prompt += f"\n## Examples cited by Explanation {tag}\n\n" + (
                            "\n\n".join(f"### Example {c['number']} (label: {c['label']})\n\n{tx[c['subject_id']]}"
                                         for c in cs if c.get("subject_id")) or "(none)") + "\n"
                for attempt in range(3):
                    try:
                        obj = parse(call(prompt, a.model, a.effort, system), crit)
                        break
                    except Exception as e:  # noqa: BLE001
                        print(f"{s} {order} attempt {attempt}: {e}", file=sys.stderr)
                else:
                    sys.exit(f"giving up on {s} {order}")
                # map back to run names
                m = {"A": na, "B": nb} if order == "ab" else {"A": nb, "B": na}
                rec = {"subject_id": s, "order": order, "scores": {m["A"]: obj["A"], m["B"]: obj["B"]},
                       "preferred": m.get(obj["preferred"], "tie"), "reason": obj.get("reason", "")}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{s} {order} -> {rec['preferred']}", flush=True)


if __name__ == "__main__":
    main()
