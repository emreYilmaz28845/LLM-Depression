"""Explanation quality with Claude Opus 5.5 (DAIC official test 47, zero-shot vs 142-shot; never Turkish).

(1) Claim verification: Opus splits each Qwen explanation into atomic factual claims about the participant and
    checks each against the participant transcript: supported / unsupported / contradicted. Claims about cited
    labelled examples or the decision itself are tagged 'not_checkable'. -> hallucination rate per run.
(2) Simulatability: Opus reads only the explanation, with explicit decision words masked, and predicts which
    decision the model made. -> agreement with the model's decision (does the explanation carry the decision?)
    and with the gold label.
Sends DAIC-WOZ transcripts via `claude -p` (DAIC transfer approved for OZY-162). Resumable jsonl caches.
Usage: python experiments/papermaxxing/opus_claims_simulate.py --manifest M --out OUT --i-confirm-daic-transfer-approved
"""
import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
_SRC = (HERE / "judge_explanations.py").read_text()
_NS = {}
exec(_SRC[:_SRC.index("def parse(")], _NS)
load_runs, transcripts, call = _NS["load_runs"], _NS["transcripts"], _NS["call"]
RUNS = {r["name"]: r["dir"] for r in json.loads((HERE / "runs_shot_curve.json").read_text())}
NAMES = {"0-shot": "Qwen3.8 0-shot (v3 twin)", "142-shot": "Qwen3.8 142-shot"}

CLAIM_SYS = (
    "You verify explanations written by an AI depression-screening model about a DAIC-WOZ interview. Split the "
    "explanation into atomic factual claims about the participant (what they said, did, feel, have experienced, "
    "deny). For each claim give a verdict against the transcript: 'supported' (the transcript clearly says it), "
    "'unsupported' (nothing in the transcript backs it, e.g. an invented denial or detail), 'contradicted' (the "
    "transcript says the opposite), or 'not_checkable' (claims about cited numbered examples, about the decision "
    "itself, or pure interpretation without a factual core). Be strict but fair: paraphrase is fine, overstatement "
    "of frequency or recency counts as unsupported. For each claim first find the evidence, then decide: evidence = the "
    "shortest transcript quote that supports or contradicts it (max 25 words) or 'none found'; then verdict; then "
    "reason = one short sentence explaining the verdict. Reply with JSON only: "
    '{"claims":[{"claim":"<max 15 words, no direct quote>","evidence":"...","verdict":"...","reason":"..."}]}')

SIM_SYS = (
    "An AI depression-screening model read a DAIC-WOZ interview and decided 'Depressed' (PHQ-8 >= 10) or "
    "'Non-depressed', then wrote the explanation below. Words that state the decision are masked as [DECISION]. "
    "From the explanation alone, which decision did the model make? Reply with JSON only: "
    '{"decision":"Depressed"|"Non-depressed","confidence":1-5}')

MASK = re.compile(r"\b(non[- ]?depressed|not depressed|depressed|depression (is|was) (not )?(present|indicated|likely))\b", re.I)


def jparse(t):
    return json.loads(re.search(r"\{.*\}", t, re.S).group(0))


def cache(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-simulate", action="store_true", help="claims only")
    ap.add_argument("--i-confirm-daic-transfer-approved", action="store_true")
    a = ap.parse_args()
    if not a.i_confirm_daic_transfer_approved:
        sys.exit("Refusing to send DAIC data without --i-confirm-daic-transfer-approved.")
    a.out.mkdir(parents=True, exist_ok=True)
    runs = {k: load_runs(f"x={RUNS[v]}")[1] for k, v in NAMES.items()}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    tx = transcripts(a.manifest, set(ids))
    lab = lambda p: "Depressed" if p == 1 else "Non-depressed"
    cf, sf = a.out / "claims.jsonl", a.out / "simulate.jsonl"
    cd, sd = cache(cf), cache(sf)

    def do_claims(run, s):
        k = f"{run}|{s}"
        if k in cd:
            return cd[k]
        R = runs[run][s]
        o = jparse(call(f"## Participant transcript\n\n{tx[s]}\n\n## Explanation (decision: {lab(R['pred'])})\n\n"
                        f"{R.get('explanation') or ''}", a.model, a.effort, CLAIM_SYS))
        r = {"key": k, "run": run, "subject": s, "pred": R["pred"], "label": R["label"], **o}
        with cf.open("a") as f:
            f.write(json.dumps(r) + "\n")
        return r

    def do_sim(run, s):
        k = f"{run}|{s}"
        if k in sd:
            return sd[k]
        R = runs[run][s]
        o = jparse(call(MASK.sub("[DECISION]", R.get("explanation") or ""), a.model, a.effort, SIM_SYS))
        r = {"key": k, "run": run, "subject": s, "pred": R["pred"], "label": R["label"], **o}
        with sf.open("a") as f:
            f.write(json.dumps(r) + "\n")
        return r

    jobs = [(r, s) for r in runs for s in ids]
    with ThreadPoolExecutor(a.workers) as ex:
        C = list(ex.map(lambda j: do_claims(*j), jobs))
        S = [] if a.skip_simulate else list(ex.map(lambda j: do_sim(*j), jobs))

    L = ["# Explanation claim verification + simulatability — Claude Opus 5.5", "",
         f"DAIC official test n={len(ids)}, Qwen3.8-27B zero-shot vs 142-shot. {a.model}, effort {a.effort}. "
         "Claims checked against the participant transcript; simulatability sees only the explanation with decision "
         "words masked.", "", "## (1) Claims", "",
         "| Run | Claims / expl. | Supported % | Unsupported % | Contradicted % | Not checkable % | Expl. with ≥1 unsupported/contradicted |",
         "|---|---|---|---|---|---|---|"]
    for run in runs:
        rows = [c for c in C if c["run"] == run]
        v = Counter(cl["verdict"] for c in rows for cl in c["claims"])
        tot = sum(v.values())
        bad = sum(any(cl["verdict"] in ("unsupported", "contradicted") for cl in c["claims"]) for c in rows)
        L.append(f"| {run} | {tot / len(rows):.1f} | " + " | ".join(
            f"{100 * v[k] / tot:.0f}" for k in ("supported", "unsupported", "contradicted", "not_checkable"))
            + f" | {bad}/{len(rows)} |")
    L += ["", "Bad-claim share (unsupported + contradicted, of checkable) by decision correctness:", ""]
    for run in runs:
        for ok in (True, False):
            rows = [c for c in C if c["run"] == run and (c["pred"] == c["label"]) == ok]
            v = Counter(cl["verdict"] for c in rows for cl in c["claims"])
            chk = v["supported"] + v["unsupported"] + v["contradicted"]
            L.append(f"- {run}, {'correct' if ok else 'wrong'} decisions (n={len(rows)}): "
                     f"{100 * (v['unsupported'] + v['contradicted']) / max(chk, 1):.0f}% bad of {chk} checkable claims")
    if not S:
        (a.out / "REPORT.md").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return
    L += ["", "## (2) Simulatability", "", "| Run | Opus recovers model decision | Opus guess = gold | Model = gold | Mean confidence |",
          "|---|---|---|---|---|"]
    for run in runs:
        rows = [x for x in S if x["run"] == run]
        g = lambda x: 1 if x["decision"] == "Depressed" else 0
        L.append(f"| {run} | {sum(g(x) == x['pred'] for x in rows)}/{len(rows)} | {sum(g(x) == x['label'] for x in rows)}/{len(rows)} | "
                 f"{sum(x['pred'] == x['label'] for x in rows)}/{len(rows)} | {sum(int(x['confidence']) for x in rows) / len(rows):.1f} |")
    (a.out / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
