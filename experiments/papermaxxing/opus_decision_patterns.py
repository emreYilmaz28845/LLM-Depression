"""OZY-175 / OZY-176 with Claude Opus 5.5 (DAIC official test 47 only; never Turkish).

OZY-175 (coding): Opus reads each Qwen explanation (zero-shot and 142-shot, 94 total; no transcript) and lists the
evidence the decision rests on: theme (fixed codebook or 'other'), whether the explanation says it is present or
absent, and which label it is used to support. Python then counts themes by run x decision. A final Opus call per
run summarises the common decision patterns from the coded rows.
OZY-176 (conflicts): for subjects where zero-shot and 142-shot disagree, Opus sees the participant transcript and
both explanations (anonymous A/B, both orders, gold label hidden) and says which reasoning is better and why.
Sends DAIC-WOZ transcripts through `claude -p` (DAIC transfer approved for OZY-162). Resumable (jsonl caches).
Usage: python experiments/papermaxxing/opus_decision_patterns.py --manifest M --out OUT --i-confirm-daic-transfer-approved
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
_SRC = (HERE / "judge_explanations.py").read_text()
_NS = {}
exec(_SRC[:_SRC.index("def parse(")], _NS)  # load_runs, transcripts, call (no CLI side effects)
load_runs, transcripts, call = _NS["load_runs"], _NS["transcripts"], _NS["call"]

RUNS = {r["name"]: r["dir"] for r in json.loads((HERE / "runs_shot_curve.json").read_text())}
Z, M = "Qwen3.8 0-shot (v3 twin)", "Qwen3.8 142-shot"
THEMES = ["anhedonia", "low mood / hopelessness", "sleep", "fatigue / energy", "appetite / weight",
          "worthlessness / guilt", "concentration", "psychomotor", "suicidality", "diagnosis / therapy / medication history",
          "PTSD / trauma", "anxiety / stress", "anger / irritability", "social support / relationships",
          "work / finances / life stressors", "positive outlook / coping / protective factors",
          "speech / engagement style", "cited labelled examples", "other"]

CODE_SYS = (
    "You analyse explanations written by an AI depression-screening model for DAIC-WOZ interviews. Each explanation "
    "justifies a decision 'Depressed' (PHQ-8 >= 10) or 'Non-depressed'. List every piece of evidence the explanation "
    "uses for its decision. For each give: theme (exactly one of: " + "; ".join(THEMES) + "), stance ('present' if the "
    "explanation says the participant shows it, 'absent' if it says the participant denies or lacks it), supports "
    "('Depressed' or 'Non-depressed': which decision the explanation uses it for), weight ('main' if it is central to "
    "the decision, 'minor' otherwise), and a short paraphrase (max 12 words, no direct quotes). "
    "Then give decisive_theme: the single theme the decision rests on most. Reply with JSON only: "
    '{"evidence":[{"theme":...,"stance":...,"supports":...,"weight":...,"note":...}],"decisive_theme":...}')

SUM_SYS = (
    "You are a clinical psychology researcher. You get coded evidence rows from an AI depression-screening model's "
    "explanations on DAIC-WOZ (one block per subject: model decision, then theme | stance | supports | weight | note). "
    "Describe the model's common decision patterns: what it typically relies on when it says Depressed, what when it "
    "says Non-depressed, recurring reasoning shortcuts or weaknesses, and anything clinically questionable. "
    "Be concrete and short: at most 8 bullet points, plain English, no preamble.")

CONF_SYS = (
    "You are an expert in clinical psychology. An AI screening model read the participant's side of a DAIC-WOZ "
    "interview and two versions of it reached opposite decisions ('Depressed' = PHQ-8 >= 10). You see the transcript "
    "and both explanations (A and B). Some explanations cite numbered labelled examples you cannot see; ignore those "
    "references. Decide which decision is better supported by the transcript, which evidence is decisive, and what "
    "the weaker explanation gets wrong or overlooks. Reply with JSON only: "
    '{"better":"A"|"B"|"unclear","confidence":1-5,"decisive_evidence":"...","weaker_misses":"...",'
    '"why":"2-3 sentences"}')


def jparse(t):
    return json.loads(re.search(r"\{.*\}", t, re.S).group(0))


def cached(path, key, fn):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    if key in done:
        return done[key]
    r = {"key": key, **fn()}
    with path.open("a") as f:
        f.write(json.dumps(r) + "\n")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--i-confirm-daic-transfer-approved", action="store_true")
    a = ap.parse_args()
    if not a.i_confirm_daic_transfer_approved:
        sys.exit("Refusing to send DAIC data without --i-confirm-daic-transfer-approved.")
    _, z = load_runs(f"z={RUNS[Z]}")
    _, m = load_runs(f"m={RUNS[M]}")
    ids = sorted(set(z) & set(m))
    runs = {"0-shot": z, "142-shot": m}
    lab = lambda p: "Depressed" if p == 1 else "Non-depressed"

    # --- OZY-175 coding
    def code(run, s):
        R = runs[run][s]
        prompt = f"Decision: {lab(R['pred'])}\n\nExplanation:\n{R.get('explanation') or ''}"
        def fn():
            o = jparse(call(prompt, a.model, a.effort, CODE_SYS))
            return {"run": run, "subject": s, "pred": R["pred"], "label": R["label"], **o}
        return cached(a.out / "coding.jsonl", f"{run}|{s}", fn)
    jobs = [(r, s) for r in runs for s in ids]
    with ThreadPoolExecutor(a.workers) as ex:
        coded = list(ex.map(lambda j: code(*j), jobs))

    # --- OZY-176 conflicts
    flips = [s for s in ids if z[s]["pred"] != m[s]["pred"]]
    tx = transcripts(a.manifest, set(flips))
    def judge(s, order):
        A, B = (z[s], m[s]) if order == "ab" else (m[s], z[s])
        prompt = (f"## Participant transcript\n\n{tx[s]}\n\n## Explanation A (decision: {lab(A['pred'])})\n\n"
                  f"{A.get('explanation') or ''}\n\n## Explanation B (decision: {lab(B['pred'])})\n\n{B.get('explanation') or ''}")
        def fn():
            o = jparse(call(prompt, a.model, a.effort, CONF_SYS))
            better = {"A": "0-shot" if order == "ab" else "142-shot",
                      "B": "142-shot" if order == "ab" else "0-shot"}.get(o.get("better"), "unclear")
            return {"subject": s, "order": order, "better_run": better, **o}
        return cached(a.out / "conflicts.jsonl", f"{s}|{order}", fn)
    with ThreadPoolExecutor(a.workers) as ex:
        conf = list(ex.map(lambda j: judge(*j), [(s, o) for s in flips for o in ("ab", "ba")]))

    # --- OZY-175 summaries (one per run)
    def summ(run):
        blocks = []
        for c in coded:
            if c["run"] != run:
                continue
            rows = "\n".join(f"- {e['theme']} | {e['stance']} | {e['supports']} | {e['weight']} | {e.get('note', '')}"
                             for e in c["evidence"])
            blocks.append(f"Subject (decision {lab(c['pred'])}):\n{rows}")
        return cached(a.out / "summary.jsonl", run, lambda: {"text": call("\n\n".join(blocks), a.model, a.effort, SUM_SYS)})
    sums = {r: summ(r)["text"] for r in runs}

    # --- report
    L = ["# DAIC decision patterns and conflicting cases — Claude Opus 5.5 (OZY-175, OZY-176)", "",
         f"DAIC official test n={len(ids)}; Qwen3.8-27B explanations, zero-shot vs 142-shot, same prompt. "
         f"Coder/judge: {a.model}, effort {a.effort}. Coding sees only the explanation; conflict judge sees transcript "
         "+ both explanations, gold hidden, both A/B orders.", "",
         "## OZY-175 — main evidence by decision (% of explanations using the theme as 'main' evidence)", "",
         "| Theme | 0-shot Dep | 0-shot Non-dep | 142-shot Dep | 142-shot Non-dep |", "|---|---|---|---|---|"]
    n = Counter((c["run"], c["pred"]) for c in coded)
    use = defaultdict(set)
    stance = defaultdict(Counter)
    for c in coded:
        for e in c["evidence"]:
            if e.get("weight") == "main":
                use[(c["run"], c["pred"], e["theme"])].add(c["subject"])
                stance[(c["run"], c["pred"], e["theme"])][e.get("stance")] += 1
    for t in THEMES:
        cells = []
        for r in runs:
            for p in (1, 0):
                k = len(use[(r, p, t)])
                st = stance[(r, p, t)]
                cells.append(f"{100 * k / n[(r, p)]:.0f}" + (f" ({st['present']}+/{st['absent']}−)" if k else ""))
        if any(len(use[(r, p, t)]) for r in runs for p in (1, 0)):
            L.append(f"| {t} | " + " | ".join(cells) + " |")
    L.append("| n decisions | " + " | ".join(str(n[(r, p)]) for r in runs for p in (1, 0)) + " |")
    L += ["", "(k+/k−) = how often the theme was cited as present vs absent.", "", "Decisive theme (most common, per run × decision):", ""]
    for r in runs:
        for p in (1, 0):
            dc = Counter(c.get("decisive_theme") for c in coded if c["run"] == r and c["pred"] == p).most_common(3)
            L.append(f"- {r}, {lab(p)}: " + ", ".join(f"{t} {k}" for t, k in dc))
    for r in runs:
        L += ["", f"### Opus summary — {r}", "", sums[r].strip()]
    L += ["", f"## OZY-176 — conflicting decisions ({len(flips)} of {len(ids)})", "",
          "| Subject | Gold | 0-shot | 142-shot | Opus prefers (AB / BA) | Agreed pick right? | Decisive evidence (AB order) |",
          "|---|---|---|---|---|---|---|"]
    by = defaultdict(dict)
    for c in conf:
        by[c["subject"]][c["order"]] = c
    for s in flips:
        ab, ba = by[s]["ab"], by[s]["ba"]
        pick = ab["better_run"] if ab["better_run"] == ba["better_run"] else "split"
        right = "–" if pick in ("split", "unclear") else ("yes" if runs[pick][s]["pred"] == z[s]["label"] else "no")
        L.append(f"| {s} | {lab(z[s]['label'])} | {lab(z[s]['pred'])} | {lab(m[s]['pred'])} | "
                 f"{ab['better_run']} / {ba['better_run']} | {right} | {ab.get('decisive_evidence', '').replace('|', '/')} |")
    L += ["", "### Why (Opus, AB order)", ""]
    for s in flips:
        ab = by[s]["ab"]
        L.append(f"- **{s}** — {ab.get('why', '').strip()} Weaker one misses: {ab.get('weaker_misses', '').strip()}")
    (a.out / "REPORT.md").write_text("\n".join(L) + "\n")
    (a.out / "run_info.json").write_text(json.dumps({"model": a.model, "effort": a.effort, "runs": {Z: RUNS[Z], M: RUNS[M]},
                                                     "manifest": str(a.manifest), "themes": THEMES}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
