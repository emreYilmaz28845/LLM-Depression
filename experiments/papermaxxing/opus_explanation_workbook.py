"""Build the DAIC explanation + Opus analysis workbook (xlsx) for review (DAIC test 47 only).
Sheets: Summary (1 row/subject), Evidence (OZY-175 coding), Claims (claim verification), Conflicts (OZY-176),
Opus summaries, Transcripts (participant side). Reads cached Opus outputs; no model calls.
Usage: python experiments/papermaxxing/opus_explanation_workbook.py --manifest M --out OUT.xlsx
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

HERE = Path(__file__).parent
RUNS = {r["name"]: r["dir"] for r in json.loads((HERE / "runs_shot_curve.json").read_text())}
NAMES = {"0-shot": "Qwen3.8 0-shot (v3 twin)", "142-shot": "Qwen3.8 142-shot"}
JKEY = {"0-shot": "n0", "142-shot": "n142"}
CRIT = ["grounding", "clinical_relevance", "specificity", "coherence", "unsupported_claims"]
lab = lambda p: "Depressed" if p == 1 else "Non-depressed"
PHQ = {}
gold = lambda s, p: f"{lab(p)} (PHQ-8 = {PHQ[s]}; cut-off >= 10)" if s in PHQ else lab(p)


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def sheet(wb, title, header, rows, widths, wrap=()):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths):
        ws.column_dimensions[ws.cell(1, i + 1).column_letter].width = w
    for col in wrap:
        for c in ws[ws.cell(1, col).column_letter][1:]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scores", type=Path, help="DAIC full_test_split.csv (Participant_ID, PHQ_Binary, PHQ8_Score)")
    a = ap.parse_args()
    if a.scores:
        import csv
        for r in csv.DictReader(a.scores.open()):
            if r.get("Participant_ID"):
                PHQ[r["Participant_ID"].strip()] = int(r["PHQ8_Score"])
    runs = {k: {r["subject_id"]: r for r in jl(Path(RUNS[v]) / "responses.jsonl")} for k, v in NAMES.items()}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())), key=int)
    coding = {(c["run"], c["subject"]): c for c in jl("outputs/opus_patterns/coding.jsonl")}
    claims = {(c["run"], c["subject"]): c for c in jl("outputs/opus_claims_v2/claims.jsonl")}
    conf = defaultdict(dict)
    for c in jl("outputs/opus_patterns/conflicts.jsonl"):
        conf[c["subject"]][c["order"]] = c
    sums = {s["key"]: s["text"] for s in jl("outputs/opus_patterns/summary.jsonl")}
    bal = {s["key"]: s["text"] for s in jl("outputs/opus_patterns/summary_balanced.jsonl")} \
        if Path("outputs/opus_patterns/summary_balanced.jsonl").exists() else {}
    judge = defaultdict(lambda: defaultdict(list))
    pref = defaultdict(list)
    for j in jl("outputs/judge/n0_vs_n142/judgements.jsonl"):
        for run, k in JKEY.items():
            for c in CRIT:
                judge[j["subject_id"]][(run, c)].append(j["scores"][k][c])
        pref[j["subject_id"]].append(j["preferred"])
    tx = {}
    for line in a.manifest.read_text().splitlines():
        r = json.loads(line)
        if str(r["subject_id"]) in ids:
            tx.setdefault(str(r["subject_id"]), r["full_participant_transcript"].strip())

    wb = Workbook()
    wb.remove(wb.active)
    rows = []
    for s in ids:
        z, m = runs["0-shot"][s], runs["142-shot"][s]
        bad = lambda run: sum(cl["verdict"] in ("unsupported", "contradicted") for cl in claims[(run, s)]["claims"])
        mean = lambda run, c: round(sum(judge[s][(run, c)]) / len(judge[s][(run, c)]), 1) if judge[s][(run, c)] else None
        p = pref[s]
        jp = {"n0": "0-shot", "n142": "142-shot"}.get(p[0], p[0]) if len(set(p)) == 1 and p else "split"
        rows.append([s, gold(s, z["label"]), lab(z["pred"]), "✓" if z["pred"] == z["label"] else "✗",
                     lab(m["pred"]), "✓" if m["pred"] == m["label"] else "✗",
                     "yes" if z["pred"] != m["pred"] else "",
                     z.get("explanation"), m.get("explanation"),
                     coding[("0-shot", s)].get("decisive_theme"), coding[("142-shot", s)].get("decisive_theme"),
                     bad("0-shot"), len(claims[("0-shot", s)]["claims"]), bad("142-shot"), len(claims[("142-shot", s)]["claims"]),
                     *[mean("0-shot", c) for c in CRIT[:4]], *[mean("142-shot", c) for c in CRIT[:4]], jp])
    sheet(wb, "Summary",
          ["Subject", "Gold", "0-shot decision", "0-shot ok", "142-shot decision", "142-shot ok", "Conflict",
           "0-shot explanation", "142-shot explanation", "Opus decisive theme 0-shot", "Opus decisive theme 142-shot",
           "Bad claims 0-shot (count)", "Claims 0-shot (count)", "Bad claims 142-shot (count)", "Claims 142-shot (count)",
           *[f"Judge {c} 0-shot (1-5)" for c in CRIT[:4]], *[f"Judge {c} 142-shot (1-5)" for c in CRIT[:4]], "Judge prefers (both orders)"],
          rows, [8, 13, 13, 6, 13, 6, 8, 70, 70, 22, 22, 8, 8, 8, 8] + [9] * 8 + [12], wrap=(8, 9))

    ev = [[c["subject"], c["run"], lab(c["pred"]), "✓" if c["pred"] == c["label"] else "✗", e.get("theme"), e.get("stance"),
           e.get("supports"), e.get("weight"), e.get("note")]
          for s in ids for run in NAMES for c in [coding[(run, s)]] for e in c["evidence"]]
    sheet(wb, "Evidence (OZY-175)", ["Subject", "Run", "Model decision", "Decision ok", "Theme", "Present/absent (per explanation)",
                                     "Used to support", "Main/minor", "Opus note: what the EXPLANATION says (not checked against transcript)"], ev, [8, 9, 13, 6, 30, 10, 13, 9, 60])

    cl = [[c["subject"], c["run"], lab(c["pred"]), "✓" if c["pred"] == c["label"] else "✗", x.get("claim"), x.get("verdict"), x.get("evidence"), x.get("reason")]
          for s in ids for run in NAMES for c in [claims[(run, s)]] for x in c["claims"]]
    sheet(wb, "Claims", ["Subject", "Run", "Model decision", "Decision ok", "Claim (Opus paraphrase)", "Opus verdict",
                         "Transcript evidence (Opus quote)", "Opus reason"],
          cl, [8, 9, 13, 6, 60, 14, 60, 60], wrap=(5, 7, 8))

    cr = []
    for s in [s for s in ids if runs["0-shot"][s]["pred"] != runs["142-shot"][s]["pred"]]:
        ab, ba = conf[s]["ab"], conf[s]["ba"]
        pick = ab["better_run"] if ab["better_run"] == ba["better_run"] else "split"
        right = "" if pick == "split" else ("yes" if runs[pick][s]["pred"] == runs[pick][s]["label"] else "no")
        cr.append([s, gold(s, runs["0-shot"][s]["label"]), lab(runs["0-shot"][s]["pred"]), lab(runs["142-shot"][s]["pred"]),
                   runs["0-shot"][s].get("explanation"), runs["142-shot"][s].get("explanation"),
                   ab["better_run"], ba["better_run"], right, ab.get("confidence"),
                   ab.get("decisive_evidence"), ab.get("weaker_misses"), ab.get("why"),
                   *([ba.get("decisive_evidence"), ba.get("weaker_misses"), ba.get("why")] if pick == "split" else ["", "", ""])])
    sheet(wb, "Conflicts (OZY-176)", ["Subject", "Gold", "0-shot", "142-shot", "0-shot explanation", "142-shot explanation",
                                      "Opus pick (AB)", "Opus pick (BA)", "Agreed pick right?", "Opus confidence (1-5)",
                                      "Decisive evidence", "Weaker one misses", "Why", "Decisive evidence (BA, only if split)",
                                      "Weaker one misses (BA, only if split)", "Why (BA, only if split)"],
          cr, [8, 13, 13, 13, 60, 60, 12, 12, 10, 8, 60, 60, 60, 60, 60, 60], wrap=(5, 6, 11, 12, 13, 14, 15, 16))

    sheet(wb, "Opus summaries", ["Run", "Balanced summary (strengths + weaknesses)",
                                 "Weaknesses-only summary (prompt asked only for shortcuts/weaknesses)"],
          [[k, bal.get(k, ""), sums[k]] for k in NAMES], [10, 100, 100], wrap=(2, 3))
    sheet(wb, "Transcripts", ["Subject", "Participant transcript"], [[s, tx[s]] for s in ids], [8, 150], wrap=(2,))
    wb.save(a.out)
    print(a.out, len(rows), len(ev), len(cl), len(cr))


if __name__ == "__main__":
    main()
