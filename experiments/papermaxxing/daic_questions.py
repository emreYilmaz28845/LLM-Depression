"""OZY-173: the interviewer (Ellie) questions in DAIC-WOZ, how often each is asked, and how often by label.

Reads the 189 raw *_TRANSCRIPT.csv files (Ellie rows only; participant speech is never printed). Newer transcripts
write Ellie turns as "code (text)", older ones as plain text; both are normalised to the text. A turn counts as a
question when it starts with a question word or a request ("tell me ...", "can you ..."); backchannels (okay, mhm,
that's great, ...) are dropped. Clinical = asks about diagnosis, therapy, mood, sleep or other PHQ-8 symptoms.
Labels come from the DAIC manifest used by the many-shot runs (label = PHQ-8 >= 10).
Deterministic, no model calls.
Usage: python experiments/papermaxxing/daic_questions.py --transcripts DIR --manifest daic_manifest.jsonl --out OUT.md
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

CODE = re.compile(r"^(\S+)\s+\((.*)\)\s*$")
QSTART = re.compile(r"^(what|whats|what's|how|why|when|where|who|whos|who's|which|do|did|does|are|is|was|were|have|has|"
                    r"had|can|could|would|will|tell me|i'd love to hear|describe|so how|so what|and how|and what|"
                    r"so do|so are|so have|so you|is there|are there)\b")
# Phrases that end a question in DAIC even if they don't start like one (e.g. the fish-tank and shoes openers).
QEND = re.compile(r"(what do you do to relax|do you travel a lot|are you ok with this)$")
CLINICAL = {
    "diagnosis / therapy": r"diagnos|p_t_s_d|ptsd|therap|treatment|medication|counsel|seek help|get help",
    "mood / feelings": r"feel(ing)? lately|been feeling|felt really happy|depress|mood|down|sad|feeling tense|"
                       r"changes in your behavior",
    "sleep": r"sleep",
    "energy / fatigue": r"tired|energy|exhaust",
    "self-worth / guilt": r"regret|proud|wish you could change about yourself|guilt|erase from your memory",
    "anger / control": r"temper|argued|angry|annoy",
}


def norm(text):
    text = text.strip().lower()
    m = CODE.match(text)
    if m:
        text = m.group(2)
    return re.sub(r"\s+", " ", text).strip()


def is_question(t):
    return bool(QSTART.match(t) or QEND.search(t)) and len(t.split()) >= 3


def clinical(t):
    return ", ".join(k for k, p in CLINICAL.items() if re.search(p, t)) or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    label, split = {}, {}
    for line in a.manifest.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            label[str(r["subject_id"])] = int(r["label"])
            split[str(r["subject_id"])] = str(r["split_original"])
    asked = defaultdict(set)          # question -> subjects
    first_pos = defaultdict(list)     # question -> relative position of first ask (0 = start, 1 = end)
    per_subject_q = {}
    per_subject_clin = {}
    coded = {}                        # subject -> transcript uses the newer "code (text)" Ellie format
    files = sorted(a.transcripts.glob("*_TRANSCRIPT.csv"))
    for f in files:
        sid = f.name.split("_")[0]
        if sid not in label:
            continue
        with f.open(newline="", encoding="utf-8", errors="replace") as fh:
            rows = [r for r in csv.DictReader(fh, delimiter="\t") if (r.get("speaker") or "").strip().lower() == "ellie"]
        coded[sid] = sum(bool(CODE.match((r.get("value") or "").strip())) for r in rows) > len(rows) / 2
        qs = [norm(r.get("value") or "") for r in rows]
        qs = [q for q in qs if is_question(q)]
        seen = {}
        for i, q in enumerate(qs):
            seen.setdefault(q, i / max(len(qs) - 1, 1))
        for q, pos in seen.items():
            asked[q].add(sid)
            first_pos[q].append(pos)
        per_subject_q[sid] = len(qs)
        per_subject_clin[sid] = sum(bool(clinical(q)) for q in qs)

    subs = sorted(per_subject_q)
    n = len(subs)
    n_dep = sum(label[s] for s in subs)
    n_non = n - n_dep
    assert n == 189, n

    def pct(sset, lab, fmt=None):
        pool = [s for s in subs if label[s] == lab and (fmt is None or coded[s] == fmt)]
        return 100 * sum(s in sset for s in pool) / len(pool)

    def fmt_counts(fmt):
        pool = [s for s in subs if coded[s] == fmt]
        return len(pool), sum(label[s] for s in pool)

    common = sorted(((q, s) for q, s in asked.items() if len(s) >= 10), key=lambda x: -len(x[1]))
    rare = [q for q, s in asked.items() if len(s) < 10]
    csv_path = a.out.with_suffix(".csv")
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["question", "subjects_asked", "pct_all", "pct_depressed", "pct_non_depressed",
                    "median_first_position", "clinical_topic"])
        for q, s in sorted(asked.items(), key=lambda x: -len(x[1])):
            fp = sorted(first_pos[q])[len(first_pos[q]) // 2]
            w.writerow([q, len(s), round(100 * len(s) / n, 1), round(pct(s, 1), 1), round(pct(s, 0), 1),
                        round(fp, 2), clinical(q)])

    def mean(xs):
        return sum(xs) / len(xs)

    L = [f"# DAIC-WOZ interviewer questions (OZY-173)", "",
         f"Source: {len(files)} raw transcripts, Ellie turns only; labels from the many-shot DAIC manifest "
         f"({n} subjects, {n_dep} depressed). Script: `experiments/papermaxxing/daic_questions.py`; "
         f"full list: `{csv_path.name}`.", "",
         "## Summary", "",
         "| | Depressed | Non-depressed |", "|---|---|---|",
         f"| Questions per interview (mean) | {mean([per_subject_q[s] for s in subs if label[s]]):.1f} | "
         f"{mean([per_subject_q[s] for s in subs if not label[s]]):.1f} |",
         f"| Clinical questions per interview (mean) | {mean([per_subject_clin[s] for s in subs if label[s]]):.1f} | "
         f"{mean([per_subject_clin[s] for s in subs if not label[s]]):.1f} |", "",
         "- **Confound: two transcript versions.** Older sessions write Ellie turns as plain text, newer ones as "
         f"'code (text)'. Old: {fmt_counts(False)[0]} subjects, {fmt_counts(False)[1]} depressed "
         f"({100 * fmt_counts(False)[1] / fmt_counts(False)[0]:.0f}%); new: {fmt_counts(True)[0]} subjects, "
         f"{fmt_counts(True)[1]} depressed ({100 * fmt_counts(True)[1] / fmt_counts(True)[0]:.0f}%). Question wording "
         "also changed between versions (e.g. 'advice ... to yourself' vs 'advice ... yourself'), so a raw "
         "depressed vs non-depressed gap can come from the version, not from the answers. The gap table below "
         "therefore also shows the gap inside the newer version only.",
         f"- Distinct question texts: {len(asked)}; asked to ≥10 subjects: {len(common)}; the other {len(rare)} "
         "are follow-ups asked to few people.", "",
         f"## Questions asked to at least 10 of {n} subjects", "",
         "Order = how often asked. 'Dep %' / 'Non-dep %' = share of depressed / non-depressed subjects who got "
         "the question. Position = where in the interview it is first asked (0 start, 1 end, median).", "",
         "| # | Question | Asked to | Dep % | Non-dep % | Position | Clinical topic |",
         "|---|---|---|---|---|---|---|"]
    for i, (q, s) in enumerate(common, 1):
        fp = sorted(first_pos[q])[len(first_pos[q]) // 2]
        L.append(f"| {i} | {q} | {len(s)} | {pct(s, 1):.0f} | {pct(s, 0):.0f} | {fp:.2f} | {clinical(q)} |")
    gap = sorted(((q, s) for q, s in asked.items() if len(s) >= 10), key=lambda x: -(pct(x[1], 1) - pct(x[1], 0)))
    L += ["", "## Questions asked much more often to one group (≥10 subjects, |gap| ≥ 15 points)", "",
          "Ellie's follow-ups depend on earlier answers, so some questions are themselves a hint of the label.", "",
          "| Question | Dep % | Non-dep % | Gap | Gap, newer version only |", "|---|---|---|---|---|"]
    for q, s in gap:
        g = pct(s, 1) - pct(s, 0)
        if abs(g) >= 15:
            gn = pct(s, 1, True) - pct(s, 0, True)
            L.append(f"| {q} | {pct(s, 1):.0f} | {pct(s, 0):.0f} | {g:+.0f} | {gn:+.0f} |")
    a.out.write_text("\n".join(L) + "\n")
    print(f"subjects {n} dep {n_dep}; distinct {len(asked)}; common {len(common)}; wrote {a.out} and {csv_path.name}")


if __name__ == "__main__":
    main()
