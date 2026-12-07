"""How do Qwen3.8 explanations change with the number of labelled examples (DAIC official test 47)?

Compares runs that differ only in shot count (same v3_advisor prompt family, greedy decoding) on the same subjects:
decision flips vs the zero-shot run (exact McNemar), per-subject explanation change (TF-IDF cosine to the zero-shot
explanation of the same subject, against a different-subject baseline), and per-subject paired features
(words, PHQ-8 symptom domains named, transcript quotes, example citations) with exact Wilcoxon signed-rank tests.
Deterministic, read-only, no model calls. Prints only aggregates (no transcript or explanation text).
Usage: python experiments/papermaxxing/explanation_compare.py NAME=DIR ... --base NAME --out OUT.md
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer

# PHQ-8 domains + two non-PHQ themes; word-boundary regexes on lower-cased explanation text.
DOMAINS = {
    "anhedonia": r"anhedoni|interest|pleasure|enjoy|hobb|motivat",
    "low mood": r"\bsad|depress(ed|ive) mood|low mood|hopeless|down\b|despair|cry|tear|empt(y|iness)",
    "sleep": r"sleep|insomnia|\bwak(e|ing)|tired at night|nightmare",
    "fatigue": r"fatigue|tired|energy|exhaust",
    "appetite": r"appetite|eat(ing)?\b|weight|food",
    "worthlessness": r"worthless|failure|guilt|self-(esteem|worth|blame)|regret|ashamed|shame",
    "concentration": r"concentrat|focus|attention|distract",
    "psychomotor": r"psychomotor|slow(ed)?\b|restless|fidget|agitat",
    "diagnosis/therapy history": r"diagnos|therap|counsel|medicat|psychiatr|ptsd|treat",
    "protective factors": r"support(ive)?\b|positive|optimis|resilien|coping|cope|satisf|content",
}
QUOTE = re.compile(r"'[^']{3,}'|\"[^\"]{3,}\"|“[^”]{3,}”")


def load(d):
    rows = [json.loads(x) for x in (Path(d) / "responses.jsonl").read_text().splitlines() if x.strip()]
    return {r["subject_id"]: r for r in rows}


def feats(r):
    t = (r.get("explanation") or "").lower()
    return {"words": len(t.split()),
            "PHQ-8 domains named": sum(bool(re.search(p, t)) for k, p in DOMAINS.items() if k not in
                                       ("diagnosis/therapy history", "protective factors")),
            "transcript quotes": len(QUOTE.findall(r.get("explanation") or "")),
            "examples cited": len(r.get("cited_examples") or [])}


def p_fmt(p):
    return "–" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def wil(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    if not np.any(d):
        return None
    return float(wilcoxon(a, b, zero_method="wilcox", method="auto").pvalue)


ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--base", required=True)
ap.add_argument("--title", default="DAIC official test")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
runs = {}
for spec in a.runs:
    name, d = spec.split("=", 1)
    runs[name] = load(d)
subs = sorted(set.intersection(*[set(r) for r in runs.values()]))
base = runs[a.base]
gold = {s: int(base[s]["label"]) for s in subs}
out = [f"# Qwen3.8 explanations by shot count ({a.title}, n={len(subs)} subjects in every run)\n",
       "Same prompt family, greedy decoding; only the number of labelled examples changes. "
       f"Reference run for flips and similarity: `{a.base}`. p-values are exact two-sided paired tests "
       "(McNemar for decisions, Wilcoxon signed-rank for per-subject features), uncorrected.\n"]

# 1. decisions
out += ["## 1. Decisions\n", "| Run | correct | flips vs base | flips that fix an error | flips that add an error | McNemar p |",
        "|---|---|---|---|---|---|"]
for n, r in runs.items():
    pred = {s: int(r[s]["pred"]) for s in subs}
    bp = {s: int(base[s]["pred"]) for s in subs}
    flips = [s for s in subs if pred[s] != bp[s]]
    fix = sum(pred[s] == gold[s] for s in flips)
    hurt = len(flips) - fix
    p = binomtest(fix, fix + hurt, 0.5).pvalue if flips else None
    out.append(f"| {n} | {sum(pred[s] == gold[s] for s in subs)}/{len(subs)} | {len(flips)} | {fix} | {hurt} | {p_fmt(p)} |")

# 2. how much the explanation text changes for the same subject
names = list(runs)
docs = [(runs[n][s].get("explanation") or "") for n in names for s in subs]
X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(docs)
idx = {(n, s): i for i, (n, s) in enumerate((n, s) for n in names for s in subs)}
out += ["\n## 2. How much the explanation changes (TF-IDF cosine to the base run)\n",
        "Same subject = the base run's explanation for the same person. Different subject = mean cosine to the base "
        "run's explanations of all other people (what 'unrelated' looks like).\n",
        "| Run | same subject, median [IQR] | different subject, median | same-label decision, median | flipped decision, median |",
        "|---|---|---|---|---|"]
for n in names:
    if n == a.base:
        continue
    same, diff, keep, flip = [], [], [], []
    for s in subs:
        v = X[idx[(n, s)]]
        c = float((v @ X[idx[(a.base, s)]].T).toarray()[0, 0])
        same.append(c)
        others = [float((v @ X[idx[(a.base, t)]].T).toarray()[0, 0]) for t in subs if t != s]
        diff.append(np.mean(others))
        (keep if int(runs[n][s]["pred"]) == int(base[s]["pred"]) else flip).append(c)
    q1, md, q3 = np.percentile(same, [25, 50, 75])
    out.append(f"| {n} | {md:.2f} [{q1:.2f}, {q3:.2f}] | {np.median(diff):.2f} | {np.median(keep):.2f} | "
               f"{(f'{np.median(flip):.2f} (n={len(flip)})' if flip else '–')} |")

# 3. paired per-subject features
F = {n: {s: feats(runs[n][s]) for s in subs} for n in names}
keys = list(next(iter(F[a.base].values())))
out += ["\n## 3. What the explanations contain (per-subject mean; p = paired Wilcoxon vs base)\n",
        "| Run | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
for n in names:
    cells = []
    for k in keys:
        vals = [F[n][s][k] for s in subs]
        m = np.mean(vals)
        if n == a.base:
            cells.append(f"{m:.1f}")
        else:
            cells.append(f"{m:.1f} (p {p_fmt(wil([F[a.base][s][k] for s in subs], vals))})")
    out.append(f"| {n} | " + " | ".join(cells) + " |")

# 4. themes
out += ["\n## 4. Share of explanations that name each theme\n", "| Theme | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names)]
for k, p in DOMAINS.items():
    cells = [f"{sum(bool(re.search(p, (runs[n][s].get('explanation') or '').lower())) for s in subs) / len(subs):.0%}"
             for n in names]
    out.append(f"| {k} | " + " | ".join(cells) + " |")

a.out.write_text("\n".join(out) + "\n")
print("\n".join(out))
