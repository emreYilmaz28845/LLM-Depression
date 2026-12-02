"""OZY-175 / OZY-176 (DAIC official test 47, Qwen3.8 zero-shot vs 142-shot).

OZY-175: which themes the explanation names, split by the model's decision (depressed / non-depressed), per run.
OZY-176: subjects where zero-shot and 142-shot disagree: which run is right, and how the two explanations differ
(themes, transcript quotes, example citations, length). Deterministic, no model calls, aggregates + per-case feature
rows only (no transcript or explanation text). Reuses the theme regexes of explanation_compare.py.
"""
import json
import re
import sys
from pathlib import Path

_SRC = (Path(__file__).parent / "explanation_compare.py").read_text()
_NS = {}
exec(_SRC[:_SRC.index("def feats(")], _NS)  # theme lexicon, quote regex, loader only (no CLI side effects)
DOMAINS, QUOTE, load = _NS["DOMAINS"], _NS["QUOTE"], _NS["load"]

CITE = re.compile(r"\bexample\s*#?\s*\d+|\bparticipant\s+[A-Z]?\d{3}\b", re.I)
RUNS = json.loads((Path(__file__).parent / "runs_shot_curve.json").read_text())
DIRS = {r["name"]: r["dir"] for r in RUNS}
Z, M = "Qwen3.8 0-shot (v3 twin)", "Qwen3.8 142-shot"


def themes(t):
    t = t.lower()
    return {k for k, rx in DOMAINS.items() if re.search(rx, t)}


def pct(a, b):
    return f"{100 * a / b:.0f}" if b else "–"


def main(out):
    z, m = load(DIRS[Z]), load(DIRS[M])
    ids = sorted(set(z) & set(m))
    L = ["# DAIC decision patterns (OZY-175) and conflicting cases (OZY-176)", "",
         f"DAIC official test, n={len(ids)}. Qwen3.8-27B, same advisor prompt; zero-shot vs 142-shot. "
         "Themes = keyword match on the explanation (same lexicon as explanation_compare.py). Deterministic.", "",
         "## OZY-175 — themes named, by decision (% of explanations)", "",
         "| Theme | 0-shot Dep | 0-shot Non-dep | 142-shot Dep | 142-shot Non-dep |", "|---|---|---|---|---|"]
    groups = {}
    for name, R in ((Z, z), (M, m)):
        for p in (1, 0):
            groups[(name, p)] = [themes(R[i].get("explanation") or "") for i in ids if R[i]["pred"] == p]
    for k in DOMAINS:
        cells = [pct(sum(k in s for s in groups[(n, p)]), len(groups[(n, p)])) for n in (Z, M) for p in (1, 0)]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("| n decisions | " + " | ".join(str(len(groups[(n, p)])) for n in (Z, M) for p in (1, 0)) + " |")

    flips = [i for i in ids if z[i]["pred"] != m[i]["pred"]]
    L += ["", f"## OZY-176 — conflicting decisions ({len(flips)} of {len(ids)})", "",
          "| Subject | Gold | 0-shot | 142-shot | Right | Themes only in 0-shot | Themes only in 142-shot | Quotes 0/142 | Citations 142 | Words 0/142 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    win = {"0-shot": 0, "142-shot": 0}
    for i in flips:
        a, b = z[i].get("explanation") or "", m[i].get("explanation") or ""
        ta, tb = themes(a), themes(b)
        right = "0-shot" if z[i]["pred"] == z[i]["label"] else "142-shot"
        win[right] += 1
        L.append(f"| {i} | {z[i]['label']} | {z[i]['pred']} | {m[i]['pred']} | {right} | "
                 f"{', '.join(sorted(ta - tb)) or '–'} | {', '.join(sorted(tb - ta)) or '–'} | "
                 f"{len(QUOTE.findall(a))}/{len(QUOTE.findall(b))} | {len(CITE.findall(b))} | {len(a.split())}/{len(b.split())} |")
    agree = [i for i in ids if z[i]["pred"] == m[i]["pred"]]
    L += ["", f"Right in conflicts: 0-shot {win['0-shot']}, 142-shot {win['142-shot']}. "
          f"When both agree ({len(agree)}): accuracy {pct(sum(z[i]['pred'] == z[i]['label'] for i in agree), len(agree))}%."]
    Path(out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/papermaxxing/DAIC_DECISION_PATTERNS.md")
