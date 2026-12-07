"""Are cited examples the most similar ones? Objective similarity check for Qwen3.8 142-shot citations (DAIC test 47).

For each explanation that cites examples, every cited example is ranked by cosine similarity to the test participant
among all 142 examples in the prompt (rank percentile: 0 = most similar, 1 = least, 0.5 = chance). Two deterministic
representations, no model calls:
  - TF-IDF of the full participant transcript (all 142 examples),
  - frozen Qwen3.8-27B transcript embeddings from the OZY-158 cache (only examples in that cache = DAIC train split).
Also reports the same for list position (percentile in prompt order) for comparison, and whether the label of the
most similar example matches the test participant's label (kNN-1 sanity check).
Prints aggregates only.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer

RUN = Path(os.environ.get("RUN", "/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-manyshot-explain/outputs/qwen_manyshot_explain/full_daic"))
CACHE = Path("/home/emre/Projects/AudioLLM/LLM-Depression/output_model/frozen_base_standalone_heads/caches/daic/text_only_native/main")
MAN = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/explanation_sheet/manifests/daic_manifest.jsonl")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "experiments/papermaxxing/CITATION_COSINE.md")

order = json.loads((RUN / "run_info.json").read_text())["example_subjects"]
resp = [json.loads(x) for x in (RUN / "responses.jsonl").read_text().splitlines() if x.strip()]
tx, lab = {}, {}
for line in MAN.read_text().splitlines():
    r = json.loads(line)
    s = str(r["subject_id"])
    tx.setdefault(s, r["full_participant_transcript"])
    lab.setdefault(s, r["label"])
tests = [r["subject_id"] for r in resp]
ids = order + tests

V = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english").fit_transform([tx[s] for s in ids])
V = V.toarray()  # rows already L2-normalised by TfidfVectorizer
tf = {s: V[i] for i, s in enumerate(ids)}

emb = {}
for part in ("outer_train", "final_eval"):
    vec = np.load(CACHE / f"{part}.npz")["vectors"]
    rows = [json.loads(x) for x in (CACHE / f"{part}_rows.jsonl").read_text().splitlines() if x.strip()]
    for r, v in zip(rows, vec):
        emb[str(r["subject_id"])] = v / np.linalg.norm(v)


def ranks(sim, pool, cited):
    srt = sorted(pool, key=lambda s: -sim[s])
    pos = {s: i / (len(pool) - 1) for i, s in enumerate(srt)}
    return [pos[c] for c in cited if c in pos], srt[0]


res = {"tfidf": [], "qwen": [], "position": []}
knn = {"tfidf": [], "qwen": []}
for r in resp:
    t = r["subject_id"]
    cited = [c["subject_id"] for c in (r.get("cited_examples") or []) if c.get("subject_id") in order]
    sims = {"tfidf": {s: float(tf[t] @ tf[s]) for s in order}}
    pool_q = [s for s in order if s in emb]
    if t in emb:
        sims["qwen"] = {s: float(emb[t] @ emb[s]) for s in pool_q}
    for k, sim in sims.items():
        pool = order if k == "tfidf" else pool_q
        rk, top = ranks(sim, pool, cited)
        res[k] += rk
        knn[k].append(lab[top] == lab[t])
    res["position"] += [order.index(c) / (len(order) - 1) for c in cited]

L = ["# Are cited examples the most similar ones? (Qwen3.8 142-shot, DAIC test 47)", "",
     "Rank percentile of each cited example among the examples in the prompt: 0 = most similar to the participant, "
     "1 = least similar, 0.5 = what random picking would give. Deterministic, no model calls.", "",
     "| Measure | Cited examples | Median rank percentile | Share in top 10% | Wilcoxon vs 0.5 (p) |", "|---|---|---|---|---|"]
names = {"tfidf": "TF-IDF cosine (transcript words, all 142 examples)",
         "qwen": "Qwen3.8 embedding cosine (only the 107 train-split examples)",
         "position": "List position (0 = first in prompt), for comparison"}
for k in ("tfidf", "qwen", "position"):
    x = np.array(res[k])
    p = wilcoxon(x - 0.5).pvalue if len(x) > 5 else float("nan")
    L.append(f"| {names[k]} | {len(x)} | {np.median(x):.2f} | {100 * np.mean(x <= 0.1):.0f}% | {p:.2g} |")
L += ["", "Most similar example has the same label as the participant (kNN-1): "
      + ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in knn.items()) + "."]
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
