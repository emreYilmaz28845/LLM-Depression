"""DAIC 5-fold CV over all 189 subjects (train + dev + official test), stratified by PHQ-8 binary label, seed 100.

Approved by Cenk Hoca 2026-12-07 (report official test 47 + 5-fold CV 189). Same format as splits_harmonized
(*_folds.json: fold -> outer_train_subject_ids / final_eval_subject_ids). For many-shot, a fold's shots are its
outer_train subjects (~151) and its targets are final_eval (~38). Deterministic: labels from the AVEC2017 CSVs.
"""
import csv
import json
from pathlib import Path

import numpy as np

META = Path("/home/emre/Projects/AudioLLM/LLM-Depression/docs/advisor_metadata_package_20260912/02_source_metadata/DAIC-WOZ")
OUT = Path(__file__).resolve().parents[2] / "outputs/splits_daic_cv5/daic_cv5_seed100_folds.json"
SEED, K = 100, 5

lab = {}
for f, col in (("train_split_Depression_AVEC2017 (1).csv", "PHQ8_Binary"), ("dev_split_Depression_AVEC2017.csv", "PHQ8_Binary"),
               ("full_test_split (1).csv", "PHQ_Binary")):
    for r in csv.DictReader(open(META / f)):
        lab[r["Participant_ID"]] = int(r[col])
assert len(lab) == 189, len(lab)

rng = np.random.default_rng(SEED)
fold_of = {}
for c in (0, 1):
    ids = sorted((s for s in lab if lab[s] == c), key=int)
    ids = [ids[i] for i in rng.permutation(len(ids))]
    for i, s in enumerate(ids):
        fold_of[s] = i % K
allids = sorted(lab, key=int)
folds = {str(k): {"outer_train_subject_ids": [s for s in allids if fold_of[s] != k],
                  "final_eval_subject_ids": [s for s in allids if fold_of[s] == k]} for k in range(K)}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(folds, indent=1) + "\n")
for k in range(K):
    ev = folds[str(k)]["final_eval_subject_ids"]
    print(f"fold {k}: eval {len(ev)} ({sum(lab[s] for s in ev)} depressed), train {len(folds[str(k)]['outer_train_subject_ids'])}")
print("depressed total", sum(lab.values()), "->", OUT)
