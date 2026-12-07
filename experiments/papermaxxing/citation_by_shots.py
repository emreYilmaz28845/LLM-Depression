"""Papermaxxing item 5 (rest): how Qwen explanations cite labelled examples as the shot count grows.

For each run: answers citing >= 1 example, citations per answer, share of citations whose example label equals
the model's answer / the gold label, and position bias: share of citations to the first 10% of the shot list
(random expectation 10%). Deterministic, read-only.
Usage: python experiments/papermaxxing/citation_by_shots.py NAME=DIR ... --out OUT.md
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
lines = ["| Shots | answers citing | citations / citing answer | cited label = answer | cited label = gold | cites in first 10% of list | invalid cite numbers |",
         "|---|---|---|---|---|---|---|"]
for spec in a.runs:
    name, d = spec.split("=", 1)
    info = json.loads((Path(d) / "run_info.json").read_text())
    n = info["n_shots"]["max"]
    rows = [json.loads(x) for x in (Path(d) / "responses.jsonl").read_text().splitlines() if x.strip()]
    cites = [(r, c) for r in rows for c in r["cited_examples"]]
    valid = [(r, c) for r, c in cites if c["label"] is not None]
    citing = sum(bool(r["cited_examples"]) for r in rows)
    same_ans = sum((c["label"] == r["pred_text"]) for r, c in valid)
    same_gold = sum((c["label"] == ("Depressed" if r["label"] == 1 else "Non-depressed")) for r, c in valid)
    early = sum(c["number"] <= max(1, round(0.1 * n)) for _, c in valid)
    v = max(len(valid), 1)
    lines.append(f"| {name} | {citing}/{len(rows)} | {len(cites) / max(citing, 1):.1f} | {same_ans / v:.0%} | "
                 f"{same_gold / v:.0%} | {early / v:.0%} | {len(cites) - len(valid)} |")
a.out.write_text("# Qwen3.8 explanation citations by shot count (DAIC test 47)\n\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
