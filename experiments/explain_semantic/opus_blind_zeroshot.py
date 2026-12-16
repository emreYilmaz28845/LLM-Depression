"""Exploratory: Claude Opus, blind zero-shot on DAIC test 47 with a third answer "Unclear".

Same system/user text Kimi saw (v3 zero-shot), with the explanation request replaced by a label-only answer
that may be Depressed, Non-depressed or Unclear. Opus sees only the participant transcript (no label, no Kimi).
Not for the deck. DAIC only; never Turkish.

  python experiments/explain_semantic/opus_blind_zeroshot.py run
  python experiments/explain_semantic/opus_blind_zeroshot.py report
"""
import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "outputs" / "kimi_v3_zeroshot_daic" / "prompts_daic.jsonl"
RAW = ROOT / "outputs" / "explain_semantic" / "raw"
OUT = ROOT / "outputs" / "explain_semantic" / "opus_blind_zeroshot.jsonl"
OLD_TAIL = ("Explain your answer.\n\nAnswer with exactly one JSON object and nothing else, with the explanation first:\n"
            '{"explanation": "<3-6 sentences>", "label": "Depressed" or "Non-depressed"}')
NEW_TAIL = ("If the transcript does not let you decide, answer Unclear.\n\nAnswer with exactly one JSON object and nothing else:\n"
            '{"label": "Depressed" or "Non-depressed" or "Unclear"}')
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": ["Depressed", "Non-depressed", "Unclear"]}},
          "required": ["label"]}


def call(system, user, retries=3):
    cmd = ["claude", "-p", "--model", "opus", "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence", "--system-prompt", system, "--output-format", "json",
           "--json-schema", json.dumps(SCHEMA)]
    last = None
    for _ in range(retries):
        p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=600, cwd="/tmp")
        try:
            out = json.loads(p.stdout)
            so = out.get("structured_output") or json.loads(out["result"])
            return {"label": so["label"], "cost_usd": out.get("total_cost_usd"), "model": list(out.get("modelUsage", {}))}
        except Exception as e:  # noqa: BLE001
            last = f"{e}: {p.stdout[:300]} {p.stderr[:300]}"
    raise RuntimeError(last)


def run(workers):
    P = [json.loads(l) for l in open(PROMPTS)]
    assert len(P) == 47
    done = {json.loads(l)["subject_id"] for l in open(OUT)} if OUT.exists() else set()
    todo = [p for p in P if str(p["subject_id"]) not in done]

    def one(p):
        assert p["system"].endswith(OLD_TAIL)
        system = p["system"][: -len(OLD_TAIL)] + NEW_TAIL
        return {"subject_id": str(p["subject_id"]), **call(system, p["user"])}

    with cf.ThreadPoolExecutor(workers) as ex, open(OUT, "a") as f:
        for n, r in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(n, r["subject_id"], r["label"], flush=True)


def report():
    P = {str(p["subject_id"]): p for p in map(json.loads, open(PROMPTS))}
    O = {r["subject_id"]: r for r in map(json.loads, open(OUT))}
    E = {str(r["subject_id"]): r["pred"] for r in map(json.loads, open(RAW / "kimi_daiczs_explain.jsonl"))}
    D = {str(r["subject_id"]): r["pred"] for r in map(json.loads, open(RAW / "kimi_daiczs_decide.jsonl"))}
    lab = lambda x: "Depressed" if int(x) else "Non-depressed"
    tab = Counter((lab(P[s]["label"]), O[s]["label"]) for s in P)
    dec = [s for s in P if O[s]["label"] != "Unclear"]
    y = [int(P[s]["label"]) for s in dec]
    yh = [int(O[s]["label"] == "Depressed") for s in dec]
    # Unclear counted as Non-depressed (conservative) for a full-47 macro-F1.
    yall = [int(P[s]["label"]) for s in P]
    yh_non = [int(O[s]["label"] == "Depressed") for s in P]
    flips = {s: {"true": lab(P[s]["label"]), "kimi_label_only": lab(D[s]), "kimi_explain": lab(E[s]),
                 "opus_blind": O[s]["label"], "phq8": P[s]["score"]} for s in P if D[s] != E[s]}
    res = {"true_vs_opus": {f"{a} -> {b}": n for (a, b), n in sorted(tab.items())},
           "n_unclear": sum(O[s]["label"] == "Unclear" for s in P),
           "unclear_phq8": sorted(P[s]["score"] for s in P if O[s]["label"] == "Unclear"),
           "macro_f1_decided_only": round(f1_score(y, yh, average="macro"), 4), "n_decided": len(dec),
           "macro_f1_all47_unclear_as_non": round(f1_score(yall, yh_non, average="macro"), 4),
           "kimi_flipped_cases": flips,
           "cost_usd": round(sum(r["cost_usd"] or 0 for r in O.values()), 2), "models": sorted({m for r in O.values() for m in r["model"]})}
    print(json.dumps(res, indent=2))
    (OUT.parent / "opus_blind_zeroshot_summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["run", "report"]); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); run(a.workers) if a.step == "run" else report()
