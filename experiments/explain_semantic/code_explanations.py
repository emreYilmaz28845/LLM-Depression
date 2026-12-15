"""Item #11: blinded LLM coding of DAIC explain-first explanations (codebook.md).

Steps:
  prepare  -> outputs/explain_semantic/items.jsonl (blinded, shuffled) + key.jsonl (private mapping)
  code     -> outputs/explain_semantic/coded_{A,B}.jsonl via `claude -p` (Opus, no tools, JSON schema)
  rerun    -> outputs/explain_semantic/coded_A_rerun.jsonl on 30 random items (self-agreement)

DAIC only. Transcripts are never read. Turkish data is out of scope by design.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "explain_semantic"
RAW = OUT / "raw"
HERE = Path(__file__).resolve().parent
SETTINGS = ["qwen_daiczs", "qwen_daic142", "kimi_daiczs"]
PHQ8 = ["anhedonia", "depressed_mood", "sleep", "fatigue", "appetite", "worthlessness_guilt", "concentration", "psychomotor"]
OTHER = ["anxiety", "trauma_ptsd", "substance_use", "suicidality", "irritability_anger", "social_isolation",
         "grief_loss", "life_stressors", "physical_health"]
PROT = ["relationships", "work_school", "interests_hobbies", "positive_mood_selfreport", "coping_help_seeking", "future_goals"]
VERDICT = re.compile(r"\b(label|classif\w*|threshold|PHQ|score of 10|at or above|non-depressed)\b|['\"]depressed['\"]", re.I)
CONCL = re.compile(r"\b(consistent|inconsistent|indicat\w*|suggest\w*|align\w*|meet\w*|criteria|point\w*|support\w*|reflect\w*|"
                   r"typical|associated|rather than|profile|evidence of|clinical\w*|syndrome|disorder|warrant\w*)\b", re.I)
DEP = re.compile(r"\bdepress\w*", re.I)
EXAMPLE = re.compile(r"\bExamples?\s+\d+(\s*(,|and|or)\s*(Example\s+)?\d+)*", re.I)


def split_sentences(t: str) -> list[str]:
    t = " ".join(t.split())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z'\"(])", t)
    return [p.strip() for p in parts if p.strip()]


def prepare() -> None:
    rows = []
    for s in SETTINGS:
        for r in map(json.loads, open(RAW / f"{s}_explain.jsonl")):
            text = EXAMPLE.sub("a reference example", r["explanation"].strip())
            sents = split_sentences(text)
            ev = [x for x in sents if not VERDICT.search(x) and not (DEP.search(x) and CONCL.search(x))]
            iid = hashlib.sha256(f"{s}|{r['subject_id']}|item11".encode()).hexdigest()[:10]
            rows.append({"item_id": iid, "setting": s, "subject_id": str(r["subject_id"]), "sentences": sents,
                         "evidence_sentences": ev, "n_removed_for_B": len(sents) - len(ev)})
    random.Random(0).shuffle(rows)
    with open(OUT / "items.jsonl", "w") as f, open(OUT / "key.jsonl", "w") as k:
        for r in rows:
            f.write(json.dumps({x: r[x] for x in ("item_id", "sentences", "evidence_sentences")}) + "\n")
            k.write(json.dumps({x: r[x] for x in ("item_id", "setting", "subject_id", "n_removed_for_B")}) + "\n")
    print(f"prepared {len(rows)} items; empty evidence for B: {sum(1 for r in rows if not r['evidence_sentences'])}")


def arr(enum):
    return {"type": "array", "items": {"type": "string", "enum": enum}}


SCHEMA_A = {
    "type": "object",
    "properties": {
        "sentence_stance": {"type": "array", "items": {"type": "object", "properties": {
            "i": {"type": "integer"}, "stance": {"type": "string", "enum": ["toward_dep", "toward_non", "neutral", "mixed"]}},
            "required": ["i", "stance"]}},
        "verdict_sentence_index": {"type": "integer"},
        "phq8_present": arr(PHQ8), "phq8_absent_cited": arr(PHQ8), "other_present": arr(OTHER),
        "clinical_history": {"type": "string", "enum": ["none", "cited_supporting_dep", "cited_but_discounted", "absence_cited_supporting_non"]},
        "temporal_framing": {"type": "string", "enum": ["current", "past_resolved", "mixed", "unclear"]},
        "situational_attribution": {"type": "boolean"},
        "protective_factors": arr(PROT),
        "protective_role": {"type": "string", "enum": ["none_listed", "mentioned_not_weighed", "counterweight_against_dep", "dismissed"]},
        "threshold_rule": {"type": "boolean"}, "core_symptom_gate": {"type": "boolean"},
        "contrastive_pivot": {"type": "string", "enum": ["none", "toward_dep", "toward_non"]},
        "hedging": {"type": "integer", "enum": [0, 1, 2]},
        "evidence_quality_comment": {"type": "boolean"},
    },
    "required": ["sentence_stance", "verdict_sentence_index", "phq8_present", "phq8_absent_cited", "other_present",
                 "clinical_history", "temporal_framing", "situational_attribution", "protective_factors",
                 "protective_role", "threshold_rule", "core_symptom_gate", "contrastive_pivot", "hedging",
                 "evidence_quality_comment"],
}
SCHEMA_B = {
    "type": "object",
    "properties": {"implied_label": {"type": "string", "enum": ["Depressed", "Non-depressed"]},
                   "confidence": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                   "evidence_balance": {"type": "integer", "enum": [-2, -1, 0, 1, 2]}},
    "required": ["implied_label", "confidence", "evidence_balance"],
}


def call(system: str, user: str, schema: dict, retries: int = 3) -> dict:
    cmd = ["claude", "-p", "--model", "opus", "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence", "--system-prompt", system, "--output-format", "json",
           "--json-schema", json.dumps(schema), user]
    last = None
    for _ in range(retries):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd="/tmp")
        try:
            out = json.loads(p.stdout)
            so = out.get("structured_output")
            if so is None:
                so = json.loads(out["result"])
            return {"coding": so, "cost_usd": out.get("total_cost_usd"), "model": list(out.get("modelUsage", {}))}
        except Exception as e:  # noqa: BLE001
            last = f"{e}: {p.stdout[:300]} {p.stderr[:300]}"
    raise RuntimeError(last)


def run(pass_name: str, out_name: str, subset: int | None = None, workers: int = 6) -> None:
    items = [json.loads(l) for l in open(OUT / "items.jsonl")]
    if subset:
        items = random.Random(11).sample(items, subset)
    system = (HERE / f"prompt_{pass_name}.txt").read_text()
    path = OUT / out_name
    done = {json.loads(l)["item_id"] for l in open(path)} if path.exists() else set()
    todo = [it for it in items if it["item_id"] not in done]

    def one(it):
        if pass_name == "A":
            body = "\n".join(f"[{i}] {s}" for i, s in enumerate(it["sentences"]))
            res = call(system, f"Explanation (sentences numbered):\n{body}", SCHEMA_A)
        else:
            body = " ".join(it["evidence_sentences"]) or "(no evidence sentences)"
            res = call(system, f"Evidence summary:\n{body}", SCHEMA_B)
        return {"item_id": it["item_id"], **res}

    with cf.ThreadPoolExecutor(workers) as ex, open(path, "a") as f:
        for n, r in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if n % 20 == 0:
                print(f"{out_name}: {n}/{len(todo)}", flush=True)
    print(f"{out_name}: done ({len(done) + len(todo)} items)")


def export_human(n: int = 30) -> None:
    """Blinded sheet for manual coding: all flipped items + random stable items, shuffled."""
    import csv
    key = {json.loads(l)["item_id"]: json.loads(l) for l in open(OUT / "key.jsonl")}
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(OUT / "items.jsonl")}
    flip = set()
    for s in SETTINGS:
        E = {str(r["subject_id"]): r["pred"] for r in map(json.loads, open(RAW / f"{s}_explain.jsonl"))}
        D = {str(r["subject_id"]): r["pred"] for r in map(json.loads, open(RAW / f"{s}_decide.jsonl"))}
        flip |= {i for i, k in key.items() if k["setting"] == s and E[k["subject_id"]] != D[k["subject_id"]]}
    rng = random.Random(30)
    rest = sorted(set(items) - flip)
    pick = sorted(flip) + rng.sample(rest, n - len(flip))
    rng.shuffle(pick)
    cols = ["implied_label (Depressed/Non-depressed, from evidence only, ignore conclusion)", "threshold_rule (0/1)",
            "core_symptom_gate (0/1)", "clinical_history (none/cited_supporting_dep/cited_but_discounted/absence_cited_supporting_non)",
            "protective_role (none_listed/mentioned_not_weighed/counterweight_against_dep/dismissed)",
            "temporal_framing (current/past_resolved/mixed/unclear)"]
    with open(OUT / "human_coding_sheet.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item_id", "explanation"] + cols)
        for i in pick:
            w.writerow([i, " ".join(items[i]["sentences"])] + [""] * len(cols))
    print(f"human sheet: {len(pick)} items ({len(flip)} flips)")



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "code", "rerun", "export_human"])
    a = ap.parse_args()
    if a.step == "prepare":
        prepare()
    elif a.step == "code":
        run("A", "coded_A.jsonl"); run("B", "coded_B.jsonl")
    elif a.step == "rerun":
        run("A", "coded_A_rerun.jsonl", subset=30)
    else:
        export_human()
