"""Follow-up 5: why explaining first hurts Kimi K3.1 zero-shot on DAIC test 47 (label only .810 -> explain first .706).

For each participant Opus reads the transcript Kimi saw, Kimi's explain-first explanation, Kimi's two labels
(label only, explain first) and the true label with PHQ-8 total. It lists (1) the symptoms Kimi mentions,
(2) the symptoms in the transcript, (3) in plain words why Kimi decided as it did.

DAIC only (DAIC transcripts to Anthropic approved). Never run on Turkish data.

  python experiments/explain_semantic/opus_transcript_review.py run
  python experiments/explain_semantic/opus_transcript_review.py report
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "outputs" / "kimi_v3_zeroshot_daic" / "prompts_daic.jsonl"
RAW = ROOT / "outputs" / "explain_semantic" / "raw"
OUT = ROOT / "outputs" / "explain_semantic" / "opus_transcript_review.jsonl"
PHQ8 = ["anhedonia", "depressed_mood", "sleep", "fatigue", "appetite", "worthlessness_guilt", "concentration",
        "psychomotor"]
OTHER = ["anxiety", "trauma_ptsd", "substance_use", "suicidality", "irritability_anger", "social_isolation",
         "grief_loss", "life_stressors", "physical_health", "past_depression_or_treatment"]
REASONS = ["not_enough_evidence_for_threshold", "positive_factors_outweigh", "symptoms_in_past_or_resolved",
           "distress_seen_as_situational", "clear_current_symptoms", "clinical_history", "few_symptoms_reported",
           "other"]

SYSTEM = (
    "You are an expert clinical psychologist reviewing an automated depression screen. The screen read the "
    "participant's side of a DAIC-WOZ clinical interview (virtual interviewer, interviewer turns removed) and "
    "wrote a short explanation followed by a label (Depressed means PHQ-8 >= 10). You see the transcript, the "
    "model's explanation, the model's label after explaining, the label the same model gave when asked for the "
    "label only, and the true label with the participant's PHQ-8 total.\n\n"
    "Your job:\n"
    "1. List the symptoms and relevant facts the model's explanation mentions.\n"
    "2. List the depression-relevant symptoms and facts that are actually in the transcript, current (last weeks) "
    "or past. Base this only on what the participant says.\n"
    "3. Say in plain words why the model decided as it did: which evidence it leaned on, what it played down or "
    "missed, and whether its reasoning follows the transcript.\n\n"
    "Use plain, short English. Paraphrase; do not quote the transcript verbatim. Domain lists: PHQ-8 domains "
    "count as present when the transcript (or explanation, for the model lists) gives evidence of them in the "
    "recent period."
)


def arr(enum):
    return {"type": "array", "items": {"type": "string", "enum": enum}}


SCHEMA = {
    "type": "object",
    "properties": {
        "kimi_mentions": {"type": "string", "description": "symptoms/facts in the explanation, short comma list"},
        "kimi_phq8_present": arr(PHQ8),
        "transcript_symptoms": {"type": "string", "description": "symptoms/facts in the transcript, short comma list"},
        "transcript_phq8_present": arr(PHQ8),
        "transcript_other": arr(OTHER),
        "missed_by_kimi": {"type": "string", "description": "relevant evidence in the transcript the explanation omits; 'none' if none"},
        "unsupported_by_transcript": {"type": "string", "description": "claims in the explanation not backed by the transcript; 'none' if none"},
        "why_kimi_decided": {"type": "string", "description": "2-3 plain sentences"},
        "main_reason": {"type": "string", "enum": REASONS},
        "explanation_follows_transcript": {"type": "string", "enum": ["yes", "partly", "no"]},
        "transcript_supports": {"type": "string", "enum": ["Depressed", "Non-depressed", "unclear"],
                                "description": "your own reading of the transcript alone"},
    },
    "required": ["kimi_mentions", "kimi_phq8_present", "transcript_symptoms", "transcript_phq8_present",
                 "transcript_other", "missed_by_kimi", "unsupported_by_transcript", "why_kimi_decided",
                 "main_reason", "explanation_follows_transcript", "transcript_supports"],
}


def lab(x) -> str:
    return "Depressed" if int(x) == 1 else "Non-depressed"


def transcript(user: str) -> str:
    t = user[user.index("Transcript:") + len("Transcript:"):].strip()
    tail = "Return the JSON object now."
    return t[: -len(tail)].strip() if t.endswith(tail) else t


def load() -> list[dict]:
    P = {str(r["subject_id"]): r for r in map(json.loads, open(PROMPTS))}
    E = {str(r["subject_id"]): r for r in map(json.loads, open(RAW / "kimi_daiczs_explain.jsonl"))}
    D = {str(r["subject_id"]): r for r in map(json.loads, open(RAW / "kimi_daiczs_decide.jsonl"))}
    assert set(P) == set(E) == set(D) and len(P) == 47
    rows = []
    for s in sorted(P, key=int):
        assert int(P[s]["label"]) == int(E[s]["label"]) == int(D[s]["label"])
        rows.append({"subject_id": s, "label": int(P[s]["label"]), "phq8": P[s]["score"],
                     "pred_label_only": int(D[s]["pred"]), "pred_explain": int(E[s]["pred"]),
                     "explanation": E[s]["explanation"].strip(), "transcript": transcript(P[s]["user"])})
    return rows


def call(user: str, retries: int = 3) -> dict:
    cmd = ["claude", "-p", "--model", "opus", "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence", "--system-prompt", SYSTEM, "--output-format", "json",
           "--json-schema", json.dumps(SCHEMA)]
    last = None
    for _ in range(retries):
        p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=600, cwd="/tmp")
        try:
            out = json.loads(p.stdout)
            so = out.get("structured_output") or json.loads(out["result"])
            return {"review": so, "cost_usd": out.get("total_cost_usd"), "model": list(out.get("modelUsage", {}))}
        except Exception as e:  # noqa: BLE001
            last = f"{e}: {p.stdout[:300]} {p.stderr[:300]}"
    raise RuntimeError(last)


def run(workers: int) -> None:
    rows = load()
    done = {json.loads(l)["subject_id"] for l in open(OUT)} if OUT.exists() else set()
    todo = [r for r in rows if r["subject_id"] not in done]

    def one(r):
        user = (f"Transcript (participant side only):\n{r['transcript']}\n\n"
                f"Model explanation (written before its label):\n{r['explanation']}\n\n"
                f"Model label after explaining: {lab(r['pred_explain'])}\n"
                f"Same model, label only (no explanation): {lab(r['pred_label_only'])}\n"
                f"True label: {lab(r['label'])} (PHQ-8 total {r['phq8']})\n\n"
                "Return the JSON review.")
        return {"subject_id": r["subject_id"], **call(user)}

    with cf.ThreadPoolExecutor(workers) as ex, open(OUT, "a") as f:
        for n, res in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(res) + "\n"); f.flush()
            print(f"{n}/{len(todo)} {res['subject_id']}", flush=True)


def group(r: dict) -> str:
    y, a, b = r["label"], r["pred_label_only"], r["pred_explain"]
    if a == y and b != y:
        return "BROKE"
    if a != y and b == y:
        return "FIXED"
    return "both right" if b == y else "both wrong"


def report() -> dict:
    rows = {r["subject_id"]: r for r in load()}
    rev = {x["subject_id"]: x["review"] for x in map(json.loads, open(OUT))}
    assert set(rev) == set(rows)
    out = {"cost_usd": round(sum(json.loads(l)["cost_usd"] or 0 for l in open(OUT)), 2), "groups": {}}
    by = {}
    for s, r in rows.items():
        by.setdefault(group(r) + (" / FN" if r["label"] == 1 and r["pred_explain"] == 0 else
                                  " / FP" if r["label"] == 0 and r["pred_explain"] == 1 else ""), []).append(s)
    for g, ss in sorted(by.items()):
        R = [rev[s] for s in ss]
        out["groups"][g] = {
            "n": len(ss), "subjects": ss,
            "main_reason": dict(Counter(x["main_reason"] for x in R)),
            "follows_transcript": dict(Counter(x["explanation_follows_transcript"] for x in R)),
            "opus_reading": dict(Counter(x["transcript_supports"] for x in R)),
            "mean_phq8_domains_transcript": round(sum(len(x["transcript_phq8_present"]) for x in R) / len(R), 2),
            "mean_phq8_domains_kimi": round(sum(len(x["kimi_phq8_present"]) for x in R) / len(R), 2),
        }
    # Omission: PHQ-8 domains in transcript but not in Kimi's list, by true label.
    for y in (0, 1):
        ss = [s for s in rows if rows[s]["label"] == y]
        miss = sum(len(set(rev[s]["transcript_phq8_present"]) - set(rev[s]["kimi_phq8_present"])) for s in ss)
        out[f"phq8_domains_missed_per_person_true_{lab(y)}"] = round(miss / len(ss), 2)
    yt = [rows[s]["label"] for s in rows]
    op = [rev[s]["transcript_supports"] for s in rows]
    out["opus_reading_vs_true"] = dict(Counter(f"{lab(y)} -> {o}" for y, o in zip(yt, op)))
    print(json.dumps(out, indent=2))
    (OUT.parent / "opus_transcript_review_summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run(a.workers) if a.step == "run" else report()
