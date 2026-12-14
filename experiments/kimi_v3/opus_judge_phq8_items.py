"""Opus judges two PHQ-8 item scorings (Kimi K3.1 Pro vs Qwen3.8-27B, zero-shot) on DAIC test 47.

Opus sees the participant transcript and two anonymised item-score vectors (A/B, order randomised
per subject with a fixed seed). It does not see either model's explanation, total or label, nor the
gold PHQ-8. It says, per item and overall, which scoring the transcript supports better.

DAIC only (DAIC transfer to Anthropic approved, OZY-162). Never run this on Turkish data.

usage:
  python opus_judge_phq8_items.py run --run-dir outputs/kimi_phq8_zeroshot_daic --out outputs/opus_judge_phq8
  python opus_judge_phq8_items.py report --run-dir ... --out ... --gold full_test_split.csv
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ITEMS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself, or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things",
    "Moving or speaking slowly, or being fidgety/restless",
]

SYSTEM = (
    "You are an expert clinical psychologist. You review two automated PHQ-8 item scorings of the same "
    "research participant. Each scoring estimates how the participant would have answered the eight PHQ-8 "
    "items about the last two weeks (0 = not at all, 1 = several days, 2 = more than half the days, "
    "3 = nearly every day), based only on the participant's side of a semi-structured clinical interview "
    "(DAIC-WOZ). You see the transcript and the two item-score vectors, labelled A and B. Judge which "
    "scoring is better supported by what the participant actually says. When the transcript gives no "
    "evidence for an item, prefer the scoring that does not invent symptoms or deny clearly stated ones; "
    "call it 'same' when both are equally supported or equally unsupported."
)

FORMAT = (
    "Answer with one JSON object only, no other text:\n"
    '{"items": [{"item": 1, "better": "A" | "B" | "same"}, ... 8 entries ...], '
    '"overall": "A" | "B" | "same", "overall_reason": "<two sentences>"}'
)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def transcript(user: str) -> str:
    i = user.find("Transcript:")
    if i < 0:
        raise ValueError("no Transcript: marker")
    t = user[i + len("Transcript:"):].strip()
    tail = "Return the JSON object now."
    return t[: -len(tail)].strip() if t.endswith(tail) else t


def build(run_dir: Path, seed: int = 0) -> list[dict]:
    prompts = {str(r["subject_id"]): r for r in load_jsonl(run_dir / "prompts_daic.jsonl")}
    kimi = {str(r["subject_id"]): r for r in load_jsonl(run_dir / "kimi_responses.jsonl")}
    qwen = {str(r["subject_id"]): r for r in load_jsonl(run_dir / "qwen_responses.jsonl")}
    assert set(prompts) == set(kimi) == set(qwen), "subject sets differ"
    rng = random.Random(seed)
    tasks = []
    for s in sorted(prompts, key=int):
        k, q = kimi[s]["phq8_items"], qwen[s]["phq8_items"]
        if not (k and q and len(k) == len(q) == 8):
            raise ValueError(f"subject {s}: missing items")
        kimi_is_a = rng.random() < 0.5
        a, b = (k, q) if kimi_is_a else (q, k)
        rows = "\n".join(f"{i + 1}. {name}: A = {a[i]}, B = {b[i]}" for i, name in enumerate(ITEMS))
        prompt = (f"Transcript (participant side only):\n{transcript(prompts[s]['user'])}\n\n"
                  f"PHQ-8 item scores:\n{rows}\n\n{FORMAT}")
        tasks.append({"subject_id": s, "kimi_is_a": kimi_is_a, "prompt": prompt, "kimi": k, "qwen": q})
    return tasks


def call(prompt: str, model: str, effort: str, timeout: int = 900) -> str:
    with tempfile.TemporaryDirectory() as cwd:
        sf = Path(cwd) / "system.txt"
        sf.write_text(SYSTEM)
        cmd = ["claude", "-p", "--model", model, "--effort", effort, "--output-format", "json",
               "--system-prompt-file", str(sf), "--tools", "", "--strict-mcp-config",
               "--setting-sources", "local", "--no-session-persistence"]
        env = {k: v for k, v in os.environ.items() if k != "CLAUDE_EFFORT"}
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=timeout, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[-1000:]}")
    out = json.loads(p.stdout)
    if out.get("is_error"):
        raise RuntimeError(str(out)[:1000])
    return out["result"]


def parse(text: str) -> dict:
    obj = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    better = [str(x["better"]) for x in sorted(obj["items"], key=lambda x: int(x["item"]))]
    if len(better) != 8 or any(b not in ("A", "B", "same") for b in better) or obj["overall"] not in ("A", "B", "same"):
        raise ValueError(f"bad answer: {text[:300]}")
    return {"items": better, "overall": obj["overall"], "reason": obj.get("overall_reason", "")}


def to_model(x: str, kimi_is_a: bool) -> str:
    if x == "same":
        return "same"
    return "kimi" if (x == "A") == kimi_is_a else "qwen"


def run(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = build(Path(a.run_dir), a.seed)
    (out / "config.json").write_text(json.dumps({"model": a.model, "effort": a.effort, "seed": a.seed,
                                                  "system": SYSTEM, "n": len(tasks)}, indent=1))
    done = {json.loads(x)["subject_id"] for x in (out / "judgements.jsonl").read_text().splitlines()} \
        if (out / "judgements.jsonl").exists() else set()
    todo = [t for t in tasks if t["subject_id"] not in done]

    def one(t):
        for attempt in range(3):
            try:
                raw = call(t["prompt"], a.model, a.effort)
                j = parse(raw)
                break
            except Exception as e:  # noqa: BLE001
                err = e
        else:
            return {"subject_id": t["subject_id"], "error": str(err)[:500]}
        return {"subject_id": t["subject_id"], "kimi_is_a": t["kimi_is_a"], "raw": raw,
                "items": [to_model(x, t["kimi_is_a"]) for x in j["items"]],
                "overall": to_model(j["overall"], t["kimi_is_a"]), "reason": j["reason"],
                "kimi": t["kimi"], "qwen": t["qwen"]}

    with ThreadPoolExecutor(a.workers) as ex, open(out / "judgements.jsonl", "a") as f:
        for r in ex.map(one, todo):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["subject_id"], r.get("overall", r.get("error")), flush=True)


def report(a) -> None:
    rows = [r for r in load_jsonl(Path(a.out) / "judgements.jsonl") if "error" not in r]
    gold = {r["Participant_ID"]: int(r["PHQ_Score"]) for r in csv.DictReader(open(a.gold))}
    n = len(rows)
    ov = {m: sum(r["overall"] == m for r in rows) for m in ("kimi", "qwen", "same")}
    per_item = [{m: sum(r["items"][i] == m for r in rows) for m in ("kimi", "qwen", "same")} for i in range(8)]
    # validation against gold PHQ-8 total (item-level gold is not public for the test split)
    closer = {"kimi": 0, "qwen": 0, "same": 0}
    agree = 0
    decided = 0
    for r in rows:
        g = gold[r["subject_id"]]
        dk, dq = abs(sum(r["kimi"]) - g), abs(sum(r["qwen"]) - g)
        c = "same" if dk == dq else ("kimi" if dk < dq else "qwen")
        r["closer_to_gold"] = c
        closer[c] += 1
        if c != "same" and r["overall"] != "same":
            decided += 1
            agree += c == r["overall"]
    items_total = {m: sum(p[m] for p in per_item) for m in ("kimi", "qwen", "same")}
    res = {"n": n, "overall": ov, "items_total": items_total, "per_item": per_item,
           "closer_total_to_gold": closer, "opus_agrees_with_gold_closeness": [agree, decided]}
    (Path(a.out) / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gold", default="/media/emre/Backup/english-depression-dataset/full_test_split.csv")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
