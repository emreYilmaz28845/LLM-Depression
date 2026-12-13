"""Kimi K3.1 Pro with the Qwen v3 zero-shot prompt (2026-12-13, Kimi vs Qwen + reverse reader test).

Same system and user text as Qwen's v3_advisor zero-shot runs (prompt_v3.system_with_shots(dataset, []) and
target_block(target, zero_shot=True)): DAIC official test 47, all 120 Turkish participants. Kimi decodes
greedily without thinking (Qwen ran with enable_thinking=False). The parsed responses.jsonl has the fields
qwen_simulate.py build --source needs (subject_id, label, pred, explanation), so Qwen can then read Kimi's
explanations alone (the reverse of the 12-10 reader test).

Turkish transcripts never leave MN5: run build and parse there.

  build: python experiments/kimi_v3/kimi_v3_zeroshot.py build --dataset daic --manifest M --out prompts_daic.jsonl
  (Kimi job: experiments/kimi_v3/kimi_chat_client.py writes RAW/<key>.json)
  parse: python experiments/kimi_v3/kimi_v3_zeroshot.py parse --prompts prompts_daic.jsonl --raw-dir RAW --out-dir OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import parse_answer  # noqa: E402


def build(dataset: str, manifest: Path, out: Path, allow_other_manifest: bool = False) -> None:
    sha = ms.sha256_file(manifest)
    if sha != ms.REFERENCE_MANIFEST_SHA256[dataset] and not allow_other_manifest:
        raise SystemExit(f"Manifest sha256 {sha[:12]} is not the {dataset} reference.")
    subjects = ms.load_subjects(dataset, manifest)
    tasks = ms.build_tasks(dataset, subjects, 0, "v3_advisor", "test", n_shots=0)
    rows = []
    for t in tasks:
        assert not t["shots"]
        system, user = ms.prompt_texts(dataset, t, "v3_advisor")
        tg = t["target"]
        rows.append({"key": f"{dataset}_{tg['subject_id']}", "dataset": dataset, "subject_id": tg["subject_id"],
                     "label": tg["label"], "score": tg.get("score"), "system": system, "user": user,
                     "system_sha256": ms.sha256_text(system)})
    if len({r["system_sha256"] for r in rows}) != 1:
        raise AssertionError("Zero-shot prompts must share one system prompt.")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"dataset": dataset, "n": len(rows), "manifest": str(manifest), "manifest_sha256": sha,
            "system_sha256": rows[0]["system_sha256"], "prompt": "v3_advisor zero-shot (same text as Qwen)"}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def parse(prompts: Path, raw_dir: Path, out_dir: Path) -> dict:
    rows = [json.loads(x) for x in prompts.read_text().splitlines() if x.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    records, missing = [], []
    for r in rows:
        f = raw_dir / f"{r['key']}.json"
        if not f.exists():
            missing.append(r["subject_id"])
            continue
        res = json.loads(f.read_text())
        msg = res["choices"][0]["message"]
        answer = (msg.get("content") or "").strip()
        pred, explanation = parse_answer(answer)
        records.append({"subject_id": r["subject_id"], "label": r["label"], "score": r.get("score"), "pred": pred,
                        "pred_text": ms.LABEL_TEXT.get(pred, "INVALID"), "explanation": explanation,
                        "raw_answer": answer, "finish_reason": res["choices"][0].get("finish_reason"),
                        "usage": res.get("usage", {}), "seconds": res.get("_seconds")})
    (out_dir / "responses.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
    m = {"dataset": rows[0]["dataset"] if rows else None, "model": "Kimi K3.1 Pro (no thinking, greedy)",
         "prompt": "v3_advisor zero-shot (same text as Qwen)",
         "aggregation": "pooled subject-level, one answer per subject (INVALID = wrong)",
         **(ms.metrics(records) if records else {}), "complete": not missing, "missing": len(missing),
         "unfinished_answers": sum(x["finish_reason"] != "stop" for x in records)}
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1))
    (out_dir / "run_info.json").write_text(json.dumps({
        "experiment": "Kimi K3.1 Pro, Qwen v3 zero-shot prompt", "prompts": str(prompts),
        "system_sha256": rows[0]["system_sha256"] if rows else None, "raw_dir": str(raw_dir),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))
    return m


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--dataset", choices=("daic", "turkish"), required=True)
    b.add_argument("--manifest", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--allow-other-manifest", action="store_true")
    q = sub.add_parser("parse")
    q.add_argument("--prompts", type=Path, required=True)
    q.add_argument("--raw-dir", type=Path, required=True)
    q.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "build":
        build(a.dataset, a.manifest, a.out, a.allow_other_manifest)
    else:
        m = parse(a.prompts, a.raw_dir, a.out_dir)
        print(json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))


if __name__ == "__main__":
    main()
