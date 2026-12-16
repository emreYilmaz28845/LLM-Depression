"""Kimi K3.1 Pro with the Qwen v3 zero-shot prompt (2026-12-13, Kimi vs Qwen + reverse reader test).

Same system and user text as Qwen's v3_advisor zero-shot runs (prompt_v3.system_with_shots(dataset, []) and
target_block(target, zero_shot=True)): DAIC official test 47, all 120 Turkish participants. Kimi decodes
greedily without thinking (Qwen ran with enable_thinking=False). The parsed responses.jsonl has the fields
qwen_simulate.py build --source needs (subject_id, label, pred, explanation), so Qwen can then read Kimi's
explanations alone (the reverse of the 12-10 reader test).

Turkish transcripts never leave MN5: run build and parse there.

--prompt zeroshot_phq8 (user 2026-12-13, to-do item 20): the same zero-shot PHQ-8 0-3 item prompt Qwen ran
(prompt_phq8_yesno.phq8_system_prompt(dataset, False): DAIC claude_zeroshot_v4, Turkish TURKISH_HEAD), parsed with
claude_prompts.parse_items_answer; label = item sum >= 10, fixed before the run. Threshold-free view: AUROC of the
item total and its Spearman with the questionnaire score (PHQ-8 for DAIC, BDI-II for Turkish).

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
from experiments.manyshot_claude.run_claude_manyshot import parse_items_answer  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import parse_answer  # noqa: E402

PROMPTS = {"v3_advisor": "v3_advisor zero-shot (same text as Qwen)",
           "zeroshot_phq8": "zero-shot PHQ-8 items 0-3, label = item sum >= 10 (same text as Qwen zeroshot_phq8)",
           "manyshot_phq8": "many-shot PHQ-8 items 0-3, label = item sum >= 10 (same text as Qwen manyshot_phq8)",
           "v3_decide": "v3 zero-shot, decide only: no explanation requested (same text as Qwen v3_decide)"}
PHQ8_ITEM_PROMPTS = {"zeroshot_phq8", "manyshot_phq8"}


def build(dataset: str, manifest: Path, out: Path, allow_other_manifest: bool = False,
          prompt: str = "v3_advisor", protocol: str = "test", folds_csv: Path | None = None,
          n_shots: int = 0, shot_seed: int = 0, targets_split: str = "test") -> None:
    sha = ms.sha256_file(manifest)
    if sha != ms.REFERENCE_MANIFEST_SHA256[dataset] and not allow_other_manifest:
        raise SystemExit(f"Manifest sha256 {sha[:12]} is not the {dataset} reference.")
    subjects = ms.load_subjects(dataset, manifest)
    shot_cap = None if n_shots < 0 else n_shots
    if protocol == "traindev-folds":
        if dataset != "daic":
            raise SystemExit("--protocol traindev-folds is DAIC only.")
        if folds_csv is None:
            raise SystemExit("--protocol traindev-folds requires --folds-csv.")
        fsha = ms.sha256_file(folds_csv)
        if fsha != ms.DAIC_TRAINDEV142_FOLDS_SHA256 and not allow_other_manifest:
            raise SystemExit(f"Fold file sha256 {fsha[:12]} is not the traindev142 reference.")
        td_subjects = {sid: s for sid, s in subjects.items() if s["split"] in ms.DAIC_SHOT_SPLITS}
        folds = ms.load_folds(folds_csv, dataset, td_subjects)
        tasks = ms.build_fold_tasks(td_subjects, folds, shot_seed, n_shots=shot_cap)
    elif protocol == "nested-pairs":
        if dataset != "turkish":
            raise SystemExit("--protocol nested-pairs is Turkish only.")
        if folds_csv is None:
            raise SystemExit("--protocol nested-pairs requires --folds-csv.")
        fsha = ms.sha256_file(folds_csv)
        if fsha != ms.REFERENCE_FOLDS_SHA256 and not allow_other_manifest:
            raise SystemExit(f"Fold file sha256 {fsha[:12]} is not the Turkish reference folds.")
        folds = ms.load_folds(folds_csv, dataset, subjects)
        tasks = ms.build_nested_pair_tasks(subjects, folds, shot_seed, n_shots=shot_cap)
    elif protocol == "folds":
        if folds_csv is None:
            raise SystemExit("--protocol folds requires --folds-csv.")
        folds = ms.load_folds(folds_csv, dataset, subjects)
        tasks = ms.build_fold_tasks(subjects, folds, shot_seed, n_shots=shot_cap)
    else:
        tasks = ms.build_tasks(dataset, subjects, shot_seed, prompt, targets_split, n_shots=shot_cap)
    rows = []
    for t in tasks:
        if n_shots == 0 and t["shots"]:
            raise AssertionError("Zero-shot build received non-empty shots.")
        system, user = ms.prompt_texts(dataset, t, prompt)
        tg = t["target"]
        key = (f"{dataset}_{tg['subject_id']}_out{t['outer_fold']}"
               if protocol == "nested-pairs" else f"{dataset}_{tg['subject_id']}")
        row = {"key": key, "dataset": dataset, "subject_id": tg["subject_id"],
               "label": tg["label"], "score": tg.get("score"), "phq8": tg.get("phq8"), "prompt": prompt,
               "n_shots": len(t["shots"]), "shot_seed": shot_seed, "protocol": protocol,
               "system": system, "user": user, "system_sha256": ms.sha256_text(system)}
        for extra_k in ("fold", "inner_fold", "outer_fold", "pair", "task_key"):
            if extra_k in t:
                row[extra_k] = t[extra_k]
        rows.append(row)
    prefixes = {r["system_sha256"] for r in rows}
    if protocol not in ("folds", "traindev-folds", "nested-pairs") and len(prefixes) != 1:
        raise AssertionError("Non-fold prompts must share one system prompt.")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"dataset": dataset, "n": len(rows), "manifest": str(manifest), "manifest_sha256": sha,
            "protocol": protocol, "n_shots_arg": n_shots, "shot_seed": shot_seed,
            "shots_min": min(r["n_shots"] for r in rows) if rows else 0,
            "shots_max": max(r["n_shots"] for r in rows) if rows else 0,
            "n_unique_prefixes": len(prefixes),
            "system_sha256": rows[0]["system_sha256"] if len(prefixes) == 1 else sorted(prefixes),
            "prompt": PROMPTS[prompt]}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def _load_fold_map(folds_csv: Path, dataset: str) -> dict[str, int]:
    import csv
    out: dict[str, int] = {}
    with folds_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            ds = (row.get("dataset") or "").strip().lower()
            if ds and ds != dataset.lower():
                continue
            role = (row.get("role") or "").strip().lower()
            if role and role != "test":
                continue
            sid = str(row.get("subject_id") or row.get("patient_id") or "").strip()
            fld = row.get("fold")
            if sid and fld is not None and str(fld).strip() != "":
                out[sid] = int(fld)
    return out


def parse(prompts: Path, raw_dir: Path, out_dir: Path, model_name: str = "Kimi K3.1 Pro (no thinking, greedy)",
          folds_csv: Path | None = None) -> dict:
    rows = [json.loads(x) for x in prompts.read_text().splitlines() if x.strip()]
    fold_map = _load_fold_map(folds_csv, rows[0]["dataset"]) if (folds_csv and rows) else {}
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
        items = None
        is_phq8 = r.get("prompt", "v3_advisor") in PHQ8_ITEM_PROMPTS
        if is_phq8:
            pred, explanation, items = parse_items_answer(answer)
        else:
            pred, explanation = parse_answer(answer)
        extra = {} if not is_phq8 else {
            "phq8": r.get("phq8"), "phq8_items": items, "phq8_total": sum(items) if items is not None else None}
        if "fold" in r:
            extra["fold"] = r["fold"]
        elif str(r["subject_id"]) in fold_map:
            extra["fold"] = fold_map[str(r["subject_id"])]
        for extra_k in ("inner_fold", "outer_fold", "pair", "task_key", "n_shots"):
            if extra_k in r:
                extra[extra_k] = r[extra_k]
        records.append({"subject_id": r["subject_id"], "label": r["label"], "score": r.get("score"), "pred": pred,
                        "pred_text": ms.LABEL_TEXT.get(pred, "INVALID"), "explanation": explanation,
                        "raw_answer": answer, "finish_reason": res["choices"][0].get("finish_reason"),
                        "usage": res.get("usage", {}), "seconds": res.get("_seconds"), **extra})
    (out_dir / "responses.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
    prompt = rows[0].get("prompt", "v3_advisor") if rows else "v3_advisor"
    has_folds = bool(records) and all("fold" in x for x in records)
    m = {"dataset": rows[0]["dataset"] if rows else None, "model": model_name,
         "prompt": PROMPTS[prompt],
         "aggregation": ("fold-mean primary (5-fold CV) + pooled secondary" if has_folds
                         else "pooled subject-level, one answer per subject (INVALID = wrong)"),
         **(ms.metrics(records) if records else {}), "complete": not missing, "missing": len(missing),
         "unfinished_answers": sum(x["finish_reason"] != "stop" for x in records)}
    if has_folds:
        by_fold: dict[int, list[dict]] = {}
        for rec in records:
            by_fold.setdefault(int(rec["fold"]), []).append(rec)
        fold_metrics = {str(f): ms.metrics(recs) for f, recs in sorted(by_fold.items())}
        m["per_fold"] = fold_metrics
        for key in ("macro_f1", "positive_f1", "uar"):
            vals = [fm[key] for fm in fold_metrics.values() if fm.get(key) is not None]
            if vals:
                m[f"fold_mean_{key}"] = round(sum(vals) / len(vals), 4)
    if prompt in PHQ8_ITEM_PROMPTS and records:  # threshold-free view, as in the Qwen runner
        tot = [x["phq8_total"] for x in records]
        m["n_phq8_total_missing"] = sum(t is None for t in tot)
        if None not in tot and len({x["label"] for x in records}) == 2:
            m["auroc_phq8_total"] = round(ms._auroc([x["label"] for x in records], tot), 4)
        pairs = [(x["phq8_total"], x["score"] if x.get("score") is not None else x.get("phq8")) for x in records
                 if x["phq8_total"] is not None]
        pairs = [q for q in pairs if q[1] is not None]
        if len(pairs) > 2:
            m["spearman_phq8_total_vs_score"] = round(ms._spearman(*zip(*pairs)), 4)
            m["n_spearman"] = len(pairs)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1))
    (out_dir / "run_info.json").write_text(json.dumps({
        "experiment": f"{model_name}, {PROMPTS[prompt]}", "prompts": str(prompts),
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
    b.add_argument("--prompt", choices=tuple(PROMPTS), default="v3_advisor")
    b.add_argument("--protocol", choices=("test", "folds", "traindev-folds", "nested-pairs"), default="test")
    b.add_argument("--folds-csv", type=Path, default=None)
    b.add_argument("--n-shots", type=int, default=0,
                   help="0 = zero-shot (default), -1 = all available shots, N > 0 = first N shots")
    b.add_argument("--shot-seed", type=int, default=0)
    b.add_argument("--targets", choices=("test", "traindev"), default="test")
    q = sub.add_parser("parse")
    q.add_argument("--prompts", type=Path, required=True)
    q.add_argument("--raw-dir", type=Path, required=True)
    q.add_argument("--out-dir", type=Path, required=True)
    q.add_argument("--model-name", default="Kimi K3.1 Pro (no thinking, greedy)")
    q.add_argument("--folds-csv", type=Path, default=None,
                   help="Optional fold_assignments.csv to attach fold labels if prompts lack them")
    a = p.parse_args(argv)
    if a.cmd == "build":
        build(a.dataset, a.manifest, a.out, a.allow_other_manifest, a.prompt,
              a.protocol, a.folds_csv, a.n_shots, a.shot_seed, a.targets)
    else:
        m = parse(a.prompts, a.raw_dir, a.out_dir, model_name=a.model_name, folds_csv=a.folds_csv)
        print(json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))


if __name__ == "__main__":
    main()
