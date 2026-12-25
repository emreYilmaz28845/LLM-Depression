#!/usr/bin/env python3
"""vLLM client + evaluator for Qwen4-35B-A3B many-shot order sensitivity on DAIC official test (n=47).

Reuses the exact manifest hash check, shot-order permutation, prompt text builders, and answer
parsers from ``run_qwen_manyshot_explain.py`` so prompts and scoring are byte-identical to the
Qwen3.8-27B #2 (manyshot_phq8) and #5 (v3_decide) runs.

Designed for 2h acc_debug jobs on MN5:
  - Single vLLM server serves multiple seeds sequentially in one job.
  - Per-seed prefix warming (first unfinished subject alone, rest concurrent).
  - Per-subject resumability (raw/<sid>.json) + clean walltime budget stop.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.manyshot_claude import run_claude_manyshot as claude_prompts  # noqa: E402
from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as qme  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import LABEL_TEXT, parse_answer  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def call_vllm(url: str, model: str, system: str, user: str, max_tokens: int,
              timeout: int, thinking_key: str = "enable_thinking") -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
    }
    if thinking_key and thinking_key.lower() != "none":
        body["chat_template_kwargs"] = {thinking_key: False}
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read())
    res["_seconds"] = round(time.time() - t0, 2)
    return res


def compute_strict_metrics(records: list[dict[str, Any]], prompt: str, expected_n: int,
                           split: str = "official_test") -> dict[str, Any]:
    tp = fn = fp = tn = inv = unfin = missing_tot = 0
    y_true_scores: list[tuple[int, float]] = []
    is_phq8 = prompt in ("manyshot_phq8", "zeroshot_phq8")
    for r in records:
        y = int(r["label"])
        p = r["pred"]
        if not r.get("finished", True):
            unfin += 1
        if p is None:
            inv += 1
            if y == 1:
                fn += 1
            else:
                fp += 1
        elif p == 1 and y == 1:
            tp += 1
        elif p == 0 and y == 1:
            fn += 1
        elif p == 1 and y == 0:
            fp += 1
        else:
            tn += 1
        if is_phq8:
            if r.get("phq8_total") is None:
                missing_tot += 1
            else:
                y_true_scores.append((y, float(r["phq8_total"])))

    prec_pos = tp / (tp + fp) if (tp + fp) else 0.0
    rec_pos = tp / (tp + fn) if (tp + fn) else 0.0
    f1_pos = (2 * prec_pos * rec_pos / (prec_pos + rec_pos)) if (prec_pos + rec_pos) else 0.0
    prec_neg = tn / (tn + fn) if (tn + fn) else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) else 0.0
    f1_neg = (2 * prec_neg * rec_neg / (prec_neg + rec_neg)) if (prec_neg + rec_neg) else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    uar = 0.5 * (rec_pos + rec_neg)

    out: dict[str, Any] = {
        "dataset": "daic",
        "split": split,
        "aggregation": "pooled subject-level, one generated answer per subject (INVALID = wrong)",
        "n_subjects": len(records),
        "invalid": inv,
        "macro_f1": round(macro_f1, 4),
        "positive_f1": round(f1_pos, 4),
        "uar": round(uar, 4),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "predicted_positive": tp + fp,
        "true_positive": tp + fn,
        "complete": len(records) == expected_n,
        "unfinished_answers": unfin,
    }
    if is_phq8:
        out["n_phq8_total_missing"] = missing_tot
        if len(y_true_scores) >= 2 and len({y for y, _ in y_true_scores}) == 2:
            # Exact Mann-Whitney AUROC (no sklearn dependency required inside container)
            pos = [s for y, s in y_true_scores if y == 1]
            neg = [s for y, s in y_true_scores if y == 0]
            wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
            out["auroc_phq8_total"] = round(wins / (len(pos) * len(neg)), 4)
        else:
            out["auroc_phq8_total"] = None
    if records and "fold" in records[0]:
        out["fold_mean"] = qme.fold_mean_metrics(records)
    return out


def parse_raw_record(task: dict[str, Any], raw: dict[str, Any], prompt: str,
                     prefix_sha: str, user_sha: str) -> dict[str, Any]:
    choice = raw["choices"][0]
    msg = choice.get("message", {})
    answer = msg.get("content") or ""
    finish_reason = choice.get("finish_reason")
    finished = finish_reason == "stop"
    usage = raw.get("usage", {})
    if prompt in ("manyshot_phq8", "zeroshot_phq8"):
        pred, explanation, items = claude_prompts.parse_items_answer(answer)
    elif prompt == "v3_decide":
        pred, explanation = parse_answer(answer)
        items = None
    else:
        raise ValueError(f"Unsupported prompt: {prompt}")
    t = task["target"]
    rec: dict[str, Any] = {
        "subject_id": t["subject_id"],
        "label": t["label"],
        "score": t["score"],
        "pred": pred,
        "pred_text": LABEL_TEXT.get(pred, "INVALID"),
        "explanation": explanation,
        "raw_answer": answer,
        "finished": finished,
        "finish_reason": finish_reason,
        "n_generated_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "prefix_sha256": prefix_sha,
        "user_sha256": user_sha,
        "seconds": {"total": raw.get("_seconds")},
    }
    if "fold" in task:
        rec["fold"] = int(task["fold"])
    if prompt in ("manyshot_phq8", "zeroshot_phq8"):
        rec["phq8_items"] = items
        rec["phq8_total"] = sum(items) if items is not None else None
    if "phq8" in t:
        rec["gold_phq8"] = t["phq8"]
    return rec


def build_seed_tasks(args: argparse.Namespace, subjects: dict[str, dict], seed: int,
                     folds: dict[str, dict] | None) -> tuple[list[dict[str, Any]], str]:
    """Build tasks and split label for a given protocol/prompt/targets/seed."""
    if args.protocol == "traindev-folds":
        if args.prompt != "manyshot_phq8":
            raise ValueError("--protocol traindev-folds requires --prompt manyshot_phq8")
        if folds is None:
            raise ValueError("--protocol traindev-folds requires loaded folds")
        td_subjects = {sid: s for sid, s in subjects.items() if s["split"] in qme.DAIC_SHOT_SPLITS}
        tasks = qme.build_fold_tasks(td_subjects, folds, shot_seed=seed)
        return tasks, "traindev_cv5"
    tasks = qme.build_tasks("daic", subjects, shot_seed=seed, prompt=args.prompt, targets_split=args.targets)
    split_name = "official_test" if args.targets == "test" else "traindev"
    return tasks, split_name


def run_seed(args: argparse.Namespace, subjects: dict[str, dict], manifest_sha: str,
             seed: int, t_job_start: float, folds: dict[str, dict] | None = None,
             folds_sha: str | None = None) -> bool:
    """Returns True if seed completed, False if stopped early for time budget or errors."""
    out_dir = Path(args.out_base) / f"seed_{seed}"
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    tasks, split_name = build_seed_tasks(args, subjects, seed, folds)
    expected_n = len(tasks)
    if metrics_path.exists() and not args.limit and not args.force:
        existing = json.loads(metrics_path.read_text())
        if existing.get("complete") and existing.get("n_subjects") == expected_n:
            print(f"=== seed {seed} ({args.prompt}/{args.protocol}/{args.targets}): already complete, skipping ===",
                  flush=True)
            return True

    if args.limit:
        tasks = tasks[:args.limit]
    assert len(tasks) > 0

    # Group tasks by prefix (single prefix for default/zeroshot, one prefix per fold for traindev-folds)
    built: list[tuple[dict[str, Any], str, str, str, str]] = []
    prefix_by_group: dict[str, str] = {}
    for task in tasks:
        sys_txt, usr_txt = qme.prompt_texts("daic", task, args.prompt)
        psha = qme.sha256_text(sys_txt)
        grp = f"fold_{task['fold']}" if "fold" in task else "all"
        if grp in prefix_by_group:
            if prefix_by_group[grp] != psha:
                raise AssertionError(f"System prompt differs within group {grp}!")
        else:
            prefix_by_group[grp] = psha
        built.append((task, sys_txt, usr_txt, psha, qme.sha256_text(usr_txt)))

    # Write run_info.json
    run_info: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "daic",
        "protocol": args.protocol,
        "targets": args.targets,
        "split": split_name,
        "prompt": args.prompt,
        "shot_seed": seed,
        "model_dir": args.model_dir,
        "served_model": args.served_model,
        "manifest_path": str(args.manifest),
        "manifest_sha256": manifest_sha,
        "prefix_sha256": prefix_by_group["all"] if "all" in prefix_by_group else prefix_by_group,
        "n_shots": len(tasks[0]["shots"]),
        "n_targets": len(tasks),
        "decoding": {
            "backend": "vllm_openai",
            "greedy": True,
            "temperature": 0.0,
            "seed": 0,
            "enable_thinking": False,
            "max_tokens": args.max_tokens,
        },
    }
    if folds_sha:
        run_info["folds_csv"] = str(args.folds_csv)
        run_info["folds_sha256"] = folds_sha
    if args.protocol == "default" and tasks[0]["shots"]:
        run_info["example_subjects"] = [s["subject_id"] for s in tasks[0]["shots"]]
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=1))

    if args.plan_only:
        print(f"[plan-only] seed {seed} ({args.prompt}/{args.protocol}/{args.targets}): "
              f"n_shots={run_info['n_shots']} n_targets={len(tasks)} "
              f"n_prefixes={len(prefix_by_group)} sys0_chars={len(built[0][1])}", flush=True)
        return True

    pending = [item for item in built
               if not (raw_dir / f"{item[0]['target']['subject_id']}.json").exists()]
    print(f"=== seed {seed} ({args.prompt}/{args.protocol}/{args.targets}): "
          f"{len(built)-len(pending)}/{len(built)} cached, {len(pending)} to run ===", flush=True)

    def _run_one(item: tuple) -> tuple[str, str]:
        task, sys_txt, usr_txt, _, _ = item
        sid = task["target"]["subject_id"]
        out_f = raw_dir / f"{sid}.json"
        if out_f.exists():
            return sid, "skip"
        try:
            res = call_vllm(args.url, args.served_model, sys_txt, usr_txt,
                            args.max_tokens, args.timeout, args.thinking_key)
        except Exception as e:  # noqa: BLE001
            (raw_dir / f"{sid}.error.txt").write_text(repr(e))
            return sid, f"ERROR {type(e).__name__}: {e}"
        out_f.write_text(json.dumps(res))
        u = res.get("usage", {})
        fr = res["choices"][0].get("finish_reason")
        return sid, f"{res['_seconds']}s prompt={u.get('prompt_tokens')} out={u.get('completion_tokens')} finish={fr}"

    n_err = 0
    stopped_budget = False
    t_seed0 = time.time()
    if pending:
        # Group pending items by prefix (preserves fold order so each fold warms its prefix once)
        groups: list[list[tuple]] = []
        seen_psha: dict[str, int] = {}
        for item in pending:
            psha = item[3]
            if psha not in seen_psha:
                seen_psha[psha] = len(groups)
                groups.append([])
            groups[seen_psha[psha]].append(item)

        done_cnt = 0
        total_pending = len(pending)
        for g_idx, grp_items in enumerate(groups):
            if args.time_budget_min and (time.time() - t_job_start) > args.time_budget_min * 60:
                print(f"TIME BUDGET reached before group {g_idx} of seed {seed}; exiting cleanly.", flush=True)
                stopped_budget = True
                break
            # Warm prefix with the first pending subject in this prefix group
            first, rest = grp_items[0], grp_items[1:]
            sid0, msg0 = _run_one(first)
            done_cnt += 1
            print(f"  [warm g{g_idx} {done_cnt}/{total_pending}] sid={sid0}: {msg0}", flush=True)
            if msg0.startswith("ERROR"):
                n_err += 1
            idx = 0
            while idx < len(rest):
                if args.time_budget_min and (time.time() - t_job_start) > args.time_budget_min * 60:
                    print(f"TIME BUDGET reached mid-seed {seed} ({done_cnt}/{total_pending} done); exiting cleanly.",
                          flush=True)
                    stopped_budget = True
                    break
                chunk = rest[idx:idx + args.workers]
                idx += len(chunk)
                with cf.ThreadPoolExecutor(max_workers=len(chunk)) as ex:
                    for sid, msg in ex.map(_run_one, chunk):
                        done_cnt += 1
                        if msg.startswith("ERROR"):
                            n_err += 1
                        print(f"  [{done_cnt}/{total_pending}] sid={sid}: {msg}", flush=True)
            if stopped_budget:
                break

    # Optional determinism check (smoke)
    det_checks = []
    if args.check_determinism > 0 and not stopped_budget and n_err == 0:
        for item in built[:args.check_determinism]:
            task, sys_txt, usr_txt, _, _ = item
            sid = task["target"]["subject_id"]
            orig = json.loads((raw_dir / f"{sid}.json").read_text())
            again = call_vllm(args.url, args.served_model, sys_txt, usr_txt,
                              args.max_tokens, args.timeout, args.thinking_key)
            c1 = orig["choices"][0]["message"].get("content") or ""
            c2 = again["choices"][0]["message"].get("content") or ""
            same = (c1 == c2)
            det_checks.append({"subject_id": sid, "determinism_identical": same,
                               "len1": len(c1), "len2": len(c2)})
            print(f"  [DETERMINISM] sid={sid} identical={same}", flush=True)
        (out_dir / "smoke_checks.json").write_text(json.dumps(det_checks, indent=2))

    # Assemble responses.jsonl and metrics.json from all completed raw files
    records = []
    for task, _, _, psha, usha in built:
        sid = task["target"]["subject_id"]
        rf = raw_dir / f"{sid}.json"
        if rf.exists():
            raw = json.loads(rf.read_text())
            records.append(parse_raw_record(task, raw, args.prompt, psha, usha))

    with (out_dir / "responses.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = compute_strict_metrics(records, args.prompt, expected_n=len(built) if args.limit else expected_n,
                                     split=split_name)
    metrics["seed_wall_seconds"] = round(time.time() - t_seed0, 1)
    metrics["n_errors"] = n_err
    metrics_path.write_text(json.dumps(metrics, indent=1))
    print(f"=== seed {seed} ({args.prompt}/{args.protocol}/{args.targets}) summary: n={metrics['n_subjects']} "
          f"inv={metrics['invalid']} unfin={metrics['unfinished_answers']} macro_f1={metrics['macro_f1']} "
          f"pos_f1={metrics['positive_f1']} uar={metrics['uar']} wall={metrics['seed_wall_seconds']}s ===",
          flush=True)

    return (not stopped_budget) and (n_err == 0) and metrics["complete"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--prompt", required=True, choices=("manyshot_phq8", "v3_decide", "zeroshot_phq8"))
    ap.add_argument("--protocol", default="default", choices=("default", "traindev-folds"))
    ap.add_argument("--targets", default="test", choices=("test", "traindev"))
    ap.add_argument("--folds-csv", default=str(PROJECT_ROOT / "experiments/manyshot_qwen_explain/daic_traindev142_cv5_seed100_folds.csv"))
    ap.add_argument("--seeds", required=True, help="Space- or comma-separated list of integer seeds")
    ap.add_argument("--model-dir", default="/gpfs/scratch/etur92/ozu647717/models/Qwen4-35B-A3B")
    ap.add_argument("--served-model", default="qwen4-35b-a3b")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="0 = default (768 for manyshot_phq8/zeroshot_phq8, 256 for v3_decide)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--thinking-key", default="enable_thinking")
    ap.add_argument("--time-budget-min", type=float, default=108.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-determinism", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.max_tokens <= 0:
        args.max_tokens = 768 if args.prompt in ("manyshot_phq8", "zeroshot_phq8") else 256

    manifest_path = Path(args.manifest)
    manifest_sha = sha256_file(manifest_path)
    ref_sha = qme.REFERENCE_MANIFEST_SHA256["daic"]
    if manifest_sha != ref_sha:
        raise SystemExit(f"DAIC manifest SHA256 mismatch: {manifest_sha} != {ref_sha}")

    subjects = qme.load_subjects("daic", manifest_path)
    folds = None
    folds_sha = None
    if args.protocol == "traindev-folds":
        if args.prompt != "manyshot_phq8":
            raise SystemExit("--protocol traindev-folds requires --prompt manyshot_phq8")
        folds_path = Path(args.folds_csv)
        folds_sha = sha256_file(folds_path)
        if folds_sha != qme.DAIC_TRAINDEV142_FOLDS_SHA256:
            raise SystemExit(f"DAIC traindev142 folds SHA256 mismatch: {folds_sha} != {qme.DAIC_TRAINDEV142_FOLDS_SHA256}")
        td_subjects = {sid: s for sid, s in subjects.items() if s["split"] in qme.DAIC_SHOT_SPLITS}
        folds = qme.load_folds(folds_path, "daic", td_subjects)

    seeds = [int(x) for x in args.seeds.replace(",", " ").split() if x.strip()]
    t_job_start = time.time()

    all_ok = True
    for s in seeds:
        ok = run_seed(args, subjects, manifest_sha, s, t_job_start, folds=folds, folds_sha=folds_sha)
        if not ok:
            all_ok = False
            break
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
