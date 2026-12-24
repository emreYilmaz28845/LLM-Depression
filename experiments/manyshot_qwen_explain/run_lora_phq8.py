"""Run Qwen3.8-27B LoRA adapters with the zero-shot PHQ-8 item-scoring prompt.

Reuses the exact data loaders, tokenizer chat template, ``zeroshot_phq8`` system/user prompts
(``claude_zeroshot_v4`` for DAIC, ``zeroshot_phq8_turkish`` for Turkish), greedy decoding
(``enable_thinking=False``), and PHQ-8 item parser from ``run_qwen_manyshot_explain.py``.

Loads the base Qwen3.8-27B model once on GPU and swaps PEFT LoRA adapters across runs/folds
without reloading base weights. Enforces ``best_model`` checkpoints only (never ``last_model``)
and verifies non-zero LoRA adapter norms before running inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.manyshot_claude import run_claude_manyshot as claude_prompts  # noqa: E402
from experiments.manyshot_qwen_explain import prompt_phq8_yesno  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import LABEL_TEXT  # noqa: E402
from experiments.manyshot_qwen_explain.run_qwen_manyshot_explain import (  # noqa: E402
    DAIC_EVAL_SPLIT,
    REFERENCE_FOLDS_SHA256,
    REFERENCE_MANIFEST_SHA256,
    Renderer,
    _auroc,
    _spearman,
    fold_mean_metrics,
    load_folds,
    load_subjects,
    metrics,
    plan,
    sha256_file,
    sha256_ids,
    sha256_text,
)

_clock = time.monotonic


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
        ).stdout.strip()
    except OSError:
        return ""


def validate_best_model_dir(adapter_dir: Path) -> dict[str, Any]:
    """Ensure checkpoint is ``best_model`` (never ``last_model``) and collect provenance hashes."""
    if adapter_dir.name != "best_model":
        raise ValueError(f"Refusing non-best_model checkpoint: {adapter_dir}")
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter_dir}")
    run_cfg_path = adapter_dir.parent / "run_config.yaml"
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "adapter_dir": str(adapter_dir.resolve()),
        "checkpoint_role": "best_model",
        "adapter_config_sha256": sha256_file(cfg_path),
        "adapter_weights_sha256": sha256_file(weights_path),
        "run_config_path": str(run_cfg_path.resolve()) if run_cfg_path.is_file() else None,
        "run_config_sha256": sha256_file(run_cfg_path) if run_cfg_path.is_file() else None,
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "peft_version": adapter_cfg.get("peft_version"),
        "base_model_name_or_path": adapter_cfg.get("base_model_name_or_path"),
    }


def _pearson(a: list[float], b: list[float]) -> float:
    if len(a) < 2:
        return float("nan")
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    return cov / (va * vb) ** 0.5 if va and vb else float("nan")


def compute_phq8_metrics(records: list[dict], dataset: str, has_folds: bool = False) -> dict[str, Any]:
    """Compute strict binary metrics (INVALID = wrong) + PHQ-8 score distribution & correlation."""
    out: dict[str, Any] = {
        "pooled": metrics(records),
        "finished": sum(bool(r.get("finished")) for r in records),
        "truncated": sum(not r.get("finished") for r in records),
        "invalid_rate": round(sum(r.get("pred") is None for r in records) / len(records), 4) if records else 0.0,
    }
    if has_folds and records and all("fold" in r for r in records):
        out["fold_mean"] = fold_mean_metrics(records)

    valid = [r for r in records if r.get("phq8_total") is not None]
    out["n_valid_phq8"] = len(valid)
    if valid:
        totals = [float(r["phq8_total"]) for r in valid]
        mean_t = sum(totals) / len(totals)
        sd_t = (sum((x - mean_t) ** 2 for x in totals) / max(len(totals) - 1, 1)) ** 0.5 if len(totals) > 1 else 0.0
        out["phq8_total_stats"] = {
            "mean": round(mean_t, 4),
            "sd": round(sd_t, 4),
            "min": int(min(totals)),
            "max": int(max(totals)),
        }
        y_valid = [int(r["label"]) for r in valid]
        if len(set(y_valid)) == 2:
            out["auroc_phq8_total"] = round(_auroc(y_valid, totals), 4)
        # Score correlation when continuous gold score is present (BDI-II for Turkish, PHQ-8 if attached for DAIC)
        scored = [(float(r["phq8_total"]), float(r["score"])) for r in valid if r.get("score") is not None]
        if len(scored) >= 2:
            preds_s = [p for p, _ in scored]
            golds_s = [g for _, g in scored]
            sp = _spearman(preds_s, golds_s)
            pr = _pearson(preds_s, golds_s)
            corr: dict[str, Any] = {
                "n": len(scored),
                "gold_scale": "bdi_ii" if dataset == "turkish" else "phq8",
                "spearman": None if math.isnan(sp) else round(sp, 4),
                "pearson": None if math.isnan(pr) else round(pr, 4),
            }
            if dataset == "daic":
                diffs = [p - g for p, g in scored]
                corr["mae"] = round(sum(abs(d) for d in diffs) / len(diffs), 4)
                corr["rmse"] = round((sum(d * d for d in diffs) / len(diffs)) ** 0.5, 4)
                corr["bias"] = round(sum(diffs) / len(diffs), 4)
            out["score_correlation"] = corr
    return out


class QwenLoRAGenerator:
    """Base Qwen3.8-27B loaded once on GPU with hot-swappable PEFT LoRA adapters."""

    def __init__(self, model_dir: Path, chunk: int):
        import copy  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from src.model.qwen38_lora import resolve_qwen38_model_class  # noqa: PLC0415

        self.copy_mod = copy
        self.torch = torch
        self.base_model = resolve_qwen38_model_class(model_dir).from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            local_files_only=True,
        )
        self.base_model.eval()
        self.peft_model = None
        self.active_adapter_name: str | None = None
        self.decoder = self.base_model.model.language_model
        self.head = self.base_model.lm_head
        self.device = self.decoder.embed_tokens.weight.device
        self.chunk = chunk

    def activate_adapter(self, adapter_dir: Path, adapter_name: str) -> dict[str, Any]:
        """Load and activate a LoRA adapter; delete the previous adapter to keep VRAM flat."""
        from peft import PeftModel  # noqa: PLC0415

        torch = self.torch
        prev = self.active_adapter_name
        if self.peft_model is None:
            self.peft_model = PeftModel.from_pretrained(
                self.base_model,
                str(adapter_dir),
                adapter_name=adapter_name,
                is_trainable=False,
            )
            self.peft_model.eval()
        else:
            if adapter_name in getattr(self.peft_model, "peft_config", {}):
                self.peft_model.set_adapter(adapter_name)
            else:
                self.peft_model.load_adapter(str(adapter_dir), adapter_name=adapter_name, is_trainable=False)
                self.peft_model.set_adapter(adapter_name)
            if prev and prev != adapter_name and prev in getattr(self.peft_model, "peft_config", {}):
                self.peft_model.delete_adapter(prev)
                torch.cuda.empty_cache()

        self.active_adapter_name = adapter_name
        self.decoder = self.peft_model.base_model.model.model.language_model
        self.head = self.peft_model.base_model.model.lm_head
        self.device = self.decoder.embed_tokens.weight.device

        # Verify non-zero LoRA B weights are loaded and active
        lora_b_sq = 0.0
        lora_b_count = 0
        for name, param in self.peft_model.named_parameters():
            if f"lora_B.{adapter_name}" in name:
                lora_b_sq += float(param.detach().float().pow(2).sum().item())
                lora_b_count += 1
        lora_b_norm = lora_b_sq ** 0.5
        if lora_b_count == 0 or lora_b_norm <= 0.0:
            raise RuntimeError(
                f"LoRA adapter {adapter_name} from {adapter_dir} appears inactive "
                f"(lora_B tensors={lora_b_count}, norm={lora_b_norm})."
            )
        return {
            "active_adapter": adapter_name,
            "lora_b_tensors": lora_b_count,
            "lora_b_l2_norm": round(lora_b_norm, 4),
        }

    def run(self, ids: list[int], cache):
        torch = self.torch
        hidden = []
        with torch.inference_mode():
            for start in range(0, len(ids), self.chunk):
                piece = torch.tensor([ids[start:start + self.chunk]], dtype=torch.long, device=self.device)
                out = self.decoder(input_ids=piece, past_key_values=cache, use_cache=True, return_dict=True)
                cache = out.past_key_values
                hidden.append(out.last_hidden_state[0])
        return cache, torch.cat(hidden, 0)

    def prefill(self, ids: list[int]):
        cache, _ = self.run(ids, None)
        return cache

    def copy(self, cache):
        return self.copy_mod.deepcopy(cache)

    def peak_gb(self) -> list[float]:
        cuda = self.torch.cuda
        return [round(cuda.max_memory_allocated(i) / 2**30, 1) for i in range(cuda.device_count())]

    def logprobs(self, hidden):
        torch = self.torch
        with torch.inference_mode():
            logits = self.head(hidden.to(self.head.weight.device)).float()
            return torch.log_softmax(logits, dim=-1)

    def generate(self, cache, suffix: list[int], max_new: int, eos: set[int]) -> tuple[list[int], bool]:
        cache, h = self.run(suffix, cache)
        last = h[-1:]
        out: list[int] = []
        for _ in range(max_new):
            nxt = int(self.logprobs(last)[0].argmax().item())
            out.append(nxt)
            if nxt in eos:
                return out, True
            cache, h = self.run([nxt], cache)
            last = h[-1:]
        return out, False


def build_daic_tasks(subjects: dict[str, dict]) -> list[dict]:
    targets = sorted(
        (s for s in subjects.values() if s["split"] == DAIC_EVAL_SPLIT),
        key=lambda s: int(s["subject_id"]),
    )
    return [{"target": t, "shots": []} for t in targets]


def build_turkish_fold_tasks(subjects: dict[str, dict], folds: dict[str, dict]) -> list[dict]:
    """Group Turkish subjects by their LoRA outer fold so each fold uses its own fold adapter."""
    tasks = []
    for t in sorted(subjects.values(), key=lambda s: (folds[s["subject_id"]]["fold"], s["subject_id"])):
        k = folds[t["subject_id"]]["fold"]
        if t["subject_id"] in folds[t["subject_id"]]["train"]:
            raise AssertionError(f"Subject {t['subject_id']} leaked into fold {k} train set.")
        tasks.append({"target": t, "shots": [], "fold": k})
    return tasks


def load_done_records(resp_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not resp_path.is_file():
        return done
    for line in resp_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = str(r["subject_id"])
        if sid in done:
            raise ValueError(f"Duplicate subject {sid} in {resp_path}")
        done[sid] = r
    return done


def execute_run_spec(
    spec: dict[str, Any],
    model_dir: Path,
    tok,
    gen: QwenLoRAGenerator | None,
    *,
    max_new_tokens: int,
    prefill_chunk: int,
    time_budget_min: float,
    started_monotonic: float,
    allow_other_manifest: bool = False,
    metrics_only: bool = False,
    plan_only: bool = False,
    limit: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run one spec (either single-adapter DAIC or 5-fold Turkish). Returns (completed_all, summary)."""
    run_name = str(spec["name"])
    dataset = str(spec["dataset"])
    manifest = Path(spec["manifest"])
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    resp_path = out_dir / "responses.jsonl"

    manifest_sha = sha256_file(manifest)
    if not allow_other_manifest and manifest_sha != REFERENCE_MANIFEST_SHA256[dataset]:
        raise SystemExit(
            f"[{run_name}] Manifest sha256 {manifest_sha[:12]} != reference "
            f"{REFERENCE_MANIFEST_SHA256[dataset][:12]}."
        )
    subjects = load_subjects(dataset, manifest)

    folds_csv: Path | None = Path(spec["folds_csv"]) if spec.get("folds_csv") else None
    folds_sha: str | None = None
    if dataset == "daic":
        tasks = build_daic_tasks(subjects)
        adapter_map = {"single": validate_best_model_dir(Path(spec["adapter_dir"]))}
    elif dataset == "turkish":
        if folds_csv is None:
            raise ValueError(f"[{run_name}] Turkish LoRA requires folds_csv.")
        folds_sha = sha256_file(folds_csv)
        if not allow_other_manifest and folds_sha != REFERENCE_FOLDS_SHA256:
            raise SystemExit(
                f"[{run_name}] Fold file sha256 {folds_sha[:12]} != reference {REFERENCE_FOLDS_SHA256[:12]}."
            )
        folds = load_folds(folds_csv, dataset, subjects)
        tasks = build_turkish_fold_tasks(subjects, folds)
        raw_map = spec["adapter_by_fold"]
        adapter_map = {str(k): validate_best_model_dir(Path(v)) for k, v in sorted(raw_map.items(), key=lambda kv: int(kv[0]))}
        needed_folds = {str(t["fold"]) for t in tasks}
        if not needed_folds.issubset(set(adapter_map)):
            raise ValueError(f"[{run_name}] Missing fold adapters for {sorted(needed_folds - set(adapter_map))}.")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if limit:
        tasks = tasks[:limit]

    done = load_done_records(resp_path)
    sys_text = prompt_phq8_yesno.phq8_system_prompt(dataset, yesno=False)
    info: dict[str, Any] = {
        "experiment": f"Qwen3.8-27B LoRA + zero-shot PHQ-8 item scoring ({run_name})",
        "run_name": run_name,
        "dataset": dataset,
        "prompt": "zeroshot_phq8",
        "prompt_version": "claude_zeroshot_v4" if dataset == "daic" else "zeroshot_phq8_turkish",
        "system_prompt": sys_text,
        "system_prompt_sha256": sha256_text(sys_text),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": manifest_sha,
        "manifest_is_reference": manifest_sha == REFERENCE_MANIFEST_SHA256[dataset],
        "folds_csv": str(folds_csv.resolve()) if folds_csv else None,
        "folds_sha256": folds_sha,
        "model_dir": str(model_dir),
        "adapters": adapter_map,
        "decoding": {"greedy": True, "enable_thinking": False, "max_new_tokens": max_new_tokens},
        "prefill_chunk": prefill_chunk,
        "n_subjects": len(subjects),
        "n_targets": len(tasks),
        "git_commit": git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version()},
    }

    if metrics_only:
        records = [done[t["target"]["subject_id"]] for t in tasks if t["target"]["subject_id"] in done]
        summary = compute_phq8_metrics(records, dataset, has_folds=(dataset == "turkish"))
        summary["complete"] = len(records) == len(tasks)
        summary["n_done"] = len(records)
        summary["n_expected"] = len(tasks)
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary["complete"], summary

    renderer = Renderer(tok)
    planned = plan(dataset, tasks, renderer, prompt="zeroshot_phq8")
    prompt_tokens = [len(p["prefix_ids"]) + len(p["suffix_ids"]) for p in planned]
    info["prompt_tokens"] = {"min": min(prompt_tokens), "max": max(prompt_tokens)}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[{run_name}] PLAN targets={len(planned)} done={len(done)} tokens={min(prompt_tokens)}..{max(prompt_tokens)}", flush=True)
    if plan_only:
        return True, {"planned": len(planned), "done": len(done)}

    assert gen is not None
    import peft  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    info["versions"]["transformers"] = transformers.__version__
    info["versions"]["peft"] = peft.__version__
    eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)}

    adapter_checks: dict[str, Any] = {}
    prefix_key, prefix_cache = None, None
    current_adapter_key = None
    slowest: float | None = None
    stopped_early = False

    for k, p in enumerate(planned):
        sid = p["target"]["subject_id"]
        if sid in done:
            continue
        if time_budget_min and slowest is not None and (
            _clock() - started_monotonic + 1.25 * slowest > time_budget_min * 60
        ):
            print(
                f"[{run_name}] TIME BUDGET reached at {k}/{len(planned)} "
                f"({(_clock() - started_monotonic) / 60:.1f}/{time_budget_min} min); stopping cleanly.",
                flush=True,
            )
            stopped_early = True
            break

        adapter_key = str(p["fold"]) if dataset == "turkish" else "single"
        if adapter_key != current_adapter_key:
            adapter_meta = adapter_map[adapter_key]
            adapter_name = f"{run_name}_{adapter_key}"
            check = gen.activate_adapter(Path(adapter_meta["adapter_dir"]), adapter_name)
            adapter_checks[adapter_key] = check
            current_adapter_key = adapter_key
            prefix_key, prefix_cache = None, None  # prefix KV cache MUST be recomputed for new LoRA weights!
            print(
                f"[{run_name}] LOADED adapter={adapter_name} lora_B_norm={check['lora_b_l2_norm']} "
                f"tensors={check['lora_b_tensors']}",
                flush=True,
            )

        t_start = _clock()
        t0 = time.time()
        if p["prefix_sha256"] != prefix_key:
            prefix_cache = None
            prefix_cache = gen.prefill(p["prefix_ids"])
            prefix_key = p["prefix_sha256"]
        t_prefix = time.time() - t0
        gen_ids, finished = gen.generate(gen.copy(prefix_cache), p["suffix_ids"], max_new_tokens, eos)
        t_gen = time.time() - t0 - t_prefix
        answer = tok.decode([i for i in gen_ids if i not in eos], skip_special_tokens=False)
        pred, explanation, items = claude_prompts.parse_items_answer(answer)

        rec: dict[str, Any] = {
            "subject_id": sid,
            "label": p["target"]["label"],
            "score": p["target"]["score"],
            "pred": pred,
            "pred_text": LABEL_TEXT.get(pred, "INVALID"),
            "phq8_items": items,
            "phq8_total": sum(items) if items is not None else None,
            "explanation": explanation,
            "raw_answer": answer,
            "finished": finished,
            "n_generated_tokens": len(gen_ids),
            "prompt_tokens": len(p["prefix_ids"]) + len(p["suffix_ids"]),
            "prefix_sha256": p["prefix_sha256"],
            "suffix_sha256": sha256_ids(p["suffix_ids"]),
            "adapter_key": adapter_key,
            "adapter_dir": adapter_map[adapter_key]["adapter_dir"],
            "seconds": {
                "prefix": round(t_prefix, 1),
                "generate": round(t_gen, 1),
                "total": round(time.time() - t0, 1),
            },
        }
        if "fold" in p:
            rec["fold"] = p["fold"]
        if hasattr(gen, "peak_gb"):
            rec["peak_gpu_gb"] = gen.peak_gb()

        with resp_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done[sid] = rec
        elapsed = _clock() - t_start
        slowest = elapsed if slowest is None else max(slowest, elapsed)
        # Never print Turkish subject IDs or text to stdout logs
        fold_str = f" fold={p['fold']}" if "fold" in p else ""
        print(
            f"[{run_name}] {len(done)}/{len(planned)}{fold_str} pred={rec['pred_text']} "
            f"phq8={rec['phq8_total']} toks={len(gen_ids)} fin={finished} t={rec['seconds']['total']}s",
            flush=True,
        )

    info["adapter_checks"] = adapter_checks
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    records = [done[t["target"]["subject_id"]] for t in planned if t["target"]["subject_id"] in done]
    summary = compute_phq8_metrics(records, dataset, has_folds=(dataset == "turkish"))
    summary["complete"] = (len(records) == len(planned)) and not stopped_early
    summary["n_done"] = len(records)
    summary["n_expected"] = len(planned)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{run_name}] SUMMARY complete={summary['complete']} done={len(records)}/{len(planned)} pooled={summary['pooled']}", flush=True)
    return summary["complete"], summary


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-json", required=True, type=Path, help="JSON list of run specs.")
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--prefill-chunk", type=int, default=8192)
    p.add_argument("--time-budget-min", type=float, default=105.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--allow-other-manifest", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--metrics-only", action="store_true")
    return p.parse_args(argv)


def main(argv=None, generator_factory=None) -> None:
    started = _clock()
    args = parse_args(argv)
    specs = json.loads(args.runs_json.read_text(encoding="utf-8"))
    if not isinstance(specs, list) or not specs:
        raise ValueError("--runs-json must contain a non-empty JSON list of run specs.")

    tok = None
    gen = None
    if not args.metrics_only:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        if not args.plan_only:
            gen = (generator_factory or QwenLoRAGenerator)(args.model_dir, args.prefill_chunk)

    all_complete = True
    for spec in specs:
        complete, _ = execute_run_spec(
            spec,
            args.model_dir,
            tok,
            gen,
            max_new_tokens=args.max_new_tokens,
            prefill_chunk=args.prefill_chunk,
            time_budget_min=args.time_budget_min,
            started_monotonic=started,
            allow_other_manifest=args.allow_other_manifest,
            metrics_only=args.metrics_only,
            plan_only=args.plan_only,
            limit=args.limit,
        )
        if not complete:
            all_complete = False
            break  # time budget hit; resume in next link

    print(f"DONE all_complete={all_complete} elapsed_min={(_clock() - started) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
