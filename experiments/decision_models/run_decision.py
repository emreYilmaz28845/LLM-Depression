"""Decision models on DAIC-WOZ transcripts: zero-shot scoring and LoRA fine-tuning, direct label only.

One choice question per participant with the options Depressed and Non-depressed, in that order (``--reverse-options``
swaps them). The option with the higher probability wins, an exact tie counts as depressed; no threshold is tuned.
``--prompt`` picks the instruction text: ``v3_decide`` is the direct-label zero-shot prompt of the paper without its JSON
answer format, ``promptcontext_v1`` the older prompt of the Qwen3.8-27B LoRA runs. The text goes into the question,
because some of these models are told to ignore instructions inside the state. ``--backend qwen`` scores Qwen3.8-27B
with promptcontext_v1 itself.

  zeroshot: score every participant with the released weights.
  lora:     train on the official train split (107), pick the epoch on the official dev split (35) by
            macro-F1, then score the official test split (47) once with the picked adapter.

Recipe = the Qwen3.8-27B DAIC text LoRA recipe (rank 16, alpha 32, dropout .05, lr 2e-4, warmup .1,
effective batch 16, up to 20 epochs, patience 3; full-attention projections and MLPs only). ``--backend`` picks the
model family: nemotron, onejev (Elephant-1, Bison-1), strands, pplx (see backends.py).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import time
from pathlib import Path

from experiments.manyshot_qwen_explain.prompt_v3 import DECIDE_FORMAT, system_prompt_decide

# System text and question of the Qwen3.8-27B DAIC text LoRA runs (promptcontext_v1), byte for byte.
GUIDANCE = (
    "You are classifying a participant's depression study label from the provided transcript. Use the recording "
    "context below to interpret the input. Possible relevant signs include persistent low mood, loss of interest, "
    "hopelessness, and changes in sleep or energy. A question's topic or a single phrase is not conclusive. The label "
    "belongs to the participant, even when the input is only one session. Make a research label prediction, not a "
    "clinical diagnosis.\n\nRecording context: This is an English semi-structured interview with the virtual "
    "interviewer Ellie. It mixes everyday conversation with questions about mood, sleep, diagnosis, and treatment. "
    "The study uses a PHQ-8 binary label associated with a threshold of 10.")
QUESTION = "Based on the transcript, determine whether the subject is Depressed or Non-depressed."
LABELS = ("Non-depressed", "Depressed")  # index = label id


def v3_instructions() -> str:
    """The paper's v3_decide prompt for DAIC; the options of the question replace the JSON answer format."""
    text, sep, rest = system_prompt_decide("daic", 0).partition("\n\n" + DECIDE_FORMAT)
    if not sep or rest:
        raise RuntimeError("v3_decide no longer ends with its answer format.")
    return text


INSTRUCTIONS = {"promptcontext_v1": f"{GUIDANCE}\n\n{QUESTION}", "v3_decide": v3_instructions()}
LORA_TARGETS = r"(?:model\.)?(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
MAX_VERIFY_GAP = 0.05  # bf16 kernel rounding moves probabilities by up to about .03
SPLIT_SIZES = {"train": 107, "val": 35, "test": 47}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_subjects(manifest: Path) -> list[dict]:
    subjects: dict[str, dict] = {}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rec = {"subject_id": str(r["subject_id"]), "split": str(r["split_original"]), "label": int(r["label"]),
               "transcript": r["full_participant_transcript"]}
        if subjects.setdefault(rec["subject_id"], rec) != rec:
            raise ValueError("Manifest rows of one participant disagree on split, label or transcript.")
        if not rec["transcript"].strip():
            raise ValueError("Empty transcript.")
    order = {"train": 0, "val": 1, "test": 2}
    return sorted(subjects.values(), key=lambda s: (order[s["split"]], int(s["subject_id"])))


def build_request(transcript: str, reverse: bool = False, prompt: str = "promptcontext_v1") -> dict:
    options = LABELS if reverse else LABELS[::-1]
    return {"state": {"transcript": transcript},
            "questions": {"label": {"type": "choice", "instructions": INSTRUCTIONS[prompt],
                                    "criteria": dict.fromkeys(options)}}}


def option_index(options) -> list[int]:
    """Positions of (Non-depressed, Depressed) among the rendered options."""
    if sorted(options) != sorted(LABELS):
        raise RuntimeError(f"Unexpected options {options}")
    return [list(options).index(name) for name in LABELS]


def metrics(rows: list[dict]) -> dict:
    y = [r["label"] for r in rows]
    p = [r["p_depressed"] for r in rows]
    pred = [int(v >= 0.5) for v in p]
    tp = sum(a and b for a, b in zip(y, pred))
    fp = sum((not a) and b for a, b in zip(y, pred))
    fn = sum(a and (not b) for a, b in zip(y, pred))
    tn = len(y) - tp - fp - fn

    def f1(t, a, b):
        return 2 * t / (2 * t + a + b) if t else 0.0

    pos = [v for v, a in zip(p, y) if a]
    neg = [v for v, a in zip(p, y) if not a]
    auroc = (sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
             if pos and neg else None)
    return {"n": len(y), "n_pos": len(pos), "pred_pos": sum(pred), "errors": fp + fn,
            "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2, "pos_f1": f1(tp, fp, fn),
            "uar": (tp / len(pos) + tn / len(neg)) / 2 if pos and neg else None, "auroc": auroc,
            "brier": sum((v - a) ** 2 for v, a in zip(p, y)) / len(y)}


def compare_with_reference(rows: list[dict], reference: Path) -> dict:
    ref = {str(r["subject_id"]): r for r in map(json.loads, reference.read_text().splitlines())}
    common = [r for r in rows if r["subject_id"] in ref]
    diffs = [abs(r["p_depressed"] - ref[r["subject_id"]]["noul_depressed"]) for r in common]
    return {"n": len(common),
            "same_transcript": sum(r["transcript_sha256"] == ref[r["subject_id"]]["transcript_sha256"] for r in common),
            "max_abs_diff": max(diffs), "mean_abs_diff": sum(diffs) / len(diffs),
            "decision_flips": sum((r["p_depressed"] >= 0.5) != (ref[r["subject_id"]]["noul_depressed"] >= 0.5)
                                  for r in common)}


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup then linear decay to zero; ``step`` counts optimizer steps already taken."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def lora_modules(names) -> dict[str, int]:
    """How many modules of each projection carry an adapter."""
    out: dict[str, int] = {}
    for n in names:
        if n.endswith(".lora_A"):
            leaf = n.split(".")[-2]
            out[leaf] = out.get(leaf, 0) + 1
    return out


def check_lora_modules(reached: dict, n_layers: int, layer_types: list[str], shared_kv: bool) -> None:
    """Every MLP and every (non-linear) attention layer must be reached. Gemma 4 31B has no v_proj in its
    full-attention layers; Qwen3.5's linear-attention layers have no self_attn."""
    n_attn = n_layers - layer_types.count("linear_attention")
    n_v = n_attn - (layer_types.count("full_attention") if shared_kv else 0)
    want = {**dict.fromkeys(("gate_proj", "up_proj", "down_proj"), n_layers),
            **dict.fromkeys(("q_proj", "k_proj", "o_proj"), n_attn), "v_proj": n_v}
    if reached != want:
        raise RuntimeError(f"LoRA reached {reached}, expected {want}.")


def peak_gb(torch) -> list[float]:
    return [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())]


def batches(indices: list[int], size: int) -> list[list[int]]:
    return [indices[i:i + size] for i in range(0, len(indices), size)]


class Nemotron:
    def __init__(self, path: str, build_request):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.build_request = torch, build_request
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
        self.model.eval()

    def encode(self, transcript: str) -> dict:
        (batch,) = self.model.prepare_decisions(self.build_request(transcript), tokenizer=self.tokenizer)
        self.pick = option_index(batch.questions[0]["options"])
        return batch.model_inputs

    def logits(self, inputs: dict):
        """Two option logits in (non-depressed, depressed) order; the released temperature for choice is 1."""
        return self.model(**inputs).float()[self.pick]


def score(backend, subjects: list[dict]) -> list[dict]:
    torch = backend.torch
    backend.model.eval()
    out = []
    for s in subjects:
        inputs = backend.encode(s["transcript"])
        with torch.inference_mode():
            logits = backend.logits(inputs)
        if logits.shape != (2,) or not torch.isfinite(logits).all():
            raise RuntimeError("Expected two finite option logits.")
        out.append({"subject_id": s["subject_id"], "split": s["split"], "label": s["label"],
                    "p_depressed": float(logits.softmax(-1)[1]), "logits": logits.tolist(),
                    "n_tokens": int(inputs["input_ids"].shape[1]),
                    "transcript_sha256": sha256_text(s["transcript"])})
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def by_split(rows: list[dict]) -> dict:
    return {sp: metrics([r for r in rows if r["split"] == sp])
            for sp in SPLIT_SIZES if any(r["split"] == sp for r in rows)}


def train(backend, subjects: list[dict], args, out: Path) -> dict:
    torch = backend.torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    tr = [s for s in subjects if s["split"] == "train"]
    dev = [s for s in subjects if s["split"] == "val"]
    test = [s for s in subjects if s["split"] == "test"]
    if args.limit:
        tr, dev, test = tr[:args.limit], dev[:args.limit], []
    peft_model = get_peft_model(backend.model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=LORA_TARGETS))
    text = backend.model.config.get_text_config()
    reached = lora_modules(n for n, _ in backend.model.named_modules())
    print(json.dumps({"lora_modules": reached}), flush=True)
    check_lora_modules(reached, text.num_hidden_layers, list(getattr(text, "layer_types", None) or []),
                       bool(getattr(text, "attention_k_eq_v", False)))
    backend.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in backend.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = max(1, round(0.1 * total))
    inputs = [backend.encode(s["transcript"]) for s in tr]
    rng = random.Random(args.seed)
    history, best, best_state, stale, step = [], None, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = list(range(len(tr)))
        rng.shuffle(order)
        backend.model.train()
        losses = []
        for group in batches(order, args.batch):
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_factor(step, total, warmup)
            for i in group:
                logits = backend.logits(inputs[i])
                target = torch.tensor([tr[i]["label"]], device=logits.device)
                loss = torch.nn.functional.cross_entropy(logits[None], target)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss.")
                (loss / len(group)).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        dev_rows = score(backend, dev)
        m = metrics(dev_rows)
        dev_nll = -sum(math.log(max(r["p_depressed"] if r["label"] else 1 - r["p_depressed"], 1e-12))
                       for r in dev_rows) / len(dev_rows)
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "dev_nll": dev_nll, "dev": m,
                        "seconds": time.time() - t0, "peak_gb": peak_gb(torch)})
        print(json.dumps(history[-1]), flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if best is None or m["macro_f1"] > best["dev"]["macro_f1"]:
            best, stale = history[-1], 0
            best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(peft_model).items()}
            write_jsonl(out / "dev_predictions.jsonl", dev_rows)
        else:
            stale += 1
            if stale >= args.patience:
                break
    set_peft_model_state_dict(peft_model, best_state)
    peft_model.save_pretrained(out / "best_adapter")
    check = metrics(score(backend, dev))
    result = {"best_epoch": best["epoch"], "epochs_run": len(history), "optimizer_steps": step,
              "dev_at_best": best["dev"], "dev_reloaded": check}
    if check != best["dev"]:
        raise RuntimeError(f"Reloaded best adapter does not reproduce its dev metrics: {check}")
    if test:
        rows = score(backend, test)
        write_jsonl(out / "test_predictions.jsonl", rows)
        result["test"] = metrics(rows)
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=("zeroshot", "lora"))
    p.add_argument("--model", required=True)
    p.add_argument("--backend", choices=("nemotron", "onejev", "strands", "pplx", "qwen"), default="nemotron")
    p.add_argument("--prompt", choices=tuple(INSTRUCTIONS), required=True)
    p.add_argument("--reverse-options", action="store_true", help="List Non-depressed first.")
    p.add_argument("--adapter", help="qwen only: a LoRA adapter to score, to check this path against its recorded scores.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Pilot jsonl to compare with, participant by participant.")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--limit", type=int, default=0, help="Smoke run: first N of train and dev, test never scored.")
    p.add_argument("--code-commit", default="unknown")
    args = p.parse_args(argv)
    if args.backend == "qwen" and (args.mode != "zeroshot" or args.reverse_options or args.prompt != "promptcontext_v1"):
        raise SystemExit("The qwen backend only scores, with promptcontext_v1.")
    if args.adapter and args.backend != "qwen":
        raise SystemExit("--adapter is for the qwen backend.")
    sha = sha256_file(args.manifest)
    if sha != args.manifest_sha256:
        raise SystemExit(f"Manifest sha256 is {sha}")
    subjects = load_subjects(args.manifest)
    sizes = {sp: sum(s["split"] == sp for s in subjects) for sp in SPLIT_SIZES}
    if sizes != SPLIT_SIZES:
        raise SystemExit(f"Unexpected split sizes {sizes}")
    args.out.mkdir(parents=True, exist_ok=True)
    import peft
    import torch
    import transformers
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(instructions=INSTRUCTIONS[args.prompt], options=list(LABELS if args.reverse_options else LABELS[::-1]), versions={
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        gpu=torch.cuda.get_device_name(0), n_gpus=torch.cuda.device_count())
    (args.out / "run_config.json").write_text(json.dumps(config, indent=1))
    t0 = time.time()
    request = functools.partial(build_request, reverse=args.reverse_options, prompt=args.prompt)
    if args.backend == "nemotron":
        backend = Nemotron(args.model, request)
    elif args.backend == "qwen":
        from experiments.decision_models.backends import Qwen
        backend = Qwen(args.model, GUIDANCE, QUESTION, LABELS, args.adapter)
    else:
        from experiments.decision_models.backends import BACKENDS
        backend = BACKENDS[args.backend](args.model, request)
    load_s = time.time() - t0
    t0 = time.time()
    if args.mode == "zeroshot":
        if args.adapter:
            subjects = [s for s in subjects if s["split"] == "test"]  # the adapter was fitted on train and dev
        elif args.limit:
            subjects = [s for s in subjects if s["split"] == "train"][:args.limit]
        rows = score(backend, subjects)
        write_jsonl(args.out / "predictions.jsonl", rows)
        result = {"metrics": by_split(rows)}
        if hasattr(backend, "verify"):
            result["verify"] = backend.verify([s["transcript"] for s in subjects if s["split"] == "train"][:3])
        if args.reference:
            result["vs_pilot"] = compare_with_reference(rows, args.reference)
    else:
        result = train(backend, subjects, args, args.out)
    result.update(load_seconds=load_s, run_seconds=time.time() - t0,
                  peak_gb=peak_gb(torch))
    (args.out / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)
    check = result.get("verify")
    if check and check.get("mean_probability_gap", check["max_probability_gap"]) > MAX_VERIFY_GAP:
        raise SystemExit(f"This path does not reproduce the released runtime: {check}")


if __name__ == "__main__":
    main()
