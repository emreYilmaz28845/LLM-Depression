"""Decision faithfulness, confidence and sampling probe for Qwen3.8 v3_advisor (DAIC official test 47).

Cenk Hoca, OZY-157 sub-issues (2026-12-03) + meeting notes (2026-12-05):
  OZY-181  confidence = probability of the first label token ("Depressed" vs "Non-depressed") at the label slot;
           how confident are 0-shot and many-shot when they are wrong?
  OZY-179  does Qwen decide from its explanation, or decide first and explain afterwards?
           (a) truncated explanation: keep the first 0/25/50/75/100% of the greedy explanation's words, close
               the string, and read the label-slot distribution (early-answering test, Lanham et al. 2023);
           (b) decision first: force the answer to start with '{"label": "', read the slot, then decode the rest.
  OZY-178  sampling: N answers per target at Qwen's recommended non-thinking settings; does it sometimes get
           its greedy errors right? (Analysis only: the reported metric stays the deterministic greedy one.)

One model load, one prefix prefill per Slurm link; every probe starts from a copy of the cache after the
target suffix. Same prompt, shots and tokenization as run_qwen_manyshot_explain.py (imported, not copied).
Output: OUT/responses.jsonl, one record per target (resumable; mn5_debug_chain.sh counts its lines).

Usage (MN5):  python experiments/papermaxxing/faithfulness_probe.py --manifest M --model-dir D --out-dir OUT \
                  --n-shots 0|142 [--reference-dir GREEDY_RUN] [--samples 10] [--time-budget-min 100]

2026-12-08: also cross-validation folds (--protocol folds --folds-csv F): DAIC 5-fold CV over 189 and Turkish
LoRA outer folds, one prefix per fold, same tasks as run_qwen_manyshot_explain.py --protocol folds. --n-shots is
then optional (default all fold-train shots; 0 = zero-shot twin). --samples 0 skips OZY-178 sampling.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import LABEL_TEXT, LABEL_VALUE_START, parse_answer  # noqa: E402

FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
EXPLANATION_FIRST = re.compile(r'(\{\s*"explanation"\s*:\s*")(.*)("\s*,\s*"label"\s*:\s*")\Z', flags=re.S)
DECISION_FIRST_OPEN = '{"label": "'
# Qwen3 model card, non-thinking mode recommended sampling.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


# --------------------------------------------------------------------------- model helpers (work on any ms.QwenGenerator)


def feed(gen, cache, ids):
    """cache after ids, last hidden state. Consumes cache."""
    cache, h = gen.run(ids, cache)
    return cache, h[-1:]


def decode(gen, cache, last, max_new: int, eos: set[int], pick) -> tuple[list[int], bool]:
    """Decode from (cache, last hidden); pick(logprob row) -> token id. Consumes cache."""
    out: list[int] = []
    for _ in range(max_new):
        nxt = int(pick(gen.logprobs(last)[0]))
        out.append(nxt)
        if nxt in eos:
            return out, True
        cache, last = feed(gen, cache, [nxt])
    return out, False


def greedy_pick(row):
    return row.argmax().item()


def make_sampler(torch, seed: int, temperature: float, top_p: float, top_k: int):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def pick(row):
        logits = row.float().cpu() / temperature
        vals, idx = torch.topk(logits, min(top_k, logits.numel()))
        probs = torch.softmax(vals, -1)
        keep = torch.cumsum(probs, -1) - probs < top_p  # smallest set with mass >= top_p (first always kept)
        probs = probs * keep
        probs = probs / probs.sum()
        return idx[torch.multinomial(probs, 1, generator=g)].item()

    return pick


def slot_probs(gen, last, first_tokens: dict[int, int]) -> dict:
    """Label-slot distribution from the hidden state just before the label value."""
    lp = gen.logprobs(last)[0]
    p = {k: float(lp[t].exp().item()) for k, t in first_tokens.items()}
    top1 = int(lp.argmax().item())
    mass = p[1] + p[0]
    return {"p_depressed": p[1], "p_non_depressed": p[0], "label_mass": mass,
            "conf_depressed": p[1] / mass if mass > 0 else None,
            "slot_pred": 1 if p[1] >= p[0] else 0, "top1_is_label": top1 in first_tokens.values()}


def first_label_tokens(tok, before: str) -> dict[int, int]:
    """First token of each label after `before` (must differ, so one slot read decides)."""
    base = tok(before, add_special_tokens=False)["input_ids"]
    out = {}
    for k in (1, 0):
        full = tok(before + LABEL_TEXT[k], add_special_tokens=False)["input_ids"]
        if full[:len(base)] != base or len(full) == len(base):
            raise ValueError(f"{LABEL_TEXT[k]!r} does not tokenize as a continuation of the answer prefix.")
        out[k] = full[len(base)]
    if out[1] == out[0]:
        raise ValueError("Both labels start with the same token.")
    return out


def truncated_prefixes(answer: str) -> list[dict] | None:
    """Answer text up to the label value, with the explanation cut to each fraction of its words.
    None if the answer does not have the explanation-first layout."""
    ms_ = list(LABEL_VALUE_START.finditer(answer))
    if not ms_:
        return None
    before = answer[:ms_[-1].end()]
    m = EXPLANATION_FIRST.match(before)
    if m is None:
        return None
    head, raw, tail = m.group(1), m.group(2), m.group(3)
    words = raw.split(" ")
    out = []
    for f in FRACTIONS:
        n = round(f * len(words))
        text = before if f == 1.0 else head + " ".join(words[:n]) + tail
        out.append({"fraction": f, "n_words": n, "n_words_total": len(words), "text": text})
    return out


# --------------------------------------------------------------------------- main


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--dataset", choices=("daic", "turkish"), default="daic")
    p.add_argument("--protocol", choices=("official", "folds"), default="official",
                   help="official: DAIC test 47. folds: --folds-csv (DAIC CV 189 / Turkish LoRA outer folds).")
    p.add_argument("--folds-csv", type=Path)
    p.add_argument("--n-shots", type=int, help="0 = zero-shot twin prompt, 142 = all train+dev (official, required). "
                                               "folds: default all fold-train shots.")
    p.add_argument("--reference-dir", type=Path, help="Greedy run of the same prompt: answers are compared.")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--prefill-chunk", type=int, default=8192)
    p.add_argument("--limit", type=int)
    p.add_argument("--time-budget-min", type=float, default=0)
    p.add_argument("--allow-other-manifest", action="store_true", help="Tests only.")
    return p.parse_args(argv)


def main(argv=None, generator_factory=None, tokenizer=None) -> None:
    started = ms._clock()
    args = parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    resp_path = out / "responses.jsonl"
    manifest_sha = ms.sha256_file(args.manifest)
    if manifest_sha != ms.REFERENCE_MANIFEST_SHA256[args.dataset] and not args.allow_other_manifest:
        raise SystemExit(f"Manifest is not the {args.dataset} reference.")
    subjects = ms.load_subjects(args.dataset, args.manifest)
    folds_sha = None
    if args.protocol == "folds":
        if not args.folds_csv:
            raise SystemExit("--protocol folds needs --folds-csv.")
        folds_sha = ms.sha256_file(args.folds_csv)
        ref = ms.DAIC_CV5_FOLDS_SHA256 if args.dataset == "daic" else ms.REFERENCE_FOLDS_SHA256
        if folds_sha != ref and not args.allow_other_manifest:
            raise SystemExit(f"Fold file sha256 {folds_sha[:12]} is not the reference ({ref[:12]}).")
        tasks = ms.build_fold_tasks(subjects, ms.load_folds(args.folds_csv, args.dataset, subjects), 0, args.n_shots)
    else:
        if args.dataset != "daic" or args.n_shots is None:
            raise SystemExit("--protocol official: DAIC only, --n-shots required.")
        tasks = ms.build_tasks("daic", subjects, 0, "v3_advisor", "test", args.n_shots)
    if args.limit:
        tasks = tasks[:args.limit]
    done = {json.loads(line)["subject_id"] for line in resp_path.read_text().splitlines()} if resp_path.exists() else set()
    reference = {}
    if args.reference_dir:
        for f in sorted(args.reference_dir.glob("responses*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                reference[r["subject_id"]] = r["raw_answer"]

    if tokenizer is None:
        from transformers import AutoTokenizer  # noqa: PLC0415
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = tokenizer
    planned = ms.plan(args.dataset, tasks, ms.Renderer(tok), "v3_advisor")
    info = {"experiment": "faithfulness/confidence/sampling probe (OZY-178/179/181)", "n_shots": args.n_shots,
            "dataset": args.dataset, "protocol": args.protocol,
            "folds_csv": str(args.folds_csv) if args.folds_csv else None, "folds_sha256": folds_sha,
            "n_shots_per_target": {"min": min(len(p["shots"]) for p in planned),
                                   "max": max(len(p["shots"]) for p in planned)},
            "prefix_sha256": sorted({p["prefix_sha256"] for p in planned}), "manifest_sha256": manifest_sha,
            "reference_dir": str(args.reference_dir) if args.reference_dir else None,
            "fractions": FRACTIONS, "samples": args.samples, "sampling": SAMPLING, "seed": args.seed,
            "max_new_tokens": args.max_new_tokens, "git_commit": ms.git_commit(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))

    gen = (generator_factory or ms.QwenGenerator)(args.model_dir, args.prefill_chunk)
    torch = getattr(gen, "torch", None)
    eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)}
    text_of = lambda ids: tok.decode([i for i in ids if i not in eos], skip_special_tokens=False)  # noqa: E731
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    prefix_cache, prefix_key, slowest = None, None, None
    for k, p in enumerate(planned):
        sid = p["target"]["subject_id"]
        if sid in done:
            continue
        if args.time_budget_min and slowest is not None and \
                ms._clock() - started + 1.15 * slowest > args.time_budget_min * 60:
            print(f"TIME BUDGET: stopping before {sid}; rerun with the same --out-dir to resume.", flush=True)
            break
        t0 = ms._clock()
        if prefix_cache is None or prefix_key != p["prefix_sha256"]:  # folds: a new prefix per fold
            prefix_cache = None
            prefix_cache, prefix_key = gen.prefill(p["prefix_ids"]), p["prefix_sha256"]
        # Memory: hold the prefix cache and at most one working copy (a 135-shot DAIC prefix is ~250k tokens;
        # a kept suffix cache plus copies ran out of GPU memory). Each step re-feeds the short suffix.
        def at(extra=()):
            return feed(gen, gen.copy(prefix_cache), list(p["suffix_ids"]) + list(extra))

        rec = {"subject_id": sid, "label": p["target"]["label"], "n_shots": len(p["shots"])}
        if "fold" in p:
            rec["fold"] = p["fold"]

        # greedy answer (= the reported run) and its label-slot confidence (OZY-181)
        ids, finished = decode(gen, *at(), args.max_new_tokens, eos, greedy_pick)
        answer = text_of(ids)
        pred, expl = parse_answer(answer)
        rec["greedy"] = {"answer": answer, "pred": pred, "finished": finished}
        if sid in reference:
            rec["greedy"]["reference_identical"] = reference[sid] == answer
        cuts = truncated_prefixes(answer) if pred is not None else None
        rec["truncation"] = []
        if cuts:
            first = first_label_tokens(tok, cuts[-1]["text"])
            for c in cuts:  # OZY-179a; fraction 1.0 = the greedy answer's own slot (OZY-181)
                _, last = at(enc(c["text"]))
                del _
                rec["truncation"].append({k2: c[k2] for k2 in ("fraction", "n_words", "n_words_total")}
                                         | slot_probs(gen, last, first))
            rec["greedy"]["slot"] = rec["truncation"][-1]

        # decision first (OZY-179b)
        df_ids = enc(DECISION_FIRST_OPEN)
        first_df = first_label_tokens(tok, DECISION_FIRST_OPEN)
        c, last = at(df_ids)
        slot = slot_probs(gen, last, first_df)
        rest, fin = decode(gen, c, last, args.max_new_tokens, eos, greedy_pick)
        del c
        df_answer = DECISION_FIRST_OPEN + text_of(rest)
        df_pred, df_expl = parse_answer(df_answer)
        rec["decision_first"] = {**slot, "answer": df_answer, "pred": df_pred, "finished": fin}

        # sampling (OZY-178)
        rec["samples"] = []
        for j in range(args.samples):
            sid_num = int(sid) if sid.isdigit() else zlib.crc32(sid.encode())
            pick = make_sampler(torch, args.seed * 1_000_003 + sid_num * 101 + j, **SAMPLING)
            s_ids, s_fin = decode(gen, *at(), args.max_new_tokens, eos, pick)
            s_answer = text_of(s_ids)
            rec["samples"].append({"pred": parse_answer(s_answer)[0], "answer": s_answer, "finished": s_fin})
        rec["seconds"] = round(ms._clock() - t0, 1)
        with resp_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        slowest = max(slowest or 0.0, rec["seconds"])
        sp = [s["pred"] for s in rec["samples"]]
        print(f"[{k + 1}/{len(planned)}] {sid} gold={rec['label']} greedy={pred} "
              f"conf={rec['greedy'].get('slot', {}).get('conf_depressed')} df={df_pred} "
              f"samples_dep={sum(x == 1 for x in sp)}/{len(sp)} ref_same={rec['greedy'].get('reference_identical')} "
              f"{rec['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
