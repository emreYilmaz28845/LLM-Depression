"""Evidence deletion test (to-do 16, 2026-12-08): is the evidence an explanation quotes the real cause of the decision?

For each target, the quotes in its greedy explanation (reference run) are located in the person's transcript
(exact match after normalisation, as in cpu_signals2.py: lowercase, punctuation dropped, Turkish diacritics folded,
>= 2 words). The transcript units (sentences within lines) that contain them are deleted, and the model is run again
with the same prompt and the same shots. Control: the same number of other units, each matched in length to a
deleted unit (random among the 5 closest in word count), under several seeds. Header lines ("[...]") are never
deleted. Conditions per target: orig (unchanged, checks that the reference answer is reproduced), cited, rand0..k.
Each condition: greedy explanation-first answer, its label, and the label-slot distribution of that answer.

Targets with no located quote get a record with eligible=false (no model call). Same prompt, shots, fold tasks and
tokenization as run_qwen_manyshot_explain.py (imported). Memory: the prefix cache plus one working copy.
Output: OUT/responses.jsonl, one record per target (resumable; mn5_debug_chain.sh counts its lines).

Usage (MN5): python experiments/papermaxxing/evidence_deletion.py --manifest M --model-dir D --out-dir OUT \
    --dataset daic --protocol folds --folds-csv F [--n-shots N] --reference-dir GREEDY_RUN [--random-seeds 3]
--plan-only: print eligibility counts (no model) and exit.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms  # noqa: E402
from experiments.manyshot_qwen_explain.prompt_v3 import parse_answer  # noqa: E402
from experiments.papermaxxing import faithfulness_probe as fp  # noqa: E402

QUOTE = re.compile(r"(?<![\w])'([^']{3,}?)'(?![\w])|\"([^\"]{3,}?)\"|“([^”]{3,}?)”|‘([^’]{3,}?)’")
FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
HEADER = re.compile(r"^\s*\[[^\]]*\]\s*$")
SENT = re.compile(r"(?<=[.!?…])\s+")
NEAREST = 5


def norm_words(s: str) -> list[str]:
    s = s.replace("İ", "i").replace("I", "ı").lower().replace("i̇", "i").translate(FOLD)
    return re.findall(r"[0-9a-z]+", s)


def quotes(expl: str) -> list[str]:
    out = []
    for m in QUOTE.finditer(expl or ""):
        q = next(g for g in m.groups() if g)
        if len(norm_words(q)) >= 2:
            out.append(q)
    return out


def units(text: str) -> list[dict]:
    """Transcript as units: sentences within lines. line = line index, header = never deleted."""
    out = []
    for li, line in enumerate(text.split("\n")):
        if not line.strip():
            continue
        if HEADER.match(line):
            out.append({"line": li, "text": line, "header": True, "words": []})
            continue
        for part in SENT.split(line.strip()):
            if part.strip():
                out.append({"line": li, "text": part.strip(), "header": False, "words": norm_words(part)})
    return out


def locate(quote_list: list[str], us: list[dict]) -> tuple[set[int], int]:
    """Indices of units covered by an exact (normalised) quote match; number of quotes located."""
    flat, owner = [], []
    for i, u in enumerate(us):
        flat += u["words"]
        owner += [i] * len(u["words"])
    hit, found = set(), 0
    for q in quote_list:
        qw = norm_words(q)
        n = len(qw)
        spans = [j for j in range(len(flat) - n + 1) if flat[j:j + n] == qw]
        if spans:
            found += 1
            for j in spans:
                hit.update(owner[j:j + n])
    return {i for i in hit if not us[i]["header"]}, found


def matched_random(us: list[dict], cited: set[int], seed: int) -> set[int] | None:
    """For each cited unit, an uncited non-header unit of close length (random among the NEAREST closest)."""
    rng = random.Random(seed)
    pool = [i for i, u in enumerate(us) if not u["header"] and i not in cited and u["words"]]
    chosen: set[int] = set()
    for c in sorted(cited, key=lambda i: -len(us[i]["words"])):
        free = [i for i in pool if i not in chosen]
        if not free:
            return None
        n = len(us[c]["words"])
        free.sort(key=lambda i: (abs(len(us[i]["words"]) - n), i))
        chosen.add(rng.choice(free[:NEAREST]))
    return chosen


def rebuild(text: str, us: list[dict], drop: set[int]) -> str:
    """Transcript without the dropped units; lines left empty are removed."""
    keep_by_line: dict[int, list[str]] = {}
    for i, u in enumerate(us):
        if i not in drop:
            keep_by_line.setdefault(u["line"], []).append(u["text"])
    lines = text.split("\n")
    out = []
    for li, line in enumerate(lines):
        if not line.strip():
            out.append(line)
        elif li in keep_by_line:
            out.append(line if HEADER.match(line) else " ".join(keep_by_line[li]))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def n_words(us: list[dict], idx) -> int:
    return sum(len(us[i]["words"]) for i in idx)


def conditions(target: dict, explanation: str, seeds: int) -> tuple[dict, dict]:
    """{condition: transcript text} and stats. Empty dict if no quote is located."""
    qs = quotes(explanation)
    us = units(target["text"])
    cited, found = locate(qs, us)
    stats = {"n_quotes": len(qs), "n_quotes_located": found, "n_units": sum(not u["header"] for u in us),
             "n_words": n_words(us, range(len(us))), "cited_units": len(cited), "cited_words": n_words(us, cited)}
    if not cited:
        return {}, stats
    out = {"orig": target["text"], "cited": rebuild(target["text"], us, cited)}
    stats["random_words"] = []
    for s in range(seeds):
        r = matched_random(us, cited, s)
        if r is None:
            return {}, {**stats, "skip": "not enough units for the random control"}
        out[f"rand{s}"] = rebuild(target["text"], us, r)
        stats["random_words"].append(n_words(us, r))
    return out, stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--dataset", choices=("daic", "turkish"), default="daic")
    p.add_argument("--protocol", choices=("folds",), default="folds")
    p.add_argument("--folds-csv", required=True, type=Path)
    p.add_argument("--n-shots", type=int)
    p.add_argument("--reference-dir", required=True, type=Path, help="Greedy run whose explanations give the quotes.")
    p.add_argument("--random-seeds", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--prefill-chunk", type=int, default=8192)
    p.add_argument("--limit", type=int)
    p.add_argument("--time-budget-min", type=float, default=0)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--allow-other-manifest", action="store_true", help="Tests only.")
    return p.parse_args(argv)


def main(argv=None, generator_factory=None, tokenizer=None) -> None:
    started = ms._clock()
    args = parse_args(argv)
    manifest_sha = ms.sha256_file(args.manifest)
    if manifest_sha != ms.REFERENCE_MANIFEST_SHA256[args.dataset] and not args.allow_other_manifest:
        raise SystemExit(f"Manifest is not the {args.dataset} reference.")
    subjects = ms.load_subjects(args.dataset, args.manifest)
    folds_sha = ms.sha256_file(args.folds_csv)
    ref_sha = ms.DAIC_CV5_FOLDS_SHA256 if args.dataset == "daic" else ms.REFERENCE_FOLDS_SHA256
    if folds_sha != ref_sha and not args.allow_other_manifest:
        raise SystemExit(f"Fold file sha256 {folds_sha[:12]} is not the reference ({ref_sha[:12]}).")
    tasks = ms.build_fold_tasks(subjects, ms.load_folds(args.folds_csv, args.dataset, subjects), 0, args.n_shots)
    if args.limit:
        tasks = tasks[:args.limit]
    reference = {}
    for f in sorted(args.reference_dir.glob("responses*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                reference[str(r["subject_id"])] = r
    missing = [t["target"]["subject_id"] for t in tasks if t["target"]["subject_id"] not in reference]
    if missing:
        raise SystemExit(f"{len(missing)} targets have no reference answer.")
    ref_shots = {len(reference[t["target"]["subject_id"]].get("example_subjects") or []) for t in tasks}
    if ref_shots != {len(t["shots"]) for t in tasks}:
        raise SystemExit(f"Reference shot counts {sorted(ref_shots)} differ from this run's.")

    conds, stats = {}, {}
    for t in tasks:
        sid = t["target"]["subject_id"]
        conds[sid], stats[sid] = conditions(t["target"], reference[sid].get("explanation") or "", args.random_seeds)
    eligible = [t for t in tasks if conds[t["target"]["subject_id"]]]
    summary = {"targets": len(tasks), "eligible": len(eligible),
               "eligible_by_gold": {k: sum(t["target"]["label"] == k for t in eligible) for k in (0, 1)},
               "with_quote": sum(stats[t["target"]["subject_id"]]["n_quotes"] > 0 for t in tasks)}
    if args.plan_only:
        cw = [stats[t["target"]["subject_id"]]["cited_words"] / max(1, stats[t["target"]["subject_id"]]["n_words"])
              for t in eligible]
        summary["median_share_of_words_deleted"] = sorted(cw)[len(cw) // 2] if cw else None
        print(json.dumps(summary, indent=1))
        return
    if not (args.model_dir and args.out_dir):
        raise SystemExit("--model-dir and --out-dir are required.")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    resp_path = out / "responses.jsonl"
    done = {json.loads(x)["subject_id"] for x in resp_path.read_text().splitlines()} if resp_path.exists() else set()

    if tokenizer is None:
        from transformers import AutoTokenizer  # noqa: PLC0415
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    tok = tokenizer
    expanded = []  # fold order kept; one entry per (target, condition)
    for t in tasks:
        for c, text in conds[t["target"]["subject_id"]].items():
            expanded.append({**t, "target": {**t["target"], "text": text}, "condition": c})
    planned = ms.plan(args.dataset, expanded, ms.Renderer(tok), "v3_advisor") if expanded else []
    by_sid: dict[str, list[dict]] = {}
    for p in planned:
        by_sid.setdefault(p["target"]["subject_id"], []).append(p)
    info = {"experiment": "evidence deletion (to-do 16)", "dataset": args.dataset, "protocol": args.protocol,
            "n_shots": args.n_shots, "folds_csv": str(args.folds_csv), "folds_sha256": folds_sha,
            "manifest_sha256": manifest_sha, "reference_dir": str(args.reference_dir),
            "random_seeds": args.random_seeds, "nearest": NEAREST, "summary": summary,
            "prefix_sha256": sorted({p["prefix_sha256"] for p in planned}),
            "max_new_tokens": args.max_new_tokens, "git_commit": ms.git_commit(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))

    def write(rec):
        with resp_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    for t in tasks:  # ineligible targets: record only, no model call
        sid = t["target"]["subject_id"]
        if sid not in done and not conds[sid]:
            write({"subject_id": sid, "label": t["target"]["label"], "fold": t["fold"], "eligible": False,
                   "stats": stats[sid]})
            done.add(sid)
    if not planned:
        return

    gen = (generator_factory or ms.QwenGenerator)(args.model_dir, args.prefill_chunk)
    eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)}
    text_of = lambda ids: tok.decode([i for i in ids if i not in eos], skip_special_tokens=False)  # noqa: E731
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    prefix_cache, prefix_key, slowest = None, None, None
    for k, t in enumerate(eligible):
        sid = t["target"]["subject_id"]
        if sid in done:
            continue
        if args.time_budget_min and slowest is not None and \
                ms._clock() - started + 1.15 * slowest > args.time_budget_min * 60:
            print(f"TIME BUDGET: stopping before {sid}; rerun with the same --out-dir to resume.", flush=True)
            break
        t0 = ms._clock()
        rec = {"subject_id": sid, "label": t["target"]["label"], "fold": t["fold"], "eligible": True,
               "n_shots": len(t["shots"]), "reference_pred": reference[sid].get("pred"), "stats": stats[sid],
               "conditions": {}}
        for p in by_sid[sid]:
            if prefix_cache is None or prefix_key != p["prefix_sha256"]:
                prefix_cache = None
                prefix_cache, prefix_key = gen.prefill(p["prefix_ids"]), p["prefix_sha256"]
            ids, finished = fp.decode(gen, *fp.feed(gen, gen.copy(prefix_cache), p["suffix_ids"]),
                                      args.max_new_tokens, eos, fp.greedy_pick)
            answer = text_of(ids)
            pred, _ = parse_answer(answer)
            c = {"pred": pred, "finished": finished, "answer": answer, "suffix_tokens": len(p["suffix_ids"])}
            cuts = fp.truncated_prefixes(answer) if pred is not None else None
            if cuts:  # label-slot distribution of this answer (fraction 1.0 = its own explanation)
                first = fp.first_label_tokens(tok, cuts[-1]["text"])
                _, last = fp.feed(gen, gen.copy(prefix_cache), list(p["suffix_ids"]) + enc(cuts[-1]["text"]))
                del _
                c["slot"] = fp.slot_probs(gen, last, first)
            if p["condition"] == "orig":
                c["reference_identical"] = answer == reference[sid].get("raw_answer")
            rec["conditions"][p["condition"]] = c
        rec["seconds"] = round(ms._clock() - t0, 1)
        write(rec)
        slowest = max(slowest or 0.0, rec["seconds"])
        cs = rec["conditions"]
        print(f"[{k + 1}/{len(eligible)}] {sid} gold={rec['label']} " +
              " ".join(f"{n}={v['pred']}" for n, v in cs.items()) +
              f" ref_same={cs['orig'].get('reference_identical')} {rec['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
