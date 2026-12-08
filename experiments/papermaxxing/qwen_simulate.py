"""OZY-180: does Qwen recover its own decision from its explanation alone (no transcript, no examples)?

Same task and masking as the Opus simulatability check in opus_claims_simulate.py (SIM_SYS, MASK).
Deterministic: the decision is read at the label slot after '{"decision": "' (P(Depressed) vs P(Non-depressed)).

Step 1 (local): python experiments/papermaxxing/qwen_simulate.py build --out inputs.jsonl
Step 2 (MN5):   python experiments/papermaxxing/qwen_simulate.py run --inputs inputs.jsonl --model-dir M --out-dir OUT
Step 3 (local): python experiments/papermaxxing/qwen_simulate.py report --results OUT/results.jsonl

2026-12-08 rerun (OZY-180 v2): the original MASK left a 'depress...' word in 87-91% of the DAIC explanations
(a word-count baseline recovered the decision 47/47), so the check was not informative. ``build --source
NAME=DATASET:DIR`` builds inputs from any runs with MASK_FULL (every depress*/depresyon*/depresif* word) and a
dataset-specific instruction (DAIC PHQ-8 / Turkish BDI-II). ``report`` adds a leave-one-out naive Bayes
word-count baseline on the same masked text: the reader is informative only if it beats that baseline.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sim_constants() -> tuple[str, re.Pattern]:
    """SIM_SYS and MASK from opus_claims_simulate.py, without importing it (it reads local runs)."""
    src = (HERE / "opus_claims_simulate.py").read_text()
    ns: dict = {"re": re}
    for name in ("SIM_SYS", "MASK"):
        m = re.search(rf"^{name} = (.*?)\n\n", src, re.S | re.M)
        exec(f"{name} = {m.group(1)}", ns)
    return ns["SIM_SYS"], ns["MASK"]


SIM_SYS, MASK = sim_constants()
MASK_FULL = re.compile(r"\b(non[- ]?depress\w*|not depress\w*|depress\w*|depresyon\w*|depresif\w*)\b", re.I)
SIM_SYS_TURKISH = SIM_SYS.replace("a DAIC-WOZ interview", "an interview from a Turkish depression study").replace(
    "(PHQ-8 >= 10)", "(BDI-II >= 17)")
ANSWER_OPEN = '{"decision": "'
RUN_NAMES = {"0-shot": "Qwen3.8 0-shot (v3 twin)", "142-shot": "Qwen3.8 142-shot"}


def build_sources(out: Path, sources: list[str]) -> None:
    """sources: NAME=DATASET:DIR (responses*.jsonl). Variants: masked_full and raw (ceiling)."""
    rows = []
    for spec in sources:
        name, rest = spec.split("=", 1)
        dataset, d = rest.split(":", 1)
        system = SIM_SYS_TURKISH if dataset == "turkish" else SIM_SYS
        for f in sorted(Path(d).glob("responses*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r.get("pred") is None:
                    continue
                expl = r.get("explanation") or ""
                for variant, text in (("masked_full", MASK_FULL.sub("[DECISION]", expl)), ("raw", expl)):
                    rows.append({"key": f"{name}|{r['subject_id']}|{variant}", "run": name, "dataset": dataset,
                                 "subject": r["subject_id"], "variant": variant, "pred": r["pred"],
                                 "label": r["label"], "system": system, "text": text})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} inputs -> {out}")


def build(out: Path) -> None:
    runs = {r["name"]: Path(r["dir"]) for r in json.loads((HERE / "runs_shot_curve.json").read_text())}
    rows = []
    for run, name in RUN_NAMES.items():
        for f in sorted(runs[name].glob("responses*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                expl = r.get("explanation") or ""
                for variant, text in (("masked", MASK.sub("[DECISION]", expl)), ("raw", expl)):
                    rows.append({"key": f"{run}|{r['subject_id']}|{variant}", "run": run, "subject": r["subject_id"],
                                 "variant": variant, "pred": r["pred"], "label": r["label"], "text": text})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} inputs -> {out}")


def run(inputs: Path, model_dir: Path, out_dir: Path, chunk: int) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms  # noqa: PLC0415
    from experiments.papermaxxing import faithfulness_probe as fp  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    res = out_dir / "results.jsonl"
    done = {json.loads(x)["key"] for x in res.read_text().splitlines()} if res.exists() else set()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    rend = ms.Renderer(tok)
    gen = ms.QwenGenerator(model_dir, chunk)
    rows = [json.loads(x) for x in inputs.read_text().splitlines()]
    for k, r in enumerate(rows):
        if r["key"] in done:
            continue
        before = rend.render(r.get("system", SIM_SYS), r["text"]) + ANSWER_OPEN
        first = fp.first_label_tokens(tok, before)
        ids = tok(before, add_special_tokens=True)["input_ids"]
        _, last = fp.feed(gen, None, ids)
        s = fp.slot_probs(gen, last, first)
        o = ({k2: r[k2] for k2 in ("key", "run", "subject", "variant", "pred", "label")} | s
             | {"prompt_tokens": len(ids), "subject_id": r["subject"]})  # subject_id: mn5_debug_chain counts it
        with res.open("a") as f:
            f.write(json.dumps(o) + "\n")
        print(f"[{k + 1}/{len(rows)}] {r['key']} pred={r['pred']} qwen={s['slot_pred']} conf={s['conf_depressed']:.4f}",
              flush=True)


def nb_loo(texts: list[str], y: list[int]) -> int:
    """Leave-one-out multinomial naive Bayes on word counts: how many decisions a word counter recovers."""
    from sklearn.feature_extraction.text import CountVectorizer  # noqa: PLC0415
    from sklearn.naive_bayes import MultinomialNB  # noqa: PLC0415

    hits = 0
    for i in range(len(texts)):
        tr = [j for j in range(len(texts)) if j != i]
        if len({y[j] for j in tr}) < 2:
            continue
        vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
        X = vec.fit_transform([texts[j] for j in tr])
        m = MultinomialNB().fit(X, [y[j] for j in tr])
        hits += int(m.predict(vec.transform([texts[i]]))[0] == y[i])
    return hits


def report_sources(results: Path, inputs: Path) -> None:
    """Aggregates only (no text). Reader vs word-count baseline on the same masked explanations."""
    R = [json.loads(x) for x in results.read_text().splitlines()]
    texts = {json.loads(x)["key"]: json.loads(x)["text"] for x in inputs.read_text().splitlines()}
    L = ["| Run | Explanation | n | Leftover 'depress' word | Reader recovers decision | Word-count baseline (LOO NB) "
         "| Reader guess = gold | Model = gold |", "|---|---|---|---|---|---|---|---|"]
    for run in dict.fromkeys(r["run"] for r in R):
        for v in ("masked_full", "raw"):
            rows = [r for r in R if r["run"] == run and r["variant"] == v]
            if not rows:
                continue
            n = len(rows)
            tx = [texts[r["key"]] for r in rows]
            left = sum(bool(re.search(r"depress|depresyon|depresif", t, re.I)) for t in tx)
            nb = nb_loo(tx, [r["pred"] for r in rows])
            L.append(f"| {run} | {v} | {n} | {left} | {sum(r['slot_pred'] == r['pred'] for r in rows)} "
                     f"({sum(r['slot_pred'] == r['pred'] for r in rows) / n:.0%}) | {nb} ({nb / n:.0%}) | "
                     f"{sum(r['slot_pred'] == r['label'] for r in rows)} | {sum(r['pred'] == r['label'] for r in rows)} |")
    print("\n".join(L))


def report(results: Path) -> None:
    R = [json.loads(x) for x in results.read_text().splitlines()]
    L = ["| Run | Explanation | Qwen recovers own decision | Qwen guess = gold | Model = gold | Label-token mass |",
         "|---|---|---|---|---|---|"]
    for run in RUN_NAMES:
        for v in ("masked", "raw"):
            rows = [r for r in R if r["run"] == run and r["variant"] == v]
            if not rows:
                continue
            n = len(rows)
            L.append(f"| {run} | {v} | {sum(r['slot_pred'] == r['pred'] for r in rows)}/{n} | "
                     f"{sum(r['slot_pred'] == r['label'] for r in rows)}/{n} | {sum(r['pred'] == r['label'] for r in rows)}/{n} | "
                     f"{min(r['label_mass'] for r in rows):.2f} min |")
    print("\n".join(L))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--source", action="append", default=[], help="NAME=DATASET:DIR (repeatable); default = test 47.")
    r = sub.add_parser("run")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--model-dir", type=Path, required=True)
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--prefill-chunk", type=int, default=8192)
    q = sub.add_parser("report")
    q.add_argument("--results", type=Path, required=True)
    q.add_argument("--inputs", type=Path, help="With --source inputs: reader vs word-count baseline table.")
    a = p.parse_args(argv)
    if a.cmd == "build":
        build_sources(a.out, a.source) if a.source else build(a.out)
    elif a.cmd == "run":
        run(a.inputs, a.model_dir, a.out_dir, a.prefill_chunk)
    elif a.inputs:
        report_sources(a.results, a.inputs)
    else:
        report(a.results)


if __name__ == "__main__":
    main()
