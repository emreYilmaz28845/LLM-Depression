"""OZY-180: does Qwen recover its own decision from its explanation alone (no transcript, no examples)?

Same task and masking as the Opus simulatability check in opus_claims_simulate.py (SIM_SYS, MASK).
Deterministic: the decision is read at the label slot after '{"decision": "' (P(Depressed) vs P(Non-depressed)).

Step 1 (local): python experiments/papermaxxing/qwen_simulate.py build --out inputs.jsonl
Step 2 (MN5):   python experiments/papermaxxing/qwen_simulate.py run --inputs inputs.jsonl --model-dir M --out-dir OUT
Step 3 (local): python experiments/papermaxxing/qwen_simulate.py report --results OUT/results.jsonl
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
ANSWER_OPEN = '{"decision": "'
RUN_NAMES = {"0-shot": "Qwen3.8 0-shot (v3 twin)", "142-shot": "Qwen3.8 142-shot"}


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
        before = rend.render(SIM_SYS, r["text"]) + ANSWER_OPEN
        first = fp.first_label_tokens(tok, before)
        ids = tok(before, add_special_tokens=True)["input_ids"]
        _, last = fp.feed(gen, None, ids)
        s = fp.slot_probs(gen, last, first)
        o = {k2: r[k2] for k2 in ("key", "run", "subject", "variant", "pred", "label")} | s | {"prompt_tokens": len(ids)}
        with res.open("a") as f:
            f.write(json.dumps(o) + "\n")
        print(f"[{k + 1}/{len(rows)}] {r['key']} pred={r['pred']} qwen={s['slot_pred']} conf={s['conf_depressed']:.4f}",
              flush=True)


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
    r = sub.add_parser("run")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--model-dir", type=Path, required=True)
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--prefill-chunk", type=int, default=8192)
    q = sub.add_parser("report")
    q.add_argument("--results", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "build":
        build(a.out)
    elif a.cmd == "run":
        run(a.inputs, a.model_dir, a.out_dir, a.prefill_chunk)
    else:
        report(a.results)


if __name__ == "__main__":
    main()
