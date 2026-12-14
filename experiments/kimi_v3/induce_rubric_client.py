#!/usr/bin/env python3
"""Send transcript-grounded rubric-induction prompts to Kimi K3.1 Pro vLLM server; resumable, stdlib only."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.request
from pathlib import Path


def call(url: str, model: str, p: dict, max_tokens: int, thinking: bool, timeout: int) -> dict:
    body = {"model": model, "messages": [{"role": "system", "content": p["system"]},
                                         {"role": "user", "content": p["user"]}],
            "temperature": 0.0, "seed": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"thinking": thinking}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read())
    res["_seconds"] = round(time.time() - t0, 1)
    return res


def run_one(path: Path, out: Path, a) -> str:
    p = json.loads(path.read_text())
    d = out / path.stem
    d.mkdir(parents=True, exist_ok=True)
    if (d / "rubric.md").exists() and (d / "rubric.md").stat().st_size > 100:
        return f"{path.stem}: skip"
    try:
        res = call(a.url, a.model, p, a.max_tokens, a.thinking, a.timeout)
    except Exception as e:  # noqa: BLE001
        (d / "error.txt").write_text(repr(e))
        return f"{path.stem}: ERROR {e!r}"
    msg = res["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    (d / "response.json").write_text(json.dumps(res, indent=1))
    (d / "raw_answer.md").write_text(content + "\n")
    if reasoning:
        (d / "reasoning.md").write_text(reasoning + "\n")
    rubric, _, notes = content.partition("## Notes for the researchers")
    (d / "rubric.md").write_text(rubric.strip() + "\n")
    (d / "notes_for_researchers.md").write_text(notes.strip() + "\n")
    u = res.get("usage", {})
    info = {"meta": p["meta"], "thinking": a.thinking, "max_tokens": a.max_tokens, "seconds": res["_seconds"],
            "usage": u, "finish_reason": res["choices"][0].get("finish_reason"),
            "tok_per_s": round(u.get("completion_tokens", 0) / max(res["_seconds"], 1e-9), 2)}
    (d / "run_info.json").write_text(json.dumps(info, indent=1))
    return (f"{path.stem}: {res['_seconds']}s prompt={u.get('prompt_tokens')} out={u.get('completion_tokens')} "
            f"tok/s={info['tok_per_s']} finish={info['finish_reason']} rubric_words={len(rubric.split())}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="kimi-k31-pro")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=5400)
    a = ap.parse_args(argv)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for line in ex.map(lambda q: run_one(q, a.out, a), a.prompts):
            print(line, flush=True)


if __name__ == "__main__":
    main()
