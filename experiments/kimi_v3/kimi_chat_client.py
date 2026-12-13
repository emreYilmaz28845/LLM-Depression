#!/usr/bin/env python3
"""Send per-subject chat prompts to the Kimi K3.1 Pro vLLM server concurrently; stdlib only (runs in the
Kimi container). Resumable: a prompt whose RAW/<key>.json exists is skipped. Greedy (temperature 0, seed 0)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.request
from pathlib import Path


def call(url: str, model: str, row: dict, max_tokens: int, thinking: bool, timeout: int) -> dict:
    body = {"model": model, "messages": [{"role": "system", "content": row["system"]},
                                         {"role": "user", "content": row["user"]}],
            "temperature": 0.0, "seed": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"thinking": thinking}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read())
    res["_seconds"] = round(time.time() - t0, 1)
    return res


def one(row: dict, raw: Path, a) -> str:
    out = raw / f"{row['key']}.json"
    if out.exists():
        return f"{row['key']}: skip"
    try:
        res = call(a.url, a.model, row, a.max_tokens, a.thinking, a.timeout)
    except Exception as e:  # noqa: BLE001
        (raw / f"{row['key']}.error.txt").write_text(repr(e))
        return f"{row['key']}: ERROR {type(e).__name__}"
    out.write_text(json.dumps(res))
    u = res.get("usage", {})
    return (f"{row['key']}: {res['_seconds']}s prompt={u.get('prompt_tokens')} out={u.get('completion_tokens')} "
            f"finish={res['choices'][0].get('finish_reason')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, nargs="+", type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="kimi-k31-pro")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=5400)
    a = ap.parse_args()
    a.raw_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for p in a.prompts for x in p.read_text().splitlines() if x.strip()]
    if len({r["key"] for r in rows}) != len(rows):
        raise SystemExit("Duplicate prompt keys.")
    print(f"{len(rows)} prompts, {a.workers} workers, thinking={a.thinking}, max_tokens={a.max_tokens}", flush=True)
    n_err = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, line in enumerate(ex.map(lambda r: one(r, a.raw_dir, a), rows), 1):
            n_err += "ERROR" in line
            print(f"[{k}/{len(rows)}] {line}", flush=True)
    print(f"done: {len(rows) - n_err}/{len(rows)} ok", flush=True)


if __name__ == "__main__":
    main()
