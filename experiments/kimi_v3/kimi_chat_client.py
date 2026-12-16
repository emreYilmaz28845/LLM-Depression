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


def call(url: str, model: str, row: dict, max_tokens: int, thinking: bool, timeout: int,
         thinking_key: str = "thinking") -> dict:
    body = {"model": model, "messages": [{"role": "system", "content": row["system"]},
                                         {"role": "user", "content": row["user"]}],
            "temperature": 0.0, "seed": 0, "max_tokens": max_tokens}
    if thinking_key and thinking_key.lower() != "none":
        body["chat_template_kwargs"] = {thinking_key: thinking}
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
        tk = getattr(a, "thinking_key", "thinking")
        if tk == "thinking":
            res = call(a.url, a.model, row, a.max_tokens, a.thinking, a.timeout)
        else:
            res = call(a.url, a.model, row, a.max_tokens, a.thinking, a.timeout, tk)
    except Exception as e:  # noqa: BLE001
        (raw / f"{row['key']}.error.txt").write_text(repr(e))
        return f"{row['key']}: ERROR {type(e).__name__}"
    out.write_text(json.dumps(res))
    u = res.get("usage", {})
    return (f"{row['key']}: {res['_seconds']}s prompt={u.get('prompt_tokens')} out={u.get('completion_tokens')} "
            f"finish={res['choices'][0].get('finish_reason')}")


def run_rows(rows: list[dict], raw: Path, a) -> tuple[int, int]:
    """Send rows concurrently; with --warm-prefix, group by system_sha256 and send the first
    uncached prompt in each group alone so vLLM caches the ~210k-241k shared prefix once."""
    total, done, n_err = len(rows), 0, 0
    if not a.warm_prefix:
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for line in ex.map(lambda r: one(r, raw, a), rows):
                done += 1
                n_err += "ERROR" in line
                print(f"[{done}/{total}] {line}", flush=True)
        return total, n_err
    groups: list[list[dict]] = []
    idx_by_key: dict[str, int] = {}
    for r in rows:
        gk = r.get("system_sha256") or r["key"]
        if gk not in idx_by_key:
            idx_by_key[gk] = len(groups)
            groups.append([])
        groups[idx_by_key[gk]].append(r)
    for gi, grp in enumerate(groups, 1):
        pending = [r for r in grp if not (raw / f"{r['key']}.json").exists()]
        skipped = [r for r in grp if (raw / f"{r['key']}.json").exists()]
        for r in skipped:
            done += 1
            print(f"[{done}/{total}] {r['key']}: skip", flush=True)
        if not pending:
            continue
        first, rest = pending[0], pending[1:]
        print(f"prefix group {gi}/{len(groups)}: warming {first['key']} then {len(rest)} parallel", flush=True)
        line = one(first, raw, a)
        done += 1
        n_err += "ERROR" in line
        print(f"[{done}/{total}] {line}", flush=True)
        if rest:
            with cf.ThreadPoolExecutor(a.workers) as ex:
                for line in ex.map(lambda r: one(r, raw, a), rest):
                    done += 1
                    n_err += "ERROR" in line
                    print(f"[{done}/{total}] {line}", flush=True)
    return total, n_err


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, nargs="+", type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="kimi-k31-pro")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--thinking-key", default="thinking",
                    help="chat_template_kwargs key for thinking toggle (e.g. thinking, enable_thinking, or none)")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--warm-prefix", action="store_true",
                    help="Group by system_sha256 and send the first uncached request per group alone before fanning out")
    ap.add_argument("--limit", type=int, default=0,
                    help="If > 0, only run the first N prompts (useful for smoke tests)")
    a = ap.parse_args(argv)
    a.raw_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for p in a.prompts for x in p.read_text().splitlines() if x.strip()]
    if a.limit > 0:
        rows = rows[:a.limit]
    if len({r["key"] for r in rows}) != len(rows):
        raise SystemExit("Duplicate prompt keys.")
    print(f"{len(rows)} prompts, {a.workers} workers, thinking={a.thinking}, max_tokens={a.max_tokens}, "
          f"warm_prefix={a.warm_prefix}", flush=True)
    total, n_err = run_rows(rows, a.raw_dir, a)
    print(f"done: {total - n_err}/{total} ok", flush=True)


if __name__ == "__main__":
    main()
