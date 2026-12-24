#!/usr/bin/env python3
"""Compare resident single-slot decode on identical rendered prompts. See docs/archive/serving.md."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from engines.qwen4.bench.serve_agent import server
from bench.serve_memory import delta, snapshot
from engines.qwen4.bench.prime_slots import call, render

TASKS = [("code", 42), ("sql", 223), ("prose", 101), ("code", 42)]


def run(args):
    root = f"http://127.0.0.1:{args.port}"
    with server(args) as (pid, props, cmd, ready):
        if props["total_slots"] != 1:
            raise ValueError("expected one slot")
        meta = dict(props=props, command=cmd, ready_s=ready, tokens=args.tokens, initial=snapshot(pid))
        (args.out / "meta.json").write_text(json.dumps(meta))
        for i, (task, seed) in enumerate(TASKS):
            text = Path(f"bench/prompts/{task}.txt").read_text()
            chat = dict(model="qwen4", messages=[dict(role="user", content=text)], reasoning_effort="high")
            ids = render(root, chat)
            body = dict(prompt=ids, seed=seed, n_predict=args.tokens, temperature=1, top_k=20,
                        top_p=.95, min_p=0, cache_prompt=False, return_tokens=True)
            before = snapshot(pid)
            start = time.perf_counter()
            response = call(root, "/completion", body)
            elapsed = time.perf_counter()-start
            after = snapshot(pid)
            record = dict(request=body, response=response, elapsed_s=elapsed, before=before, after=after)
            (args.out / f"{i}.json").write_text(json.dumps(record))
            t = response["timings"]
            if (response["truncated"] or t["cache_n"] or t["prompt_n"] != len(ids)
                    or response["stop_type"] != "limit" or t["predicted_n"] != len(response["tokens"])
                    or t["predicted_n"] != args.tokens):
                raise ValueError(f"{task}: prompt reuse, truncation or incomplete fixed token budget")
            rate = 1000*(t["predicted_n"]-1)/t["predicted_ms"]
            reads = delta(before, after)["read_bytes"]
            print(f"{args.out} {task}: {t['predicted_n']} tokens, {rate:.2f} tok/s, {reads/1e6:.1f} MB read", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18087)
    p.add_argument("--server", default="build/server/bin/ram-server")
    p.add_argument("--tokens", type=int, default=768)
    p.add_argument("out", type=Path)
    p.add_argument("options", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.tokens < 2:
        p.error("need at least two tokens to time decode")
    run(args)
