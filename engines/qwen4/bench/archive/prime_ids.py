#!/usr/bin/env python3
"""Compare greedy continuations after independent and copied prefix prefill, at identical splits."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from engines.qwen4.bench.parallel_bench import STATS, digest, repo, requests, server
from engines.qwen4.bench.prime_slots import call, prime, render, shared_prefix


def compare(args):
    bodies = requests("full", 2)
    for body, task in zip(bodies, (repo.CODE, STATS)):
        body["messages"][-1]["content"] += "\nInstead of returning the project code, do this task:\n" + task
    root = f"http://127.0.0.1:{args.port}"
    parent = args.out
    parent.mkdir(parents=True)
    results = []
    for mode in ("independent", "copied"):
        args.out = parent / mode
        with server(args) as (_, props, cmd, _):
            if props["total_slots"] != 2:
                raise ValueError("expected two slots")
            prompts = [render(root, body) for body in bodies]
            if max(map(len, prompts)) + 128 > props["default_generation_settings"]["n_ctx"]:
                raise ValueError("use --parallel 2 -c 131072 for the two repository histories")
            prefix = shared_prefix(*prompts)
            if mode == "independent":
                for i in range(2):
                    r = call(root, "/completion", dict(prompt=prefix, id_slot=i, n_predict=1,
                                                        temperature=0, cache_prompt=True))
                    if r["truncated"] or r["timings"]["prompt_n"] != len(prefix):
                        raise ValueError("incomplete independent prefill")
            else:
                prime(root, bodies)
            replies = []
            # Consume the child first, before the parent receives any more tokens.
            for i in (1, 0):
                r = call(root, "/completion", dict(prompt=prompts[i], id_slot=i, n_predict=128,
                                                    temperature=0, cache_prompt=True, return_tokens=True))
                t = r["timings"]
                if (r["truncated"] or r["id_slot"] != i or t["cache_n"] != len(prefix)
                        or t["prompt_n"] + t["cache_n"] != len(prompts[i])
                        or t["predicted_n"] != 128 or len(r["tokens"]) != 128):
                    raise ValueError(f"{mode} slot {i}: unexpected reuse or output length")
                replies.append(r)
            raw = dict(command=cmd, props=props, responses=replies)
            (args.out / "raw.json").write_text(json.dumps(raw))
            results.append((prompts, [r["tokens"] for r in replies]))
    if results[0][0] != results[1][0]:
        raise ValueError("different rendered prompts")
    for i, (reference, copied) in enumerate(zip(results[0][1], results[1][1])):
        for pos, (a, b) in enumerate(zip(reference, copied), 1):
            if a != b:
                raise ValueError(f"slot {1-i} differs at greedy token {pos}: independent {a}, copied {b}")
    return dict(prefix_n=len(prefix), tokens_per_slot=128,
                prompt_sha256=[digest(json.dumps(ids).encode()) for ids in prompts],
                output_sha256=[digest(json.dumps(ids).encode()) for ids in reversed(results[0][1])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18087)
    parser.add_argument("--server", default="build/server/bin/ram-server")
    parser.add_argument("out", type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    print(json.dumps(compare(parser.parse_args())))
