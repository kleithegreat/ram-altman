#!/usr/bin/env python3
"""Warm two fresh native slots with the exact shared chat prefix. See docs/archive/parallel.md."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def shared_prefix(a, b):
    # Leave at least one new token per slot so the server never has to rewind for logits.
    limit = min(len(a), len(b)) - 1
    size = next((i for i in range(limit) if a[i] != b[i]), limit)
    if size < 1024:
        raise ValueError("need at least 1024 shared prompt tokens before the final token")
    return a[:size]


def call(root, route, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(root.rstrip("/") + route, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def render(root, body):
    text = call(root, "/apply-template", body)["prompt"]
    return call(root, "/tokenize", dict(content=text, add_special=True, parse_special=True))["tokens"]


def prime(root, requests):
    start = time.perf_counter()
    slots = call(root, "/slots")
    if len(slots) != 2 or any(s["is_processing"] or s.get("n_prompt_tokens", 0) for s in slots):
        raise ValueError("start with a fresh --parallel 2 server")
    if len(requests) != 2:
        raise ValueError("expected two Chat Completions request bodies")
    prompts = []
    for i, body in enumerate(requests):
        if (body.get("id_slot", i) != i or not body.get("cache_prompt", True)
                or body.get("n", 1) != 1 or not body.get("messages")):
            raise ValueError(f"expected a cacheable single chat for slot {i}")
        ids = render(root, body)
        if len(ids) >= slots[i]["n_ctx"]:
            raise ValueError(f"prompt too long for slot {i}")
        prompts.append(ids)
    prefix = shared_prefix(*prompts)
    # One throwaway sample per slot leaves exactly the prefix in the KV and recurrent state.
    results = call(root, "/completion", dict(prompt=prefix, n_cmpl=2, n_predict=1, id_slot=0,
                                             temperature=0, cache_prompt=True, stream=False))
    if (not isinstance(results, list) or len(results) != 2 or {r["id_slot"] for r in results} != {0, 1}
            or any(r["truncated"] or r["tokens_predicted"] != 1 for r in results)):
        raise RuntimeError("server did not complete both prefix copies")
    warmed = call(root, "/slots")
    if len(warmed) != 2 or any(s["is_processing"] or s["n_prompt_tokens"] != len(prefix) for s in warmed):
        raise RuntimeError("unexpected cached prefix lengths; start ram-server with RAM_PRIME_SLOTS=1")
    return dict(elapsed_ms=1000*(time.perf_counter()-start), prefix_n=len(prefix),
                prefix_sha256=hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest(),
                prompt_n=list(map(len, prompts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="http://127.0.0.1:18080")
    parser.add_argument("requests", type=Path, nargs=2)
    args = parser.parse_args()
    print(json.dumps(prime(args.root, [json.loads(p.read_bytes()) for p in args.requests])))
