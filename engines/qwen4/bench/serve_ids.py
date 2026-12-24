#!/usr/bin/env python3
"""Compare one-shot runner greedy reference IDs with a running llama.cpp server's /completion tokens."""
import argparse
import json
import sys
import urllib.request


def int_ids(value, name, nonempty=True):
    if not isinstance(value, list) or (nonempty and not value) or any(type(x) is not int for x in value):
        sys.exit(f"error: {name} must be a {'nonempty ' if nonempty else ''}list of int IDs")
    return value


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("render_json")
    p.add_argument("stats_json")
    p.add_argument("--root", default="http://127.0.0.1:18080")
    p.add_argument("--timeout", type=float, default=300)
    a = p.parse_args()
    render, stats = load(a.render_json), load(a.stats_json)
    prompt = int_ids(render.get("ids"), "render ids")
    ref = int_ids(stats.get("generated_ids"), "stats generated_ids")
    if stats.get("greedy") is not True:
        sys.exit("error: stats greedy must be true")
    if stats.get("draft") != "none":
        sys.exit("error: stats must come from a run without draft")
    n = stats.get("prompt_tokens")
    if type(n) is not int or n != len(prompt):
        sys.exit(f"error: prompt length mismatch: render={len(prompt)} stats={n}")
    body = {"prompt": prompt, "temperature": 0, "return_tokens": True,
            "cache_prompt": False, "n_predict": len(ref)}
    req = urllib.request.Request(a.root.rstrip("/") + "/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        got = int_ids(json.load(r).get("tokens"), "server tokens", nonempty=False)
    common = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y), min(len(ref), len(got)))
    print(f"prompt={len(prompt)} reference={len(ref)} server={len(got)} common_prefix={common}")
    if got == ref:
        print("match")
        return 0
    ref_id = ref[common] if common < len(ref) else "end"
    got_id = got[common] if common < len(got) else "end"
    print(f"first_mismatch={common} reference_id={ref_id} server_id={got_id}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
