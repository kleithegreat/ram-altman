#!/usr/bin/env python3
"""Run one scripted multi-turn session per server option set and require identical tokens and probabilities.

Covers prefix reuse, a bulk tool result, cancellation during prefill and decode, and a rewind. See docs/archive/orchestrator.md.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import shlex
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]


def post(port, path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def cancel(port, body, events, delay=0):
    """Drop the connection after a number of stream events, or after a delay during prefill."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    conn.request("POST", "/completion", json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
    if delay:
        time.sleep(delay)
        conn.sock.close()
        return
    r = conn.getresponse()
    seen = 0
    while seen < events:
        line = r.readline()
        if not line:
            raise ValueError("stream ended before cancellation")
        seen += line.startswith(b"data:")
    r.close()
    conn.close()


def idle(port):
    for _ in range(600):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=30) as r:
            if not any(s["is_processing"] for s in json.load(r)):
                return
        time.sleep(.1)
    raise TimeoutError("slot stayed busy")


def turn(port, tokens, n, seed):
    r = post(port, "/completion", dict(prompt=tokens, n_predict=n, seed=seed, cache_prompt=True, return_tokens=True,
                                       n_probs=10, ignore_eos=True, temperature=1.0, top_k=20, top_p=.95, min_p=0.0))
    if len(r["tokens"]) != n or r.get("truncated"):
        raise ValueError("incomplete turn")
    probs = json.dumps(r["completion_probabilities"], sort_keys=True).encode()
    t = r["timings"]
    return r["tokens"], dict(evaluated=t["prompt_n"], cached=t["cache_n"], generated=n,
                             tokens_sha256=hashlib.sha256(json.dumps(r["tokens"]).encode()).hexdigest(),
                             probs_sha256=hashlib.sha256(probs).hexdigest(),
                             prompt_ms=t["prompt_ms"], predicted_ms=t["predicted_ms"])


def session(server, options, port, log):
    with log.open("w") as f:
        proc = subprocess.Popen([server, *options, "--port", str(port), "--slots"], stdout=f, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited, see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                    break
            except OSError:
                time.sleep(.2)
        else:
            raise TimeoutError("server not ready")

        def ids(path, limit):
            text = subprocess.check_output(["git", "show", f"00209ff:{path}"], cwd=ROOT, text=True)[:limit]
            return post(port, "/tokenize", dict(content=text))["tokens"]

        def note(text):
            return post(port, "/tokenize", dict(content=text))["tokens"]

        rows = {}
        base = ids("docs/archive/decode.md", 30000)
        out, rows["import"] = turn(port, base, 256, 1)
        chat = base + out
        out, rows["follow_up"] = turn(port, chat + note("\n\nNow explain the main tradeoff in one paragraph.\n"), 256, 2)
        chat += note("\n\nNow explain the main tradeoff in one paragraph.\n") + out
        big = chat + note("\n\nTool result:\n") + ids("docs/archive/tuning.md", 24000)
        out, rows["tool_result"] = turn(port, big, 256, 3)
        body = dict(n_predict=512, seed=4, cache_prompt=True, ignore_eos=True, temperature=1.0)
        cancel(port, dict(body, prompt=big + out + note("\nContinue.\n")), 60)
        idle(port)
        out2, rows["after_decode_cancel"] = turn(port, big + note("\nList three risks.\n"), 256, 5)
        cancel(port, dict(body, prompt=big + ids("docs/archive/agent.md", 40000)), 0, delay=1.5)
        idle(port)
        _, rows["after_prefill_cancel"] = turn(port, big + note("\nList three risks.\n") + out2, 256, 6)
        _, rows["rewind"] = turn(port, base + note("\nSummarize the above.\n"), 256, 7)
        _, rows["new_prompt"] = turn(port, note("Write a short proof that sqrt(2) is irrational.\n"), 256, 8)
        return rows
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise


def compare(control, arm):
    return [k for k in control if any(control[k][f] != arm[k][f]
                                      for f in ("evaluated", "cached", "tokens_sha256", "probs_sha256"))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("out", type=Path)
    parser.add_argument("--options", default="--server-fit --long --n-cpu-moe 40 --moe-cache-mib 840 -b 1024 -ub 1024")
    parser.add_argument("--port", type=int, default=18093)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    options = shlex.split(args.options)
    arms = {name: session(args.server, extra+options, args.port, args.out/f"{name}.log")
            for name, extra in (("control", []), ("loan", ["--scratch-loan"]))}
    loan = re.findall(r"^ram: loan (.*)$", (args.out/"loan.log").read_text(), re.M)
    bad = compare(arms["control"], arms["loan"])
    rate = {k: round(1000*sum(r["generated"]-1 for r in v.values())/sum(r["predicted_ms"] for r in v.values()), 2)
            for k, v in arms.items()}
    print(json.dumps(dict(options=args.options, identical=not bad, different=bad, decode_tps=rate, loan=loan, arms=arms)))
    raise SystemExit(bool(bad) or not loan)
