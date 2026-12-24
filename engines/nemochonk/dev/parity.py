#!/usr/bin/env python3
"""Do two builds or settings give the same greedy tokens and top-5 log-probabilities? See ../README.md."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from bench import gpu_meter, harness, long_agent

URL = "http://127.0.0.1:18094"


def ask(prompt, tokens):
    body = dict(prompt=prompt, n_predict=tokens, temperature=0, top_k=1, ignore_eos=True, seed=1,
                cache_prompt=True, n_probs=5, return_tokens=True)
    request = urllib.request.Request(URL + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(request, timeout=900))
    if len(reply["tokens"]) != tokens or len(reply["completion_probabilities"]) != tokens:
        raise ValueError(f"expected {tokens} tokens with probabilities")
    return reply


def run(a):
    """A long import with 128 greedy tokens, then a short follow-up on the same prefix."""
    gpu_meter.check_limit(a.max_power_w)
    text = long_agent.corpus()[:a.chars] + "\n\nSummarize the files above."
    command = [a.server, "--context", str(a.context), "--width", str(a.width), "--host-pool", str(a.host_pool),
               "--port", "18094", "--verbosity", "4", *a.options]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".log"), "w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            harness.wait_health(URL, proc=proc)
            first = ask(text, 128)
            replies = [first, ask(text + first["content"] + "\nNow name the largest file.", 32)]
        finally:
            proc.terminate()
            proc.wait()
    a.out.write_text(json.dumps([dict(tokens=r["tokens"], probs=r["completion_probabilities"], timings=r["timings"])
                                 for r in replies]))
    for r in replies:
        t = r["timings"]
        print(f"{t['prompt_n']} prompt tokens in {t['prompt_ms']/1000:.1f} s, {t['predicted_per_second']:.1f} tok/s,",
              hashlib.sha256(json.dumps(r["tokens"]).encode()).hexdigest()[:12])


def differences(x, y):
    """Largest top-5 log-probability difference at each generated position."""
    if [[p["id"] for p in s["top_logprobs"]] for s in x["probs"]] != [[p["id"] for p in s["top_logprobs"]] for s in y["probs"]]:
        return None
    return [max(abs(p["logprob"] - q["logprob"]) for p, q in zip(s["top_logprobs"], t["top_logprobs"]))
            for s, t in zip(x["probs"], y["probs"])]


def compare(a):
    same = True
    for turn, (x, y) in enumerate(zip(json.loads(a.a.read_text()), json.loads(a.b.read_text()), strict=True)):
        diff = differences(x, y)
        equal = x["tokens"] == y["tokens"] and diff is not None and not any(diff)
        same &= equal
        detail = "different top-5 candidates" if diff is None else f"largest difference {max(diff):.4f}, first token {diff[0]:.4f}"
        print(f"turn {turn}: {'identical' if equal else 'DIFFERENT'}; {detail}")
    return 0 if same else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run", help="start SERVER, record OUT and stop it")
    r.add_argument("server")
    r.add_argument("out", type=Path)
    r.add_argument("--context", type=int, default=131072)
    r.add_argument("--width", type=int, default=4096)
    r.add_argument("--host-pool", default="22528")
    r.add_argument("--chars", type=int, default=200000, help="prompt length; 200000 is about 57K tokens")
    r.add_argument("--max-power-w", type=float, default=180, help="refuse to start above this GPU limit")
    r.add_argument("options", nargs="*", help="after --: server options such as --moe-cache-mib 1024")
    r.set_defaults(call=run)
    c = sub.add_parser("compare", help="exit 1 unless two recordings are identical")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.set_defaults(call=compare)
    a = p.parse_args()
    sys.exit(a.call(a))


if __name__ == "__main__":
    main()
