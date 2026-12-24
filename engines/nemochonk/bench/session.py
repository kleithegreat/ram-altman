#!/usr/bin/env python3
"""Functional session on ram-nemochonk: long-prompt recall, follow-up, cancellation, API smoke test and graded answers. See docs/nemochonk-tuning.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from bench import harness
from bench.check_intervals import grade

FACTS = [("Marlow", "copper-lantern-4417"), ("Ondine", "granite-sparrow-9038"), ("Tavish", "velvet-harbor-2265")]
SAMPLING = dict(temperature=1.0, top_p=1.0, min_p=0.005, seed=42)


def long_text(url, tokens):
    """Repository documents and source up to a token count, with a fact at three depths."""
    files = sorted((ROOT / "docs").rglob("*.md")) + sorted((ROOT / "engines/qwen4/src").glob("*")) + sorted((ROOT / "bench").glob("*.py"))
    text = "\n\n".join(f"=== {f.relative_to(ROOT)} ===\n{f.read_text(errors='replace')}" for f in files if f.is_file())
    req = urllib.request.Request(url + "/tokenize", json.dumps(dict(content=text[:tokens * 6])).encode(), {"Content-Type": "application/json"})
    n = len(json.load(urllib.request.urlopen(req))["tokens"])
    text = text[:int(min(len(text), tokens * 6) * min(1, tokens / n))]
    for depth, (name, code) in zip((0.85, 0.5, 0.1), reversed(FACTS)):
        at = text.index("\n", int(len(text) * depth))
        text = text[:at] + f"\n\nNote: the access code of {name} is {code}.\n\n" + text[at:]
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    ap.add_argument("--server", type=Path, default=ROOT / "build/server-nemochonk/bin/ram-nemochonk")
    ap.add_argument("--long", type=int, default=50000, help="tokens of the long prompt, 0 to skip")
    ap.add_argument("--no-grade", action="store_true", help="skip the graded math and code answers")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("args", nargs="*", help="server options after --")
    a = ap.parse_args()
    out = ROOT / "build/nemo" / a.label
    out.mkdir(parents=True)
    url = f"http://127.0.0.1:{a.port}"
    rec = dict(label=a.label, server=os.path.realpath(a.server), args=a.args, env=a.env, steps=[])

    with (out / "server.log").open("w") as log:
        proc = subprocess.Popen([str(a.server), *a.args, "--port", str(a.port), "--verbosity", "4"], stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, **dict(e.split("=", 1) for e in a.env)))

        def ask(name, messages, check, **kw):
            before = harness.proc_io_mem(proc.pid)
            r = harness.stream_chat(url, dict(messages=messages, **{**SAMPLING, "max_tokens": 16384, **kw}))
            t, after = r["timings"], harness.proc_io_mem(proc.pid)
            (out / f"{name}.json").write_text(json.dumps(dict(content=r["content"], reasoning=r["reasoning"], timings=t)))
            avail = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024
            rec["steps"].append(dict(step=name, ok=bool(r["finish_reason"] == "stop" and check(r["content"])), finish=r["finish_reason"],
                                     prompt_n=t["prompt_n"], prompt_s=round(t["prompt_ms"] / 1e3, 1), prompt_tok_s=round(t["prompt_per_second"], 1),
                                     n=t["predicted_n"], tok_s=round(r["committed_tok_s"], 2), http_s=round(r["http_s"], 1),
                                     p50=round(r["gap_p50_ms"], 1), p95=round(r["gap_p95_ms"], 1), p99=round(r["gap_p99_ms"], 1),
                                     read_gb=round((after["read_bytes"] - before["read_bytes"]) / 1e9, 2), mem_available_mib=avail,
                                     swap_mib=(after["vm_swap_kib"] or 0) // 1024,
                                     sha=hashlib.sha256((r["reasoning"] + "\0" + r["content"]).encode()).hexdigest()[:12]))
            print(json.dumps(rec["steps"][-1]), flush=True)
            return r

        try:
            rec["ready_s"] = round(harness.wait_health(url, proc=proc), 1)
            if not a.no_grade:
                def code_ok(text):
                    g = grade(text)
                    rec["code_cases"] = [g["passed"], g["total"]]
                    return g["passed"] == g["total"]
                ask("math", [dict(role="user", content=(ROOT / "bench/prompts/math.txt").read_text())], lambda s: re.search(r"7\s*/\s*22|frac\{7\}\{22\}", s))
                ask("code", [dict(role="user", content=(ROOT / "bench/prompts/code.txt").read_text())], code_ok)
            if a.long:
                q = "\n\nWhat are the access codes of Marlow, Ondine and Tavish? Give the three codes in that order."
                m = [dict(role="user", content=long_text(url, a.long) + q)]
                r = ask("long", m, lambda s: all(c in s for _, c in FACTS))
                m += [dict(role="assistant", content=r["content"], reasoning_content=r["reasoning"]),
                      dict(role="user", content="Now write a detailed summary of the documents above, in about 600 words, and end with Ondine's code.")]
                ask("follow-up", m, lambda s: FACTS[1][1] in s)
            # cancel a stream after a few chunks, then check that the server answers
            body = dict(messages=[dict(role="user", content="Write a long story about a lighthouse.")], stream=True, max_tokens=4096, **SAMPLING)
            req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as s:
                for _ in range(80):
                    s.readline()
            t0 = time.time()
            ask("after-cancel", [dict(role="user", content="What is 15+2? Reply with the number only.")], lambda s: "17" in s)
            rec["cancel_to_answer_s"] = round(time.time() - t0, 1)
            if not a.no_smoke:
                p = subprocess.run([sys.executable, str(ROOT / "bench/serve_smoke.py"), "--root", url, "--model", "nemochonk", "--max-tokens", "4096"],
                                   text=True, capture_output=True)
                (out / "smoke.txt").write_text(p.stdout + p.stderr)
                rec["smoke"] = p.stdout.strip().splitlines()[-1]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    log = (out / "server.log").read_text(errors="replace")
    rec["pool"] = [l.split("I ", 1)[-1] for l in log.splitlines() if "host pool" in l]
    rec["ok"] = all(s["ok"] for s in rec["steps"]) and rec.get("smoke", "6/6").startswith("6/6")
    (out / "record.json").write_text(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "steps"}))
    sys.exit(not rec["ok"])


if __name__ == "__main__":
    main()
