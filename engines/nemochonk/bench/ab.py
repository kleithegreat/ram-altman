#!/usr/bin/env python3
"""Short greedy A/B arm for NemoChonk: fixed prompts, output hashes, cache statistics and a power log. See docs/nemochonk-tuning.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from bench import harness

MODEL = Path.home() / (".magnitude/models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/"
                       "230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf")
STATS = re.compile(r"llama_moe_cache: ubatch\s+(<= 8|> 8): hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB")


def gpu(field):
    return float(subprocess.check_output(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"], text=True).split()[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    ap.add_argument("--server", type=Path, default=ROOT / "build/server-nemochonk/bin/ram-nemochonk")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--out", type=Path, default=ROOT / "build/nemo")
    ap.add_argument("--tasks", default="math:150,code:500", help="name:max_tokens, prompts from bench/prompts/NAME.txt")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--sample", action="store_true", help="recommended sampling (temperature 1, min-p 0.005) instead of greedy")
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--cache", type=int, help="expert cache in MiB instead of the launcher's")
    ap.add_argument("args", nargs="*", help="extra server options after --")
    a = ap.parse_args()

    out = a.out / a.label
    out.mkdir(parents=True)
    env = dict(os.environ, MODEL=str(a.model), **dict(e.split("=", 1) for e in a.env))
    cmd = [str(a.server), *a.args, "--port", str(a.port), *(["--moe-cache-mib", str(a.cache)] if a.cache else []), "--verbosity", "4"]
    url = f"http://127.0.0.1:{a.port}"
    rows = []
    with (out / "server.log").open("w") as log, (out / "power.csv").open("w") as power:
        meter = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw.instant,temperature.gpu,clocks.sm,memory.free",
                                  "--format=csv,noheader,nounits", "-lms", "250"], stdout=power)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            ready = harness.wait_health(url, proc=proc)
            for spec in a.tasks.split(","):
                task, limit = spec.split(":")
                before = harness.proc_io_mem(proc.pid)
                r = harness.stream_chat(url, dict(messages=[dict(role="user", content=(ROOT / f"bench/prompts/{task}.txt").read_text())],
                                                  seed=42, max_tokens=int(limit),
                                                  **(dict(temperature=1.0, top_p=1.0, min_p=0.005) if a.sample else dict(temperature=0))))
                after = harness.proc_io_mem(proc.pid)
                text = r["reasoning"] + "\0" + r["content"]
                (out / f"{task}-{len(rows)}.txt").write_text(text)
                t = r["timings"]
                rows.append(dict(task=task, n=t["predicted_n"], tok_s=round(r["committed_tok_s"], 2),
                                 prompt_n=t["prompt_n"], prompt_ms=round(t["prompt_ms"]), first_s=round(r["first_output_s"], 2),
                                 p50=round(r["gap_p50_ms"], 1), p95=round(r["gap_p95_ms"], 1), p99=round(r["gap_p99_ms"], 1),
                                 read_gb=round((after["read_bytes"] - before["read_bytes"]) / 1e9, 2),
                                 majflt=after["majflt"] - before["majflt"], sha=hashlib.sha256(text.encode()).hexdigest()[:12]))
            free = gpu("memory.free")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            meter.terminate()
            meter.wait()
    watts = [float(l.split(",")[1]) for l in (out / "power.csv").read_text().splitlines() if l.count(",") == 4]
    stats = {m[1]: dict(hits=int(m[2]), misses=int(m[3]), cpu=int(m[4]), hit_pct=float(m[5]), upload_mib=float(m[6]))
             for m in STATS.finditer((out / "server.log").read_text(errors="replace"))}
    rec = dict(label=a.label, server=os.path.realpath(a.server), args=cmd[1:], env=a.env, ready_s=round(ready, 1), free_mib=free,
               watts_max=max(watts), tasks=rows, cache=stats)
    (out / "record.json").write_text(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
