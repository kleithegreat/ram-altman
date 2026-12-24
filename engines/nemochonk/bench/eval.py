#!/usr/bin/env python3
"""Benchmark NemoChonk-Nano GGUFs on ram-nemochonk with math.txt and code.txt."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bench import harness

REPO_ROOT = Path(__file__).resolve().parents[3]
PLAN_RE = re.compile(r"moe_cache|moe cache|direct I/O|llama_kv_cache|buffer size|compute buffer|offloaded", re.I)
CACHE_HIT_RE = re.compile(r"moe cache.*?(\d+(?:\.\d+)?)\s*%.*?(\d+(?:\.\d+)?)\s*(MiB|GiB|MB|GB)", re.I)


def evict_file(path: Path) -> None:
    subprocess.run([sys.executable, "-B", str(REPO_ROOT / "bench/evict.py"), str(path)], check=True)


def run_arm(
    server_bin: Path,
    model_path: Path,
    quant: str,
    label: str,
    ctx: int,
    n_cpu_moe: int | None,
    moe_cache_mib: int,
    direct_io: bool,
    cold: bool,
    out_dir: Path,
    port: int,
    max_tokens: int,
    seed: int,
    layout: dict,
    extra_args: list[str],
) -> list[dict]:
    arm_dir = out_dir / label
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = arm_dir / "server.log"
    if cold:
        evict_file(model_path)

    res_pre = harness.expert_residency([model_path], layout)
    cmd = [
        str(server_bin),
        "--quant", quant,
        "--direct-io" if direct_io else "--no-direct-io",
        "--port", str(port),
        "-c", str(ctx),
        "--moe-cache-mib", str(moe_cache_mib),
        *(["--n-cpu-moe", str(n_cpu_moe)] if n_cpu_moe is not None else []),
        *extra_args,
    ]
    base_url = f"http://127.0.0.1:{port}"
    env = dict(**__import__("os").environ, MODEL=str(model_path))

    records = []
    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            ready_s = harness.wait_health(base_url, proc=proc, timeout_s=300.0)
            res_ready = harness.expert_residency([model_path], layout)
            io_ready = harness.proc_io_mem(proc.pid)

            for task in ("math", "code"):
                prompt = (REPO_ROOT / f"bench/prompts/{task}.txt").read_text()
                payload = {
                    "model": "nemochonk",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "min_p": 0.005,
                    "seed": seed,
                    "max_tokens": max_tokens,
                    "timings_per_token": False,
                }
                io_before = harness.proc_io_mem(proc.pid)
                result = harness.stream_chat(base_url, payload, timeout_s=3600.0)
                io_after = harness.proc_io_mem(proc.pid)
                res_after = harness.expert_residency([model_path], layout)

                # Save full response under ignored build/ for offline grading (e.g. check_intervals.py).
                raw_out = arm_dir / f"{task}.json"
                raw_out.write_text(json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": result["content"], "reasoning_content": result["reasoning"]}, "finish_reason": result["finish_reason"]}],
                    "usage": result["usage"],
                    "timings": result["timings"],
                }))

                read_delta = None
                if io_before["read_bytes"] is not None and io_after["read_bytes"] is not None:
                    read_delta = io_after["read_bytes"] - io_before["read_bytes"]
                majflt_delta = None
                if io_before["majflt"] is not None and io_after["majflt"] is not None:
                    majflt_delta = io_after["majflt"] - io_before["majflt"]

                content_sha = hashlib.sha256(result["content"].encode("utf-8")).hexdigest()[:12]
                math_ok = ("7/22" in result["content"] or "7 / 22" in result["content"]) if task == "math" else None
                rec = {
                    "arm": label,
                    "quant": quant,
                    "task": task,
                    "cold_launch": cold,
                    "ctx": ctx,
                    "n_cpu_moe": n_cpu_moe,
                    "moe_cache_mib": moe_cache_mib,
                    "direct_io": direct_io,
                    "ready_s": round(ready_s, 3),
                    "startup_read_bytes": io_ready["read_bytes"],
                    "http_s": round(result["http_s"], 3),
                    "first_output_s": round(result["first_output_s"], 3) if result["first_output_s"] is not None else None,
                    "first_content_s": round(result["first_content_s"], 3) if result["first_content_s"] is not None else None,
                    "committed_tok_s": round(result["committed_tok_s"], 2) if result["committed_tok_s"] is not None else None,
                    "gap_p50_ms": round(result["gap_p50_ms"], 2) if result["gap_p50_ms"] is not None else None,
                    "gap_p95_ms": round(result["gap_p95_ms"], 2) if result["gap_p95_ms"] is not None else None,
                    "gap_p99_ms": round(result["gap_p99_ms"], 2) if result["gap_p99_ms"] is not None else None,
                    "timings": result["timings"],
                    "finish_reason": result["finish_reason"],
                    "reasoning_chars": len(result["reasoning"]),
                    "content_chars": len(result["content"]),
                    "content_sha": content_sha,
                    "math_7_22": math_ok,
                    "read_bytes": read_delta,
                    "majflt": majflt_delta,
                    "vm_hwm_kib": io_after["vm_hwm_kib"],
                    "vm_rss_kib": io_after["vm_rss_kib"],
                    "vm_swap_kib": io_after["vm_swap_kib"],
                    "expert_cached_pre_mib": round(res_pre["expert_cached"] / (1024**2), 1),
                    "expert_cached_ready_mib": round(res_ready["expert_cached"] / (1024**2), 1),
                    "expert_cached_after_mib": round(res_after["expert_cached"] / (1024**2), 1),
                    "expert_total_mib": round(res_after["expert_bytes"] / (1024**2), 1),
                }
                records.append(rec)
                print(json.dumps(rec, separators=(",", ":")), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    # Attach final log summary lines (moe cache hit rates / direct io mode).
    log_txt = log_path.read_text(errors="replace")
    summary_lines = [l for l in log_txt.splitlines() if PLAN_RE.search(l)][-35:]
    (arm_dir / "summary_lines.txt").write_text("\n".join(summary_lines) + "\n")
    dio_lines = [l for l in log_txt.splitlines() if "direct I/O" in l]
    cache_lines = [l for l in log_txt.splitlines() if re.search(r"moe.?cache.*(hit|upload|miss|fill|buffer|slot)", l, re.I)]
    for rec in records:
        rec["direct_io_log"] = dio_lines[-1] if dio_lines else None
        rec["moe_cache_log"] = cache_lines[-5:] if cache_lines else []
    (arm_dir / "records.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in records) + "\n")
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", type=Path, default=REPO_ROOT / "build/server-nemochonk/bin/ram-nemochonk")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--quant", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--n-cpu-moe", type=int, default=28)
    ap.add_argument("--moe-cache-mib", type=int, default=3500)
    ap.add_argument("--direct-io", action="store_true")
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    layout = harness.gguf_tensor_layout([args.model])
    extra = [x for x in args.extra if x != "--"]
    run_arm(
        server_bin=args.server,
        model_path=args.model,
        quant=args.quant,
        label=args.label,
        ctx=args.ctx,
        n_cpu_moe=args.n_cpu_moe,
        moe_cache_mib=args.moe_cache_mib,
        direct_io=args.direct_io,
        cold=args.cold,
        out_dir=args.out,
        port=args.port,
        max_tokens=args.max_tokens,
        seed=args.seed,
        layout=layout,
        extra_args=extra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
