#!/usr/bin/env python3
"""Serialize fresh runner processes and retain compact metrics plus local raw evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def cache_counters(log):
    pattern = (r"llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+) "
               r"\((\d+) on the CPU\), hit rate = [\d.]+%, uploaded = ([\d.]+) MiB")
    matches = re.findall(pattern, log)
    if len(matches) != 1:
        return None
    hits, misses, cpu, uploaded = matches[0]
    return dict(hits=int(hits), misses=int(misses), cpu_misses=int(cpu), uploaded_mib=float(uploaded))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("plans", nargs="+")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--cache", type=int, default=2700)
    p.add_argument("--plain-cache", type=int, help="override MiB for plain controls")
    p.add_argument("--gpu-expert-layers", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", type=Path, default=Path("bench/prompts/proof.txt"))
    p.add_argument("--dflash2", type=Path)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--demand", action="store_true", help="use demand paging for all plans")
    p.add_argument("--prime", type=Path, help="generate once on this prompt before each measured run")
    p.add_argument("--save-text", action="store_true", help="retain local answers including reasoning")
    p.add_argument("--profile", action="store_true", help="trace GPU activity with build/profile/bin/qwen")
    p.add_argument("--force", type=Path, help="record logits on matched prefixes instead of timing")
    args = p.parse_args()
    if args.profile and args.force:
        p.error("profile free generation separately from forced logits")
    args.out.mkdir(parents=True, exist_ok=False)
    prompt = args.prompt.read_bytes()
    cmd = ["result/bin/qwen", "--merge-effort", "--ctx", str(args.ctx), "--tokens", str(args.tokens)]
    ids = json.loads(subprocess.check_output(cmd + ["--render"], input=prompt, stderr=subprocess.DEVNULL))["ids"]
    if args.profile:
        cmd[0] = "build/profile/bin/qwen"
    cmd += ["--gpu", "--gpu-expert-layers", str(args.gpu_expert_layers), "--seed", str(args.seed)]
    if args.greedy:
        cmd.append("--greedy")
    if args.demand:
        cmd.append("--demand")
    if args.prime:
        cmd += ["--prime", str(args.prime)]
    for index, label in enumerate(args.plans):
        flags = []
        plan, _, staging = label.partition("@")
        auto_read = plan.endswith("+auto")
        read_ahead = auto_read or plan.endswith("+read")
        plan = plan.removesuffix("+auto" if auto_read else "+read")
        cache = args.plain_cache if plan == "plain" and args.plain_cache is not None else args.cache
        env = {k: v for k, v in os.environ.items() if k != "RAM_STAGING_MIB"}
        if "@" in label:
            if not staging.isdecimal() or not int(staging) or cache <= 0:
                p.error("staging requires a positive MiB count and an expert cache")
            env["RAM_STAGING_MIB"] = str(int(staging))
        kind, _, depth = plan.partition(":")
        if plan == "demand":
            flags = ["--demand"]
        elif plan == "warm":
            flags = ["--warmup"]
        elif kind == "serial" and args.force:
            flags = ["--depth", str(int(depth)), "--probe-rebuild"]
        elif kind in ("probe", "rebuild") and args.force:
            width, token = depth.split(":")
            flags = ["--depth", str(int(width)), "--probe-suffix", str(int(token))]
            if kind == "rebuild":
                flags.append("--probe-rebuild")
        elif kind in ("mtp", "dflash2") and depth:
            flags = ["--depth", str(int(depth)), "--" + kind]
            if kind == "dflash2":
                if not args.dflash2:
                    p.error("missing --dflash2 GGUF")
                flags.append(str(args.dflash2))
        elif plan != "plain":
            p.error(f"unknown plan: {plan}")
        flags += ["--cache-mib", str(cache)]
        if read_ahead:
            flags.append("--expert-readahead-auto" if auto_read else "--expert-readahead")
        path = args.out / f"{index}.json"
        if args.force:
            flags += ["--force", str(args.force), "--logits", str(path.with_suffix(".bin"))]
        else:
            flags += ["--stats", str(path)]
        destination = path.with_suffix(".txt") if args.save_text else Path("/dev/null")
        with path.with_suffix(".log").open("wb") as log, destination.open("wb") as output_file:
            start = time.monotonic()
            subprocess.run(cmd + flags, input=prompt, env=env,
                           check=True, stderr=log, stdout=output_file)
            wall = time.monotonic() - start
        if args.force:
            if path.with_suffix(".bin").stat().st_size != args.tokens * 248320 * 4:
                raise RuntimeError("incomplete teacher-forced output")
            continue
        row = json.loads(path.read_text())
        if args.profile != ("cupti" in row):
            raise RuntimeError("unexpected profiling mode")
        if "warmup_s" not in row and cache:
            row["process_ubatch_le8"] = cache_counters(path.with_suffix(".log").read_text())
        if args.prime:
            row["prime_sha256"] = hashlib.sha256(args.prime.read_bytes()).hexdigest()
        output = row.pop("generated_ids")
        gaps = row.pop("decode_gaps_s")
        if len(ids) != row["prompt_tokens"] or len(gaps) != max(0, len(output)-1):
            raise RuntimeError("inconsistent token accounting")
        if row.get("draft", "none") != "none":
            counts = row["matched_prefix"]
            if (len(counts) != row["depth"] + 1 or sum(counts) != row["rounds"]
                    or sum(i*n for i, n in enumerate(counts)) != row["accepted"]
                    or not 0 <= row["accepted"] <= row["proposed"] or row["rollbacks"] > row["rounds"]):
                raise RuntimeError("inconsistent draft accounting")
        if int(staging or 0) != row.get("staging", {}).get("mib", 0):
            raise RuntimeError("runner did not apply the staging size")
        advice = row.get("expert_readahead", {})
        if read_ahead != advice.get("enabled", False) or auto_read != advice.get("auto", False):
            raise RuntimeError("runner did not apply expert readahead")
        row.update(plan=plan, label=label, index=index, wall_s=wall, prompt_ids_sha256=digest(ids),
                   prompt_sha256=hashlib.sha256(prompt).hexdigest(), generated=len(output),
                   output_sha256=digest(output), close_think=output.count(248069))
        if row["close_think"] == 1:
            row["answer_tokens"] = len(output) - output.index(248069) - 1
        if len(gaps) >= 2:
            q = statistics.quantiles(gaps, n=100, method="inclusive")
            row.update(p50_ms=q[49]*1000, p95_ms=q[94]*1000, p99_ms=q[98]*1000)
        with (args.out / "summary.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(label, row.get("decode_tps"), wall, row["output_sha256"][:10], flush=True)


if __name__ == "__main__":
    main()
