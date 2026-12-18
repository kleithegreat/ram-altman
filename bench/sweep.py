#!/usr/bin/env python3
"""Run placement candidates serially with identical inputs and save raw evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--prompt", type=Path, default=Path("bench/proof.txt"))
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--plans", nargs="+", default=["layers:19", "cache:5500:0", "cache:5500:0.5"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    prompt = args.prompt.read_bytes()
    for i in range(args.runs):
        for plan in (reversed(args.plans) if i % 2 else args.plans):
            kind, *params = plan.split(":")
            if kind == "layers":
                flags = ["--gpu-expert-layers", str(int(params[0]))]
            elif kind == "cache":
                flags = ["--cache-mib", str(int(params[0])), "--cpu-share", str(float(params[1]))]
            elif kind == "hybrid":
                flags = ["--gpu-expert-layers", str(int(params[0])), "--cache-mib", str(int(params[1]))]
            else:
                p.error("expected layers:N, cache:MiB:share or hybrid:N:MiB")
            path = args.out / f"{i}-{plan.replace(':', '_').replace('.', 'p')}"
            cmd = ["result/bin/qwen", "--gpu", "--tokens", str(args.tokens),
                   "--stats", str(path.with_suffix(".json")), *flags]
            with path.with_suffix(".log").open("wb") as log:
                subprocess.run(cmd, input=prompt, check=True, stdout=subprocess.DEVNULL, stderr=log)
            stats = json.loads(path.with_suffix(".json").read_text())
            gaps = stats["decode_gaps_s"]
            row = dict(plan=plan, run=i, prompt_sha256=hashlib.sha256(prompt).hexdigest(),
                       generated=len(stats["generated_ids"]), prefill_s=stats["prefill_s"],
                       ttft_s=stats["ttft_s"], decode_tps=stats.get("decode_tps"),
                       median_ms=statistics.median(gaps)*1000 if gaps else None)
            with (args.out / "summary.jsonl").open("a") as out:
                print(json.dumps(row), file=out)
            print(row, flush=True)


if __name__ == "__main__":
    main()
