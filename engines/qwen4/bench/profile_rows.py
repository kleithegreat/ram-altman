#!/usr/bin/env python3
"""Collect audited engines/qwen4/bench/profile_run.sh runs into one JSONL: OUT NAME... See docs/archive/orchestrator.md."""
import json
import re
import sys
from pathlib import Path

ROOT = Path("build/w6")


def row(name):
    r = json.loads([x for x in (ROOT/f"{name}.out").read_text().splitlines() if x.startswith("{")][-1])
    log = (ROOT/name/"server.log").read_text()
    load = [json.loads(x) for x in (ROOT/f"{name}.load").read_text().splitlines()]
    cpu = sorted(x["foreign_pct"] for x in load)
    r["desktop"] = dict(samples=len(cpu), foreign_cpu_pct_p50=cpu[len(cpu)//2],
                        foreign_cpu_pct_p95=cpu[int(.95*len(cpu))], min_free_mib=min(x["free_mib"] for x in load))
    loan = re.search(r"^ram: loan (.*) bytes$", log, re.M)
    r["loan"] = {k: int(v) for k, v in (x.split("=") for x in loan[1].split())} if loan else None
    r["decisions"] = re.findall(r"^ram: decision (.*)$", log, re.M)
    return r


if __name__ == "__main__":
    rows = [row(n) for n in sys.argv[2:]]
    with open(sys.argv[1], "x") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=f)
            print(f"{r['session']:14} width {r['batch']:<5} cache {r['cache_mib']:<5} prefill {r['prompt_ms']/1e3:.2f}s "
                  f"decode {r['committed_tps']:.2f} tok/s http {r['elapsed_ms']/1e3:.2f}s free {r['free_mib']} "
                  f"outside CPU p95 {r['desktop']['foreign_cpu_pct_p95']}%")
