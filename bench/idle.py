#!/usr/bin/env python3
"""Wait for a quiet desktop, or sample other processes' load during a run. See docs/archive/wave6.md."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HZ_FIELDS = slice(1, 9)


def parse_cpu(line):
    """Return total and busy jiffies, counting iowait as idle."""
    v = list(map(int, line.split()[HZ_FIELDS]))
    return sum(v), sum(v) - v[3] - v[4]


def foreign_pct(before, after, own):
    """Share of all CPU time used outside the measured server, in percent."""
    total, busy = (b - a for a, b in zip(before, after))
    return round(100 * max(0, busy - max(0, own)) / total, 1) if total else 0.0


def summarize(rows):
    load = sorted(r["foreign_pct"] for r in rows)
    if not load:
        raise ValueError("no load samples")
    return dict(samples=len(load), foreign_cpu_pct_p50=load[len(load)//2],
                foreign_cpu_pct_p95=load[int(.95*len(load))], foreign_cpu_pct_max=load[-1],
                min_free_mib=min(r["free_mib"] for r in rows))


def cpu():
    with open("/proc/stat") as f:
        return parse_cpu(f.readline())


def server_ticks():
    total = 0
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            name, rest = path.read_text().split("(", 1)[1].rsplit(")", 1)
        except (OSError, IndexError):
            continue
        if name == "ram-http":
            fields = rest.split()
            total += int(fields[11]) + int(fields[12])
    return total


def free_mib():
    return int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).split()[0])


def wait(need, limit, busy_max, interval=5, quiet=4):
    start, streak = time.monotonic(), 0
    while True:
        before = cpu()
        time.sleep(interval)
        load, free = foreign_pct(before, cpu(), 0), free_mib()
        streak = streak + 1 if free >= need and load < busy_max else 0
        if not streak and int((time.monotonic()-start)/interval) % 6 == 1:
            print(f"waiting for a quiet desktop: free {free}/{need} MiB, outside CPU {load}% (limit {busy_max}%)",
                  file=sys.stderr, flush=True)
        waited = time.monotonic() - start
        if streak >= quiet or waited > limit:
            ok = streak >= quiet
            print(json.dumps(dict(idle=ok, waited_s=round(waited), free_mib=free, need_mib=need, cpu_pct=load)), flush=True)
            return ok


def watch(path, interval=5):
    before, ticks = cpu(), server_ticks()
    with path.open("w") as f:
        while True:
            time.sleep(interval)
            now, own = cpu(), server_ticks()
            row = dict(t=round(time.time(), 1), foreign_pct=foreign_pct(before, now, own-ticks), free_mib=free_mib())
            print(json.dumps(row), file=f, flush=True)
            before, ticks = now, own


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("wait")
    p.add_argument("need_mib", type=int)
    p.add_argument("--limit", type=float, default=3000, help="give up after this many seconds")
    p.add_argument("--busy", type=float, default=8, help="maximum CPU percent")
    for name in ("watch", "report"):
        sub.add_parser(name).add_argument("path", type=Path)
    args = parser.parse_args()
    if args.mode == "wait":
        raise SystemExit(not wait(args.need_mib, args.limit, args.busy))
    if args.mode == "watch":
        watch(args.path)
    print(json.dumps(summarize([json.loads(s) for s in args.path.read_text().splitlines()])))
