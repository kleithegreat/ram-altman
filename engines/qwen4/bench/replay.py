#!/usr/bin/env python3
"""Replay one-token-at-a-time expert demand. Assumptions: docs/archive/benchmarks.md."""
import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path


def strides(layout):
    tensors = layout["model"]["tensors"]
    meta = layout["model"]["metadata"]
    count = meta["qwen4exp.block_count"] - meta["qwen4exp.nextn_predict_layers"]
    sizes = []
    for layer in range(count):
        size = 0
        for proj in ("gate", "up", "down"):
            t = tensors[f"blk.{layer}.ffn_{proj}_exps.weight"]
            if t["shape"][2:] != [256, 1] or t["bytes"] % 256:
                raise ValueError("unexpected expert layout")
            size += t["bytes"] // 256
        sizes.append(size)
    return sizes


def load(lines, layers, start):
    rows = defaultdict(dict)
    for line in lines:
        r = json.loads(line)
        pos, layer, ids = r["position"], r["layer"], tuple(r["ids"])
        if pos < start:
            continue
        if not 0 <= layer < layers or layer in rows[pos]:
            raise ValueError(f"invalid or duplicate layer {layer} at {pos}")
        if len(ids) != 8 or len(set(ids)) != 8 or not all(0 <= e < 256 for e in ids):
            raise ValueError(f"invalid top-k at {pos}:{layer}")
        rows[pos][layer] = ids
    if not rows or sorted(rows) != list(range(start, start+len(rows))):
        raise ValueError("missing decode positions")
    if any(len(r) != layers for r in rows.values()):
        raise ValueError("incomplete route: start at prompt_tokens - 1 or later")
    return [[rows[i][l] for i in sorted(rows)] for l in range(layers)]


def simulate(trace, sizes, slots, warmup, depth):
    hits = Counter()
    for l, (routes, size) in enumerate(zip(trace, sizes, strict=True)):
        future = defaultdict(deque)
        for i, ids in enumerate(routes):
            for e in ids:
                future[e].append(i)
        oracle, lru = set(), {}
        counts = defaultdict(Counter)
        for i, ids in enumerate(routes):
            active = set(ids)
            missing = active.difference(lru)
            prev = trace[l-1][i] if l else ()
            if i >= warmup:
                hits["demand"] += len(ids)*size
                hits["lru_miss"] += len(missing)*size
                hits["oracle_miss"] += len(active-oracle)*size
                if prev:
                    scores = Counter()
                    for e in prev:
                        scores.update(counts[e])
                    guesses = {e for e, _ in scores.items() if e not in lru}
                    picks = set(sorted(guesses, key=lambda e: (-scores[e],e))[:depth])
                    hits["predicted"] += len(picks)*size
                    hits["useful"] += len(picks & missing)*size
            for e in prev:
                counts[e].update(ids)
            for e in ids:
                lru.pop(e, None)
                lru[e] = None
                future[e].popleft()
            while len(lru) > slots:
                del lru[next(iter(lru))]
            # Belady with bypass: retain the nearest future reuses after each simultaneous top-k.
            oracle = set(sorted(oracle | active, key=lambda e: future[e][0] if future[e] else len(routes))[:slots])
    n = len(trace[0])-warmup
    if n <= 0:
        raise ValueError("no scored tokens")
    return dict(slots_per_layer=slots, bytes_used=slots*sum(sizes), tokens=n,
                lru_byte_hit=1-hits["lru_miss"]/hits["demand"],
                oracle_byte_hit=1-hits["oracle_miss"]/hits["demand"],
                miss_bytes_per_token=hits["lru_miss"]/n,
                prediction_precision=hits["useful"]/hits["predicted"] if hits["predicted"] else None,
                miss_coverage=hits["useful"]/hits["lru_miss"] if hits["lru_miss"] else None,
                wasted_prefetch_bytes_per_token=(hits["predicted"]-hits["useful"])/n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "stats", "trace"):
        p.add_argument(name, type=Path)
    p.add_argument("--mib", type=int, nargs="+", default=[3072, 5500, 8192])
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--depth", type=int, default=2)
    a = p.parse_args()
    if min(a.warmup, a.depth, *a.mib) < 0:
        p.error("budgets and counts must be non-negative")
    sizes = strides(json.loads(a.layout.read_text()))
    stats = json.loads(a.stats.read_text())
    with a.trace.open() as f:
        trace = load(f, len(sizes), stats["prompt_tokens"]-1)
    if len(trace[0]) not in (len(stats["generated_ids"]), len(stats["generated_ids"])+1):
        p.error("trace and generation length differ")
    for budget in a.mib:
        slots = min(256, (budget << 20)//sum(sizes))
        print(json.dumps(simulate(trace, sizes, slots, a.warmup, a.depth)))


if __name__ == "__main__":
    main()
