#!/usr/bin/env python3
"""Compare two float32 logit dumps on matched histories, over the full vocabulary."""
import argparse
import array
import heapq
import json
import math
from pathlib import Path


def nucleus(logits):
    """Double-precision diagnostic for the runner's temperature 1, top-20 then top-p .95."""
    order = heapq.nlargest(20, range(len(logits)), key=logits.__getitem__)
    weights = {i: math.exp(logits[i]-logits[order[0]]) for i in order}
    cutoff = 0.95 * math.fsum(weights.values())
    selected = {}
    total = 0.
    for i, w in weights.items():
        selected[i] = w
        total += w
        if total >= cutoff:
            break
    return {i: w/total for i, w in selected.items()}


def sampling_delta(a, b):
    p, q = nucleus(a), nucleus(b)
    tv = math.fsum(abs(p.get(i, 0.)-q.get(i, 0.)) for i in p.keys() | q.keys()) / 2
    return {"filtered_tv": tv, "support_changed": p.keys() != q.keys()}


def compare(a, b):
    if len(a) != len(b) or not a or not all(map(math.isfinite, (*a, *b))):
        raise ValueError("expected finite, equally sized, nonempty vectors")
    def log_z(x):
        m = max(x)
        return m + math.log(math.fsum(math.exp(v - m) for v in x))
    za, zb = log_z(a), log_z(b)
    pa, pb = ([math.exp(v-z) for v in x] for x, z in ((a, za), (b, zb)))
    return {
        "vocab": len(a),
        "top1": [a.index(max(a)), b.index(max(b))],
        "max_abs": max(abs(x-y) for x, y in zip(a, b)),
        "kl_nats": math.fsum(p*((x-za)-(y-zb)) for p, x, y in zip(pa, a, b)),
        "total_variation": math.fsum(abs(p-q) for p, q in zip(pa, pb))/2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logits", type=Path, nargs=2, metavar="FILE")
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--max-kl", type=float, help="fail if any prefix exceeds this KL in nats")
    parser.add_argument("--qwen-sampling", action="store_true", help="compare top-20 / top-p .95 distributions")
    args = parser.parse_args()
    a, b = args.logits
    size = a.stat().st_size
    if args.vocab < 1 or not size or size % (args.vocab*4) or size != b.stat().st_size:
        parser.error("expected equal numbers of complete logit rows")
    worst = 0
    with a.open("rb") as x, b.open("rb") as y:
        for step in range(size//(args.vocab*4)):
            left, right = (array.array("f", f.read(args.vocab*4)) for f in (x, y))
            row = compare(left, right)
            if args.qwen_sampling:
                row.update(sampling_delta(left, right))
            worst = max(worst, row["kl_nats"])
            print(json.dumps(dict(step=step, **row)))
    if args.max_kl is not None and worst > args.max_kl:
        raise SystemExit(f"worst KL {worst} exceeds {args.max_kl}")
