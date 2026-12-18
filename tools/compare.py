#!/usr/bin/env python3
"""Compare two float32 logit dumps on matched histories, over the full vocabulary."""
import argparse
import array
import json
import math
from pathlib import Path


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
    args = parser.parse_args()
    a, b = args.logits
    size = a.stat().st_size
    if args.vocab < 1 or not size or size % (args.vocab*4) or size != b.stat().st_size:
        parser.error("expected equal numbers of complete logit rows")
    worst = 0
    with a.open("rb") as x, b.open("rb") as y:
        for step in range(size//(args.vocab*4)):
            row = compare(array.array("f", x.read(args.vocab*4)), array.array("f", y.read(args.vocab*4)))
            worst = max(worst, row["kl_nats"])
            print(json.dumps(dict(step=step, **row)))
    if args.max_kl is not None and worst > args.max_kl:
        raise SystemExit(f"worst KL {worst} exceeds {args.max_kl}")
