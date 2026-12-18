#!/usr/bin/env python3
"""Compare two float32 next-token logit dumps, without truncating the vocabulary."""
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
    print(json.dumps(compare(*(array.array("f", p.read_bytes()) for p in parser.parse_args().logits))))
