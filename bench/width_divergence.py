#!/usr/bin/env python3
"""Summarize distribution shifts between two audited probe captures on their common history. Needs NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import long_logits
else:
    import long_logits


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def summarize(a, b, rows=16):
    """Raw temperature-1 distributions, before top-k or top-p. KL is from a to b, in nats."""
    kl, tv, same = [], [], 0
    for i in range(0, len(a), rows):
        p, q = log_softmax(a[i:i+rows]), log_softmax(b[i:i+rows])
        kl.extend((np.exp(p)*(p-q)).sum(-1))
        tv.extend(.5*np.abs(np.exp(p)-np.exp(q)).sum(-1))
        same += int((a[i:i+rows].argmax(-1) == b[i:i+rows].argmax(-1)).sum())
    return dict(rows=len(a), top1_agree=same, kl_mean=float(np.mean(kl)), kl_max=float(np.max(kl)),
                tv_mean=float(np.mean(tv)), tv_max=float(np.max(tv)), worst_row=int(np.argmax(kl)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rows", type=int, help="limit to the first N shared rows")
    args = parser.parse_args()
    pair = long_logits.compare(args.baseline, args.candidate, width=True)
    n = min(pair["compared_rows"], args.rows or pair["compared_rows"])
    maps = [np.memmap(p/"logits.bin", "<f4", "r").reshape(-1, pair["vocab"])[:n] for p in (args.baseline, args.candidate)]
    print(json.dumps(dict(baseline=args.baseline.name, candidate=args.candidate.name, prompt_n=pair["prompt_n"],
                          widths=[a["batch"] for a in pair["arms"]], common_sampled_ids=pair["common_sampled_ids"],
                          **summarize(*maps))))
