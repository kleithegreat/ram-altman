#!/usr/bin/env python3
"""Summarize a CUPTI_TIMELINE CSV: per-stream busy time, overlap, idle and top kernels for the last part of a run."""
import collections
import subprocess
import sys

path, n_tok_window = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 2.0  # seconds before the end
rows = []
for line in open(path):
    s, k, a, b, n, name = line.rstrip("\n").split(",", 5)
    rows.append((int(a), int(b), int(s), k, int(n), name))
rows.sort()
end = max(r[1] for r in rows)
cut = end - int(n_tok_window * 1e9)
rows = [r for r in rows if r[0] >= cut]
span = rows[-1][1] - rows[0][0]


def busy(items):
    total, last = 0, 0
    for a, b in sorted(items):
        total += max(0, b - max(a, last))
        last = max(last, b)
    return total


kern = [(r[0], r[1]) for r in rows if r[3] == "K"]
h2d = [(r[0], r[1]) for r in rows if r[3] == "M1" and r[4] > 65536]
bk, bh, ball = busy(kern), busy(h2d), busy(kern + h2d)
toks = max(1, sum(1 for r in rows if r[3] == "M2" and r[4] > 100000))  # logits copies
print(f"span {span/1e6:.1f} ms, logits copies {toks}: per token {span/1e6/toks:.2f} ms, kernels {bk/1e6/toks:.2f}, big H2D {bh/1e6/toks:.2f}, "
      f"both {(bk+bh-ball)/1e6/toks:.2f}, idle {(span-ball)/1e6/toks:.2f}")
print(f"H2D {sum(r[4] for r in rows if r[3]=='M1' and r[4]>65536)/1048576/toks:.1f} MiB/token at {sum(r[4] for r in rows if r[3]=='M1' and r[4]>65536)/max(1,bh):.1f} GB/s")
agg = collections.defaultdict(lambda: [0, 0])
for a, b, s, k, n, name in rows:
    key = name if k == "K" else f"copy {k} {'big' if n > 65536 else 'small'}"
    agg[key][0] += b - a
    agg[key][1] += 1
top = sorted(agg.items(), key=lambda x: -x[1][0])[:28]
names = subprocess.run(["c++filt"] + [t[0] for t in top], text=True, capture_output=True).stdout.splitlines() if False else [t[0] for t in top]
for (key, (t, c)), name in zip(top, names):
    print(f"{t/1e6/toks:7.3f} ms/token {c/toks:7.1f} calls {t/1e3/c:8.2f} us  {name[:150]}")
