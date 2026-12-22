#!/usr/bin/env python3
"""Tabulate fresh bench/paired.py directories after checking every run matches the first one."""
import argparse
import json
import math
import sys
from pathlib import Path

SAME = ("output_sha256", "generated", "finish_reason", "prompt_sha256", "prompt_ids_sha256", "prompt_tokens",
        "greedy", "seed", "effort", "merge_effort", "depth", "draft", "gpu", "gpu_expert_layers", "cpu_share",
        "demand", "cache_mib", "ctx", "threads")
NUMS = ("index", "decode_tps", "wall_s", "init_s", "ttft_s", "p95_ms", "p99_ms", "max_rss_kib")
HEAD = ("dir", "index", "label", "generated", "decode_tps", "wall_s", "init_s", "ttft_s", "p95_ms", "p99_ms",
        "decode_read_GB", "peak_rss_GiB", "upload_MiB/token")


def field(row, *keys):
    value = row
    for key in keys:
        if not isinstance(value, dict) or value.get(key) is None:
            raise ValueError(f"missing {'.'.join(keys)}")
        value = value[key]
    return value


def number(row, *keys):
    value = field(row, *keys)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"non-numeric {'.'.join(keys)}")
    return value


def load(directory):
    path = directory / "summary.jsonl"
    rows = [(n, json.loads(line)) for n, line in enumerate(path.read_text().splitlines(), 1) if line.strip()]
    if not rows:
        raise ValueError(f"{path}: empty summary")
    return path, rows


def cell(text):
    return str(text).replace("|", "\\|")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", nargs="+", type=Path, help="bench/paired.py output directories")
    args = p.parse_args()
    table, first = [], None
    try:
        for directory in args.dirs:
            path, rows = load(directory)
            for n, row in rows:
                try:
                    ident = {k: field(row, k) for k in SAME}
                    ident.update(prime_sha256=row.get("prime_sha256"), profiled="cupti" in row,
                                 warmup="warmup_s" in row)
                    first = first or ident
                    diff = [k for k in ident if ident[k] != first[k]]
                    if diff:
                        raise ValueError(f"differs from first row in {', '.join(diff)}")
                    v = {k: number(row, k) for k in NUMS}
                    label = field(row, "label")
                    generated = number(row, "generated")
                    if not isinstance(generated, int) or generated <= 0 or not isinstance(label, str):
                        raise ValueError("bad generated count or label")
                    reads = number(row, "read_bytes", "decode")
                    upload = (number(row, "staging", "decode", "direct_bytes")
                              + number(row, "staging", "decode", "staged_bytes"))
                except ValueError as e:
                    raise ValueError(f"{path}:{n}: {e}") from None
                table.append((cell(directory.resolve().name), v["index"], cell(label), generated,
                              f"{v['decode_tps']:.2f}", f"{v['wall_s']:.2f}", f"{v['init_s']:.3f}",
                              f"{v['ttft_s']:.3f}", f"{v['p95_ms']:.1f}", f"{v['p99_ms']:.1f}",
                              f"{reads / 1e9:.3f}", f"{v['max_rss_kib'] / 2**20:.2f}",
                              f"{upload / 2**20 / generated:.2f}"))
    except (OSError, ValueError) as e:
        sys.exit(f"pairs_report: {e}")
    print(f"Identical across {len(table)} runs: output {first['output_sha256'][:12]}, "
          f"{first['generated']} tokens ({first['finish_reason']}), ctx {first['ctx']}, "
          f"cache {first['cache_mib']} MiB, GPU expert layers {first['gpu_expert_layers']}, "
          f"draft {first['draft']} depth {first['depth']}, greedy {first['greedy']}, seed {first['seed']}.\n")
    print("| " + " | ".join(HEAD) + " |")
    print("|" + "---|" * len(HEAD))
    for row in table:
        print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    main()
