#!/usr/bin/env python3
"""Audit bounded prefill and decode CUPTI windows from long_decode. See docs/archive/wave4.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from .long_decode import audit_session
else:
    from long_decode import audit_session


def check(ok, message):
    if not ok:
        raise ValueError(message)


def partition(trace):
    """Assign wall time once, prioritizing kernels over H2D over remaining device work."""
    wall, busy, gap = (trace[key] for key in ("window_ns", "busy_ns", "runtime_gap_ns"))
    kernel, h2d = trace["kernel"]["ns"], trace["h2d"]["ns"]
    overlap = trace["kernel_h2d_ns"]
    rest = [trace[k]["ns"] for k in ("d2h", "other_copy", "memset")]
    check(not trace["clipped_device"] and 0 < kernel <= busy <= wall and 0 <= overlap <= min(kernel, h2d),
          "invalid device window")
    residual = busy - kernel - h2d + overlap
    check(all(0 <= n <= busy for n in rest) and 0 <= residual <= sum(rest), "invalid device union")
    runtime = [trace["runtime"][k] for k in ("memcpy_async", "stream_sync", "graph_launch", "other")]
    check(all(0 <= t["gap_ns"] <= min(gap, t["ns"]) and t["ns"] <= wall for t in runtime)
          and 0 <= gap <= min(wall-busy, sum(t["gap_ns"] for t in runtime)), "invalid runtime union")
    return dict(kernel=kernel, h2d_only_vs_kernel=h2d-overlap, remaining_device=residual,
                runtime_without_device=gap, uncovered=wall-busy-gap)


def compact(trace):
    trace["wall_partition_ns"] = partition(trace)
    kernels = trace.pop("top_kernels")
    check(sum(k["calls"] for k in kernels) == trace["kernel"]["count"]
          and sum(k["ns"] for k in kernels) == trace["kernel_sum_ns"] >= trace["kernel"]["ns"],
          "incomplete kernel groups")
    families = {"attention": ("flash_attn_ext_", "flash_attn_combine_results"),
                "pool_scores": ("lightning_indexer_", "ram_pooled_scores"),
                "pool_selection": ("top_k_radix_", "::topk::DeviceTopK", "top_k_mask_kernel")}
    groups = {key: dict(ns=0, calls=0) for key in families}
    for k in kernels:
        check(all(sum(s[key] for s in k["launches"]) == k[key] for key in ("calls", "ns")),
              "inconsistent kernel shape totals")
        for group, names in families.items():
            if any(name in k["name"] for name in names):
                for key in ("ns", "calls"):
                    groups[group][key] += k[key]
                break
    trace["kernel_groups"] = groups
    trace["largest_kernels"] = [{key: k[key] for key in ("name", "calls", "ns")} for k in kernels[:10]]
    return trace


def check_windows(prefill, targets, width, prompt_n):
    prev = 0
    for t, pos in zip(prefill, targets, strict=True):
        first = t["first_pos"]
        check(prev <= first and pos <= first < pos+width and t["tokens"] == 2*width
              and first+2*width <= prompt_n and 0 < t["submitted_ns"] <= t["window_ns"],
              "misaligned prefill window")
        prev = first+2*width
        t["drain_ns"] = t["window_ns"] - t["submitted_ns"]


def report(path, targets):
    row = audit_session(path)
    check(not row["cache_n"] and not row["truncated"] and row["settings"]["speculative"] == "none"
          and row["batch"] == row["ubatch"] > 32, "expected fresh plain decode with equal bulk widths")
    log = (path / "server.log").read_text()
    check("probe: logits" not in log, "logit capture during profiling")
    samples = [list(map(int, s.split())) for s in re.findall(r"^probe: sample (.+)$", log, re.M)]
    check(len(samples) == row["predicted_n"] and all(len(s) == 9 and min(s) >= 0 for s in samples),
          "incomplete samples")
    records = re.findall(r"^probe: (prefill|cupti) (.+)$", log, re.M)
    check([kind for kind, _ in records] == ["prefill"]*len(targets) + ["cupti"], "missing or extra windows")
    *prefill, decode = [compact(json.loads(data)) for _, data in records]
    check_windows(prefill, targets, row["ubatch"], row["prompt_n"])
    end = decode["end_sample"]
    check(end in (128, 1024) and end <= len(samples), "invalid decode window")
    steps = samples[end-64:end]
    wait = decode["pre_router"]
    routed = 40-row["static"]
    covered = wait["ns"] - wait["uncovered_ns"]
    check(all(s[2] == routed for s in steps) and wait["count"] == 64*routed
          and 0 < wait["kernel_ns"] <= covered <= min(wait["ns"], decode["busy_ns"])
          and wait["ns"] <= decode["window_ns"]
          and covered <= sum(wait[k+"_ns"] for k in ("kernel", "h2d", "d2h", "other_copy", "memset")),
          "invalid pre-router coverage")
    decode.update(steps=64, sampling_ns=sum(s[1] for s in steps), expert_bytes=sum(s[5] for s in steps))
    result = {key: row[key] for key in (
        "session", "backend_sha256", "revision", "build", "settings", "template_sha256", "prompt_sha256",
        "request_sha256", "prompt_n", "predicted_n", "ctx", "k", "v", "static", "cache_mib", "projected_mib",
        "read_bytes", "major_faults", "text_sha256", "cache_n", "uploads_bytes", "host", "batch", "ubatch")}
    result.update(tokens_sha256=hashlib.sha256(json.dumps([s[0] for s in samples]).encode()).hexdigest(),
                  prefill=prefill, decode=decode)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--positions", type=int, nargs="+", default=[])
    args = parser.parse_args()
    print(json.dumps(report(args.session, args.positions), separators=(",", ":")))
