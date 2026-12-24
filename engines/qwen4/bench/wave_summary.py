#!/usr/bin/env python3
"""Summarize short, trace, and repo benchmark JSONL files as Markdown tables. See docs/archive/decode.md."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys


def load_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path}: empty JSONL file")
    return rows


def detect_schema(rows: list[dict]) -> str:
    sample = rows[0]
    if "probe" in sample and isinstance(sample.get("probe"), dict) and "cupti" in sample["probe"]:
        return "trace"
    if isinstance(sample.get("requests"), list):
        return "short"
    if isinstance(sample.get("turns"), list):
        return "repo"
    raise ValueError("could not detect schema (expected short, trace, or repo)")


def _fmt_pct(a: float, b: float) -> str:
    if a == 0:
        return "-"
    pct = 100.0 * (b - a) / a
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.2f}%"


def _match_hash(value: str | None, prefix: str | None) -> bool:
    return bool(value and prefix and value.startswith(prefix))


def assign_arms(
    rows: list[dict],
    schema: str,
    arm_a: str | None = None,
    arm_b: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    if all(r.get("arm") in ("A", "B") for r in rows):
        arms = [r["arm"] for r in rows]
        legend = {}
        for r, arm in zip(rows, arms):
            if r.get("backend_sha256"):
                legend.setdefault(arm, r["backend_sha256"][:8])
        return arms, legend

    if arm_a or arm_b:
        arms = []
        legend = {}
        for r in rows:
            h = r.get("backend_sha256") or ""
            if _match_hash(h, arm_a):
                arms.append("A")
                legend["A"] = h[:8]
            elif _match_hash(h, arm_b):
                arms.append("B")
                legend["B"] = h[:8]
            else:
                raise ValueError(f"{r.get('session')}: backend_sha256 {h!r} did not match --arm-a/--arm-b")
        return arms, legend

    hashes: list[str] = []
    for r in rows:
        h = r.get("backend_sha256") or ""
        if h and h not in hashes:
            hashes.append(h)

    if len(hashes) == 2:
        # engines/qwen4/bench/backend_pair.py runs short as ABBABAAB, trace as BA, repo as BAAB.
        if schema in ("trace", "repo"):
            b_hash, a_hash = hashes[0], hashes[1]
        else:
            a_hash, b_hash = hashes[0], hashes[1]
        arms = ["A" if (r.get("backend_sha256") or "") == a_hash else "B" for r in rows]
        return arms, {"A": a_hash[:8], "B": b_hash[:8]}

    # Single-plugin paired runs (e.g. RAM_ASYNC_MOE=0/1) follow backend_pair ORDER.
    patterns = {"short": "ABBABAAB", "trace": "BA", "repo": "BAAB"}
    pattern = patterns[schema]
    arms = [pattern[i % len(pattern)] for i in range(len(rows))]
    legend = {arm: hashes[0][:8] for arm in ("A", "B")} if len(hashes) == 1 else {}
    return arms, legend


def _short_stats(group: list[dict]) -> dict:
    warm = [req for row in group for req in row["requests"][1:]]
    n = len(group)
    pred_tokens = sum(req["predicted_n"] - 1 for req in warm)
    pred_ms = sum(req["predicted_ms"] for req in warm)
    tps = 1000.0 * pred_tokens / pred_ms if pred_ms > 0 else 0.0
    http_s = sum(req["elapsed_s"] for req in warm) / n
    reads_mb = sum(req["read_bytes"] for req in warm) / 1e6 / n
    faults = sum(req["major_faults"] for req in warm) / n
    max_swap = max(req["swap_kib"] for req in warm) / 1024.0
    return {
        "decode_tps": tps,
        "warm_http_s": http_s,
        "warm_reads_mb": reads_mb,
        "warm_faults": faults,
        "max_swap_mib": max_swap,
    }


def summarize_short(rows: list[dict], arm_a: str | None = None, arm_b: str | None = None) -> dict:
    arms, legend = assign_arms(rows, "short", arm_a=arm_a, arm_b=arm_b)
    paired = list(zip(rows, arms))
    blocks: list[tuple[str, list[tuple[dict, str]]]] = []
    if len(paired) >= 4 and len(paired) % 4 == 0:
        for i in range(0, len(paired), 4):
            chunk = paired[i : i + 4]
            label = "".join(a for _, a in chunk)
            blocks.append((label, chunk))
    blocks.append(("Pooled", paired))

    summary_rows = []
    for label, chunk in blocks:
        group_a = [r for r, a in chunk if a == "A"]
        group_b = [r for r, a in chunk if a == "B"]
        if not group_a or not group_b:
            continue
        sa, sb = _short_stats(group_a), _short_stats(group_b)
        summary_rows.append({"label": label, "A": sa, "B": sb, "delta_pct": _fmt_pct(sa["decode_tps"], sb["decode_tps"])})
    return {"schema": "short", "legend": legend, "rows": summary_rows}


def format_short_md(rows: list[dict], title: str | None = None, arm_a: str | None = None, arm_b: str | None = None) -> str:
    data = summarize_short(rows, arm_a=arm_a, arm_b=arm_b)
    lines = []
    if title:
        lines.append(f"### {title}")
    if data["legend"]:
        pairs = ", ".join(f"{k}=`{v}`" for k, v in sorted(data["legend"].items()))
        lines.append(f"Arms: {pairs}")
    lines.append("")
    lines.append("| Order | Warm tok/s A → B | Delta | Warm HTTP s | Warm reads MB | Major faults | Max swap MiB |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for item in data["rows"]:
        a, b = item["A"], item["B"]
        lines.append(
            f"| {item['label']} | {a['decode_tps']:.2f} → {b['decode_tps']:.2f} | {item['delta_pct']} | "
            f"{a['warm_http_s']:.2f} → {b['warm_http_s']:.2f} | "
            f"{a['warm_reads_mb']:,.0f} → {b['warm_reads_mb']:,.0f} | "
            f"{a['warm_faults']:,.0f} → {b['warm_faults']:,.0f} | "
            f"{a['max_swap_mib']:,.0f} → {b['max_swap_mib']:,.0f} |"
        )
    return "\n".join(lines)


def _trace_row_metrics(row: dict, arm: str) -> dict:
    cupti = row["probe"]["cupti"]
    routed_layers = max(1, 40 - row.get("static", 0))
    pre_router = cupti.get("pre_router") or {}
    count = pre_router.get("count") or 0
    steps = max(1, count // routed_layers) if count else 64

    q8_calls = 0
    q8_ns = 0
    kernels = cupti.get("top_kernels", ())
    for k in kernels:
        if "quantize_q8_1" in k.get("name", ""):
            q8_calls += k.get("calls", 0)
            q8_ns += k.get("ns", 0)

    h2d = cupti.get("h2d") or {}
    kernel = cupti.get("kernel") or {}
    # Older traces save only the busiest kernels; absence there doesn't imply zero launches.
    q8_known = q8_calls > 0 or sum(k["calls"] for k in kernels) == kernel.get("count")
    return {
        "session": row.get("session", "-"),
        "arm": arm,
        "placement": f"{row.get('static', 0)}+{row.get('cache_mib', 0)}",
        "backend": (row.get("backend_sha256") or "-")[:8],
        "steps": steps,
        "launches": kernel.get("count", 0) / steps,
        "q8_calls": q8_calls / steps if q8_known else None,
        "q8_ms": q8_ns / 1e6 / steps if q8_known else None,
        "kernel_ms": kernel.get("ns", 0) / 1e6 / steps,
        "h2d_ms": h2d.get("ns", 0) / 1e6 / steps,
        "h2d_mb": h2d.get("bytes", 0) / 1e6 / steps,
        "kernel_h2d_ns": cupti.get("kernel_h2d_ns", 0),
        "busy_ms": cupti.get("busy_ns", 0) / 1e6 / steps,
        "pre_router_ms": pre_router.get("ns", 0) / 1e6 / steps,
    }


def summarize_trace(rows: list[dict], arm_a: str | None = None, arm_b: str | None = None) -> dict:
    arms, legend = assign_arms(rows, "trace", arm_a=arm_a, arm_b=arm_b)
    metrics = [_trace_row_metrics(row, arm) for row, arm in zip(rows, arms)]
    return {"schema": "trace", "legend": legend, "rows": metrics}


def _fmt_overlap(ns: int) -> str:
    if ns == 0:
        return "0 ns"
    return f"{ns:,} ns ({ns / 1000.0:.1f} µs)"


def format_trace_md(rows: list[dict], title: str | None = None, arm_a: str | None = None, arm_b: str | None = None) -> str:
    data = summarize_trace(rows, arm_a=arm_a, arm_b=arm_b)
    lines = []
    if title:
        lines.append(f"### {title}")
    if data["legend"]:
        pairs = ", ".join(f"{k}=`{v}`" for k, v in sorted(data["legend"].items()))
        lines.append(f"Arms: {pairs}")
    lines.append("")
    lines.append(
        "| Session (arm) | Placement | Launches/step | `quantize_q8_1` (ms) | Kernel union ms | "
        "H2D ms (MB) | `kernel_h2d_ns` | GPU busy ms | Pre-router wait ms |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in data["rows"]:
        q8 = "unlisted" if m["q8_calls"] is None else f"{m['q8_calls']:.0f} ({m['q8_ms']:.3f})"
        lines.append(
            f"| {m['session']} ({m['arm']}) | {m['placement']} | {m['launches']:,.0f} | "
            f"{q8} | {m['kernel_ms']:.3f} | "
            f"{m['h2d_ms']:.3f} ({m['h2d_mb']:.2f}) | {_fmt_overlap(m['kernel_h2d_ns'])} | "
            f"{m['busy_ms']:.3f} | {m['pre_router_ms']:.3f} |"
        )
    return "\n".join(lines)


def _repo_row_metrics(row: dict, arm: str) -> dict:
    turns = row["turns"]
    code_idx = turns.index("code") if "code" in turns else len(turns) - 1
    pred_n = row["predicted_n"][code_idx] - 1
    pred_ms = row["predicted_ms"][code_idx]
    reads = row.get("read_bytes")
    faults = row.get("major_faults_delta")
    swap = row.get("swap_kib")
    return {
        "session": row.get("session", "-"),
        "seed": row.get("seed"),
        "arm": arm,
        "pred_n_adj": pred_n,
        "pred_ms": pred_ms,
        "coding_tps": 1000.0 * pred_n / pred_ms if pred_ms > 0 else 0.0,
        "import_prefill_s": row["prompt_ms"][0] / 1000.0,
        "total_s": sum(row["elapsed_ms"]) / 1000.0,
        "coding_reads_mb": reads[code_idx] / 1e6 if reads is not None else None,
        "coding_faults": faults[code_idx] if faults is not None else None,
        "max_swap_mib": max(swap) / 1024.0 if swap else None,
    }


def _aggregate_repo(group: list[dict]) -> dict:
    n = len(group)
    pred_n = sum(m["pred_n_adj"] for m in group)
    pred_ms = sum(m["pred_ms"] for m in group)
    reads = [m["coding_reads_mb"] for m in group if m["coding_reads_mb"] is not None]
    faults = [m["coding_faults"] for m in group if m["coding_faults"] is not None]
    swaps = [m["max_swap_mib"] for m in group if m["max_swap_mib"] is not None]
    return {
        "coding_tps": 1000.0 * pred_n / pred_ms if pred_ms > 0 else 0.0,
        "import_prefill_s": sum(m["import_prefill_s"] for m in group) / n,
        "total_s": sum(m["total_s"] for m in group) / n,
        "coding_reads_mb": sum(reads) / len(reads) if reads else None,
        "coding_faults": sum(faults) / len(faults) if faults else None,
        "max_swap_mib": max(swaps) if swaps else None,
    }


def summarize_repo(rows: list[dict], arm_a: str | None = None, arm_b: str | None = None) -> dict:
    arms, legend = assign_arms(rows, "repo", arm_a=arm_a, arm_b=arm_b)
    metrics = [_repo_row_metrics(row, arm) for row, arm in zip(rows, arms)]

    by_seed: dict[int, list[dict]] = {}
    for m in metrics:
        by_seed.setdefault(m["seed"], []).append(m)

    summary_rows = []
    for seed, group in by_seed.items():
        ga = [m for m in group if m["arm"] == "A"]
        gb = [m for m in group if m["arm"] == "B"]
        if not ga or not gb:
            continue
        order = "".join(m["arm"] for m in group)
        sa, sb = _aggregate_repo(ga), _aggregate_repo(gb)
        summary_rows.append({"label": f"{seed} {order}", "A": sa, "B": sb, "delta_pct": _fmt_pct(sa["coding_tps"], sb["coding_tps"])})

    ga_all = [m for m in metrics if m["arm"] == "A"]
    gb_all = [m for m in metrics if m["arm"] == "B"]
    if ga_all and gb_all:
        sa, sb = _aggregate_repo(ga_all), _aggregate_repo(gb_all)
        summary_rows.append({"label": "Pooled", "A": sa, "B": sb, "delta_pct": _fmt_pct(sa["coding_tps"], sb["coding_tps"])})
    return {"schema": "repo", "legend": legend, "rows": summary_rows}


def _fmt_opt_pair(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "-"
    return f"{a:,.0f} → {b:,.0f}"


def format_repo_md(rows: list[dict], title: str | None = None, arm_a: str | None = None, arm_b: str | None = None) -> str:
    data = summarize_repo(rows, arm_a=arm_a, arm_b=arm_b)
    lines = []
    if title:
        lines.append(f"### {title}")
    if data["legend"]:
        pairs = ", ".join(f"{k}=`{v}`" for k, v in sorted(data["legend"].items()))
        lines.append(f"Arms: {pairs}")
    lines.append("")
    lines.append("| Seed / order | Coding tok/s A → B | Delta | Import prefill s | 7-req total s | Coding reads MB | Coding faults | Max swap MiB |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in data["rows"]:
        a, b = item["A"], item["B"]
        lines.append(
            f"| {item['label']} | {a['coding_tps']:.2f} → {b['coding_tps']:.2f} | {item['delta_pct']} | "
            f"{a['import_prefill_s']:.2f} → {b['import_prefill_s']:.2f} | "
            f"{a['total_s']:.2f} → {b['total_s']:.2f} | "
            f"{_fmt_opt_pair(a['coding_reads_mb'], b['coding_reads_mb'])} | "
            f"{_fmt_opt_pair(a['coding_faults'], b['coding_faults'])} | "
            f"{_fmt_opt_pair(a['max_swap_mib'], b['max_swap_mib'])} |"
        )
    return "\n".join(lines)


def format_file(path: Path, schema: str | None = None, arm_a: str | None = None, arm_b: str | None = None) -> str:
    rows = load_jsonl(path)
    kind = schema if schema and schema != "auto" else detect_schema(rows)
    title = path.name
    if kind == "short":
        return format_short_md(rows, title=title, arm_a=arm_a, arm_b=arm_b)
    if kind == "trace":
        return format_trace_md(rows, title=title, arm_a=arm_a, arm_b=arm_b)
    if kind == "repo":
        return format_repo_md(rows, title=title, arm_a=arm_a, arm_b=arm_b)
    raise ValueError(f"unsupported schema {kind!r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path, help="one or more results/*.jsonl files")
    p.add_argument("--schema", choices=("auto", "short", "trace", "repo"), default="auto")
    p.add_argument("--arm-a", help="backend_sha256 prefix for baseline arm A")
    p.add_argument("--arm-b", help="backend_sha256 prefix for candidate arm B")
    args = p.parse_args(argv)
    sections = [format_file(path, schema=args.schema, arm_a=args.arm_a, arm_b=args.arm_b) for path in args.files]
    print("\n\n".join(sections))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
