#!/usr/bin/env python3
"""Compare one CUDA plugin with HC dispatch enabled vs disabled on 50K imports; see docs/archive/decode.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

TS_PAT = r"(?:\d+\.\d{2}\.\d{3}\.\d{3}|\d+(?:\.\d+)?)"
TASK_START_RE = re.compile(
    rf"^(?P<ts>{TS_PAT})\s+I\s+slot\s+launch_slot_:\s+id\s+\d+\s+\|\s+task\s+(?P<task>\d+)\s+\|\s+processing task",
    re.M,
)
PROGRESS_RE = re.compile(
    rf"^(?P<ts>{TS_PAT})\s+I\s+slot\s+\S+:\s+id\s+\d+\s+\|\s+task\s+(?P<task>\d+)\s+\|\s+"
    r"prompt processing(?:\s+progress)?[,:]?\s+[^\n]*?(?:n_tokens|n_past)\s*=\s*(?P<pos>\d+)"
    r"(?:[^\n]*?\bt\s*=\s*(?P<elapsed>\d+(?:\.\d+)?)\s*s\b)?",
    re.M,
)
EVAL_RE = re.compile(
    rf"^{TS_PAT}\s+I\s+slot\s+\S+:\s+id\s+\d+\s+\|\s+task\s+(?P<task>\d+)\s+\|\s+"
    r"prompt eval time =\s+(?P<ms>\d+(?:\.\d+)?)\s+ms\s*/\s*(?P<tokens>\d+)\s+tokens",
    re.M,
)


def parse_timestamp(raw):
    parts = raw.split(".")
    if len(parts) == 4:
        m, s, ms, us = map(int, parts)
        return m * 60 + s + ms / 1e3 + us / 1e6
    return float(raw)
HC_STATS_RE = re.compile(
    r"^RAM_HC_STATS\s+disabled=(?P<disabled>[01])\s+post=(?P<post>\d+)\s+up=(?P<up>\d+)"
    r"\s+widths=(?P<widths>[^\s]*)\s*$",
    re.M,
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def build_order(pairs=None, order=None):
    if order is not None:
        if not order or set(order) - {"A", "B"}:
            raise ValueError("order must be a non-empty string of A and B")
        return order
    if pairs is None:
        return "ABBA"
    if pairs < 1:
        raise ValueError("pairs must be at least 1")
    blocks = "ABBABAAB" * ((2 * pairs + 7) // 8)
    return blocks[: 2 * pairs]


def parse_hc_stats(log):
    matches = list(HC_STATS_RE.finditer(log))
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"expected at most one RAM_HC_STATS line, found {len(matches)}")
    m = matches[0]
    raw_widths = m.group("widths")
    widths = {}
    if raw_widths and raw_widths != "none":
        for item in raw_widths.split(","):
            if not item:
                continue
            key, sep, value = item.partition(":")
            if not sep or not key or not value.isdigit():
                raise ValueError(f"malformed RAM_HC_STATS widths entry {item!r}")
            if key in widths:
                raise ValueError(f"duplicate RAM_HC_STATS width {key!r}")
            widths[key] = int(value)
    return {
        "disabled": bool(int(m.group("disabled"))),
        "post": int(m.group("post")),
        "up": int(m.group("up")),
        "widths": widths,
    }


def parse_import_progress(log, task=0):
    task_start = None
    for m in TASK_START_RE.finditer(log):
        if int(m.group("task")) == task:
            task_start = parse_timestamp(m.group("ts"))
            break
    markers = {}
    marker_elapsed = {}
    for m in PROGRESS_RE.finditer(log):
        if int(m.group("task")) != task:
            continue
        pos = int(m.group("pos"))
        if pos not in markers:
            markers[pos] = parse_timestamp(m.group("ts"))
            if m.group("elapsed") is not None:
                marker_elapsed[pos] = float(m.group("elapsed"))
    total_prefill_s = None
    prompt_n = None
    for m in EVAL_RE.finditer(log):
        if int(m.group("task")) == task:
            total_prefill_s = float(m.group("ms")) / 1000.0
            prompt_n = int(m.group("tokens"))
            break
    return {
        "task_start_log_s": task_start,
        "markers": markers,
        "marker_elapsed": marker_elapsed,
        "total_prefill_s": total_prefill_s,
        "prompt_n": prompt_n,
    }


def parse_session(path, arm=None):
    log = (path / "server.log").read_text()
    progress = parse_import_progress(log, task=0)
    hc_stats = parse_hc_stats(log)

    turns_path = path / "turns.jsonl"
    if not turns_path.exists():
        raise ValueError(f"{path}: missing turns.jsonl")
    lines = [line for line in turns_path.read_text().splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{path}: empty turns.jsonl")
    first = json.loads(lines[0])
    timings = first.get("timings", {})

    total_prefill_s = progress["total_prefill_s"]
    prompt_n = progress["prompt_n"]
    if timings:
        t_prefill_s = timings["prompt_ms"] / 1000.0
        t_prompt_n = timings["prompt_n"]
        if total_prefill_s is not None and abs(t_prefill_s - total_prefill_s) > 0.0051 / 1000.0:
            raise ValueError(f"{path}: prompt_ms mismatch between server.log and turns.jsonl")
        if prompt_n is not None and t_prompt_n != prompt_n:
            raise ValueError(f"{path}: prompt_n mismatch between server.log and turns.jsonl")
        total_prefill_s = t_prefill_s
        prompt_n = t_prompt_n

    backend_sha256 = None
    sha_path = path / "backend.sha256"
    if sha_path.exists():
        backend_sha256 = sha_path.read_text().strip()
        if not SHA256_RE.fullmatch(backend_sha256):
            raise ValueError(f"{path}: invalid backend.sha256")

    hc_disabled = hc_stats["disabled"] if hc_stats is not None else None
    if arm is not None:
        expected_disabled = arm == "B"
        if hc_stats is None:
            raise ValueError(f"{path}: missing RAM_HC_STATS in server.log")
        if hc_disabled != expected_disabled:
            raise ValueError(f"{path}: expected disabled={int(expected_disabled)}, got {int(hc_disabled)}")

    return {
        "session": path.name,
        "arm": arm,
        "hc_disabled": hc_disabled,
        "turn": first.get("turn"),
        "prompt_n": prompt_n,
        "task_start_log_s": progress["task_start_log_s"],
        "markers": progress["markers"],
        "marker_elapsed": progress["marker_elapsed"],
        "total_prefill_s": total_prefill_s,
        "reads_bytes": first.get("read_bytes"),
        "major_faults": first.get("major_faults"),
        "swap_kib": first.get("swap_kib"),
        "rss_kib": first.get("rss_kib"),
        "hc_stats": hc_stats,
        "backend_sha256": backend_sha256,
    }


def align_sessions(parsed):
    if not parsed:
        return []
    hashes = {r["backend_sha256"] for r in parsed if r["backend_sha256"] is not None}
    if len(hashes) > 1:
        raise ValueError(f"expected identical backend_sha256 across runs, found {sorted(hashes)}")

    marker_sets = [set(r["markers"]) for r in parsed]
    common = set.intersection(*marker_sets) if all(marker_sets) else set()
    common_pos = min(common) if common else None

    rows = []
    for r in parsed:
        markers = r["markers"]
        if common_pos is not None:
            pos = common_pos
        elif markers:
            pos = min(markers)
        else:
            pos = None
        if pos is not None:
            if pos in r["marker_elapsed"]:
                first_marker_s = r["marker_elapsed"][pos]
            else:
                marker_log_s = r["markers"][pos]
                task_start = r["task_start_log_s"]
                first_marker_s = marker_log_s - task_start if task_start is not None else marker_log_s
        else:
            first_marker_s = None
        total_prefill_s = r["total_prefill_s"]
        tail_prefill_s = (
            total_prefill_s - first_marker_s
            if total_prefill_s is not None and first_marker_s is not None
            else None
        )
        rows.append({
            "session": r["session"],
            "arm": r["arm"],
            "hc_disabled": r["hc_disabled"],
            "prompt_n": r["prompt_n"],
            "first_marker_pos": pos,
            "first_marker_s": round(first_marker_s, 6) if first_marker_s is not None else None,
            "total_prefill_s": round(total_prefill_s, 6) if total_prefill_s is not None else None,
            "tail_prefill_s": round(tail_prefill_s, 6) if tail_prefill_s is not None else None,
            "reads_bytes": r["reads_bytes"],
            "major_faults": r["major_faults"],
            "swap_kib": r["swap_kib"],
            "rss_kib": r["rss_kib"],
            "hc_stats": r["hc_stats"],
            "backend_sha256": r["backend_sha256"],
        })
    return rows


def discover_sessions(root):
    if (root / "server.log").exists() and (root / "turns.jsonl").exists():
        return [root]
    def sort_key(path):
        m = re.fullmatch(r"(.+)-(\d+)", path.name)
        return (m.group(1), int(m.group(2))) if m else (path.name, -1)
    children = [
        p for p in root.iterdir()
        if p.is_dir() and (p / "server.log").exists() and (p / "turns.jsonl").exists()
    ]
    children.sort(key=sort_key)
    if not children:
        raise ValueError(f"{root}: no saved sessions containing server.log and turns.jsonl")
    return children


def run_arm(path, plugin, arm, repo_code, seed, port, server, static, cache):
    env = dict(os.environ, GGML_BACKEND_PATH=str(plugin))
    if env.get("LD_PRELOAD") or "RAM_PROBE_LOGITS" in env or "RAM_CUPTI_API" in env:
        raise ValueError("clear diagnostic environment before running HC import diagnostics")
    env["RAM_DISABLE_HC"] = "1" if arm == "B" else "0"
    env["RAM_HC_STATS"] = "1"
    flag = "--repo-code" if repo_code else "--repo"
    cmd = [
        sys.executable, "-B", "engines/qwen4/bench/serve_agent.py", flag,
        "--seed", str(seed), "--port", str(port), "--server", server,
        str(path), "--agent",
        "--n-cpu-moe", str(40 - static), "--moe-cache-mib", str(cache),
    ]
    subprocess.run(cmd, env=env, stdout=sys.stderr, check=True)


def emit_jsonl(rows, stream=sys.stdout):
    for row in rows:
        print(json.dumps(row, separators=(",", ":")), file=stream)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("plugin", type=Path, nargs="?")
    p.add_argument("--audit", action="store_true", help="only parse and validate saved runs")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--repo", action="store_true", help="use pinned 50K repository import (default)")
    mode.add_argument("--repo-code", action="store_true", help="append coding task to repository import")
    sched = p.add_mutually_exclusive_group()
    sched.add_argument("--pairs", type=int, help="number of enabled/disabled pairs (default: 2 / ABBA)")
    sched.add_argument("--order", help="explicit arm sequence using A (HC on) and B (HC off)")
    p.add_argument("--static", type=int, default=0, help="fixed GPU layers (0-39)")
    p.add_argument("--cache-mib", type=int, default=3600, help="expert cache budget in MiB")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--server", default="build/server/bin/ram-server")
    args = p.parse_args()

    if args.audit:
        paths = discover_sessions(args.out)
        parsed = [parse_session(path) for path in paths]
        emit_jsonl(align_sessions(parsed))
        return

    if args.plugin is None:
        p.error("plugin path is required unless --audit is specified")
    if not 0 <= args.static < 40:
        p.error("use 0-39 fixed GPU layers")
    if args.cache_mib < 512:
        p.error("cache must be at least 512 MiB")

    order = build_order(args.pairs, args.order)
    plugin = args.plugin.resolve(strict=True)
    with plugin.open("rb") as f:
        expected_sha = hashlib.file_digest(f, "sha256").hexdigest()
    paths = [args.out / f"hc-{i}" for i in range(len(order))]
    if any(path.exists() for path in paths):
        p.error("use a fresh output directory or --audit")

    parsed = []
    for i, arm in enumerate(order):
        run_arm(paths[i], plugin, arm, args.repo_code, args.seed, args.port, args.server, args.static, args.cache_mib)
        row = parse_session(paths[i], arm=arm)
        if row["backend_sha256"] != expected_sha:
            raise ValueError(f"{paths[i]}: backend_sha256 mismatch")
        parsed.append(row)
    emit_jsonl(align_sessions(parsed))


if __name__ == "__main__":
    main()
