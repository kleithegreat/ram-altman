#!/usr/bin/env python3
"""Benchmark long-context multi-file decode with depth-spaced needle recall. See docs/roadmap.md."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools import chat_bench

DEFAULT_TARGET_TOKENS = 32768
DEFAULT_TOKENS = 256
DEFAULT_SEED = 42
DEFAULT_CHARS_PER_TOKEN = 3.8
DEFAULT_DEPTHS = (0.10, 0.50, 0.85)
MAX_SECTION_CHARS = 2048

SKIP_DIRS = {".git", "build", "results", "__pycache__", ".direnv"}
SKIP_SUFFIXES = {
    ".bin", ".gguf", ".jsonl", ".lock", ".png", ".jpg", ".jpeg", ".gif",
    ".webp", ".pdf", ".so", ".o", ".a", ".pyc", ".woff", ".woff2", ".zip",
}
NEEDLE_WORDS = (
    "VERDIGRIS", "COBALT", "SAFFRON", "MARIGOLD", "OBSIDIAN", "PERSIMMON",
    "LANTERN", "MARBLE", "ALDER", "BRAMBLE", "CINDER", "FJORD",
    "GARNET", "HARBOR", "INDIGO", "JASPER",
)
NEEDLE_LABELS = ("NORTH", "CENTER", "SOUTH")
RELEASE_RE = re.compile(
    r"^[\d.]+ I slot +release: id +\d+ \| task \d+ \| stop processing: n_tokens = \d+, truncated = (\d+)$",
    re.M,
)
PLAN_RE = re.compile(r"ctx=(\d+) K=(\w+) V=(\w+) static=(\w+) free=(\d+)")
BUDGET_RE = re.compile(r"expert cache=(\d+) MiB, projected total=(\d+) MiB")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CHAT_MARKER_RE = re.compile(r"<(\|im_start\||\|im_end\||/?think)>")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_needles(seed: int = DEFAULT_SEED, depths: tuple[float, float, float] = DEFAULT_DEPTHS) -> list[dict]:
    if len(depths) != 3 or not all(0.0 < d < 1.0 for d in depths) or list(depths) != sorted(depths):
        raise ValueError("depths must be three strictly ascending values in (0, 1)")
    rng = random.Random(seed)
    words = rng.sample(NEEDLE_WORDS, len(depths))
    return [
        {
            "id": f"needle-{i + 1}",
            "label": NEEDLE_LABELS[i],
            "target_depth": depth,
            "code": f"{words[i]}-{rng.randint(1000, 9999)}",
        }
        for i, depth in enumerate(depths)
    ]


def _is_candidate_path(rel_path: str) -> bool:
    p = Path(rel_path)
    if any(part in SKIP_DIRS for part in p.parts[:-1]):
        return False
    return p.suffix.lower() not in SKIP_SUFFIXES


def load_repo_files(repo_dir: Path | None = None) -> list[tuple[str, str]]:
    root = (repo_dir or Path.cwd()).resolve()
    rel_paths: list[str]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z"],
            stderr=subprocess.DEVNULL,
        )
        rel_paths = sorted(p for p in out.decode("utf-8", errors="ignore").split("\x00") if p)
    except (OSError, subprocess.CalledProcessError):
        rel_paths = sorted(
            str(p.relative_to(root))
            for p in root.rglob("*")
            if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(root).parts[:-1])
        )
    files: list[tuple[str, str]] = []
    for rel in rel_paths:
        if not _is_candidate_path(rel):
            continue
        path = root / rel
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if not raw or b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not text.strip():
            continue
        files.append((rel, text if text.endswith("\n") else text + "\n"))
    if not files:
        raise ValueError(f"{root}: no safe UTF-8 text files found")
    return files


def _slice_file(rel_path: str, text: str, max_chars: int = MAX_SECTION_CHARS) -> list[tuple[str, int, str]]:
    if len(text) <= max_chars:
        return [(rel_path, 1, text)]
    chunks: list[tuple[str, int, str]] = []
    buf: list[str] = []
    size = 0
    slice_idx = 1
    for line in text.splitlines(keepends=True):
        if buf and size + len(line) > max_chars:
            chunks.append((rel_path, slice_idx, "".join(buf)))
            buf.clear()
            size = 0
            slice_idx += 1
        buf.append(line)
        size += len(line)
    if buf:
        chunks.append((rel_path, slice_idx, "".join(buf)))
    return chunks


def _needle_block(needle: dict) -> str:
    return (
        f"\n# [ARCHIVE NOTE {needle['label']} | ID={needle['id']}] "
        f"Exact verification code: {needle['code']}\n\n"
    )


def build_prompt(
    files: list[tuple[str, str]],
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    seed: int = DEFAULT_SEED,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    depths: tuple[float, float, float] = DEFAULT_DEPTHS,
    quote_chat_markers: bool = False,
) -> dict:
    if target_tokens < 1:
        raise ValueError("target_tokens must be positive")
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive")
    if not files:
        raise ValueError("files must be non-empty")

    needles = make_needles(seed=seed, depths=depths)
    header = (
        "You are auditing a multi-file repository snapshot composed of numbered file sections.\n"
        "Three ARCHIVE NOTE verification codes appear at different depths inside the snapshot.\n"
        "Read the snapshot carefully and follow the final instructions.\n\n"
    )
    footer = (
        "\n=== FINAL INSTRUCTIONS ===\n"
        "1. First, list all three exact ARCHIVE NOTE verification codes in order using this format:\n"
        "NORTH: <code>\n"
        "CENTER: <code>\n"
        "SOUTH: <code>\n"
        "2. Then write a detailed, structured technical summary covering the repository architecture, "
        "module responsibilities, build and verification flow, and notable engineering tradeoffs "
        "observed across the file sections above.\n"
    )
    target_total_chars = int(round(target_tokens * chars_per_token))
    overhead = len(header) + len(footer) + sum(len(_needle_block(n)) for n in needles)
    target_body_chars = max(256, target_total_chars - overhead)

    slices = [chunk for rel, text in files for chunk in _slice_file(rel, text)]
    body_blocks: list[str] = []
    body_len = 0
    pass_idx = 1
    while body_len < target_body_chars:
        progressed = False
        for rel, slice_no, chunk in slices:
            section_idx = len(body_blocks) + 1
            marker = f"=== SECTION {section_idx:04d} | PASS {pass_idx:02d} | FILE {rel} | SLICE {slice_no:02d} ===\n"
            remaining = target_body_chars - body_len
            if remaining <= len(marker):
                break
            piece = marker + chunk
            if len(piece) > remaining and body_blocks:
                # Keep whole lines when trimming the final section to hit target length cleanly.
                cut = piece.rfind("\n", 0, remaining)
                piece = piece[: cut + 1] if cut > len(marker) else marker + "\n"
            body_blocks.append(piece)
            body_len += len(piece)
            progressed = True
            if body_len >= target_body_chars:
                break
        if not progressed:
            break
        pass_idx += 1

    # Compute section boundaries and insert each needle at the boundary nearest its target depth.
    boundaries = [0]
    for block in body_blocks:
        boundaries.append(boundaries[-1] + len(block))
    # Older reports in a repository snapshot can already quote this seed's codes.
    existing = "".join(body_blocks).upper()
    for needle in needles:
        word, number = needle["code"].split("-")
        for offset in range(9000):
            code = f"{word}-{1000 + (int(number) - 1000 + offset) % 9000}"
            if code not in existing:
                needle["code"] = code
                break
        else:
            raise ValueError(f"no unused verification code for {word}")
    total_body = boundaries[-1]
    insert_at: dict[int, list[dict]] = {}
    prev_idx = 0
    for needle in needles:
        goal = needle["target_depth"] * total_body
        best_idx = min(range(prev_idx, len(boundaries)), key=lambda i: abs(boundaries[i] - goal))
        insert_at.setdefault(best_idx, []).append(needle)
        prev_idx = min(best_idx + 1, len(boundaries) - 1)

    parts = [header]
    cursor = len(header)
    placed: list[dict] = []
    for idx in range(len(body_blocks) + 1):
        for needle in insert_at.get(idx, ()):
            note = _needle_block(needle)
            placed.append({**needle, "char_offset": cursor, "body_offset": cursor - len(header)})
            parts.append(note)
            cursor += len(note)
        if idx < len(body_blocks):
            parts.append(body_blocks[idx])
            cursor += len(body_blocks[idx])
    parts.append(footer)
    prompt = "".join(parts)
    quoted = 0
    if quote_chat_markers:
        prompt, quoted = CHAT_MARKER_RE.subn(r"[\1]", prompt)
    total_len = len(prompt)
    for item in placed:
        item["depth_frac"] = round(item["char_offset"] / total_len, 4)

    return {
        "prompt": prompt,
        "quoted_markers": quoted,
        "needles": placed,
        "target_tokens": target_tokens,
        "estimated_tokens": int(round(total_len / chars_per_token)),
        "char_len": total_len,
        "chars_per_token": chars_per_token,
        "source_files": len(files),
        "passes": pass_idx - 1,
        "sections": len(body_blocks),
        "prompt_sha256": digest(prompt.encode("utf-8")),
    }


def _find_code(text: str, code: str) -> int | None:
    pattern = rf"(?<![A-Z0-9-]){re.escape(code)}(?![A-Z0-9-])"
    match = re.search(pattern, text, re.ASCII | re.IGNORECASE)
    return match.start() if match else None


def check_recall(content: str, needles: list[dict], reasoning: str = "") -> dict:
    expected = [n["code"] for n in needles]
    positions = [_find_code(content, code) for code in expected]
    found = [pos is not None for pos in positions]
    reasoning_found = [_find_code(reasoning, code) is not None for code in expected] if reasoning else [False] * len(expected)
    all_found = all(found)
    in_order = all_found and positions == sorted(positions)
    labeled = in_order and all(
        content.startswith(n["code"], pos)
        and re.search(rf"\b{re.escape(n['label'])}[*_` \t]*:[*_` \t]*\Z", content[:pos])
        for n, pos in zip(needles, positions)
    )
    return {
        "passed": in_order,
        "labeled": labeled,
        "all_found": all_found,
        "in_order": in_order,
        "count": sum(found),
        "total": len(expected),
        "expected": expected,
        "found": found,
        "positions": positions,
        "reasoning_found": reasoning_found,
    }


def committed_tps(timings: dict) -> float | None:
    pred_n = timings.get("predicted_n")
    pred_ms = timings.get("predicted_ms")
    if isinstance(pred_n, int) and pred_n >= 2 and isinstance(pred_ms, (int, float)) and pred_ms > 0:
        return round(1000.0 * (pred_n - 1) / pred_ms, 4)
    return None


def sample_clock(log: str, predicted_n: int) -> dict:
    draws = re.findall(r"^probe: draw (\d+) (\d+)$", log, re.M)
    if len(draws) != predicted_n or predicted_n < 2:
        raise ValueError("incomplete sampler clock")
    ids, stamps = zip(*((int(token), int(stamp)) for token, stamp in draws))
    gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
    if min(gaps) <= 0:
        raise ValueError("nonmonotone sampler clock")
    stats = chat_bench.stats(gaps)
    return dict(tokens_sha256=digest(json.dumps(ids).encode()), gaps=len(gaps),
                elapsed_ms=(stamps[-1] - stamps[0]) / 1e6,
                **{f"{p}_ms": stats[p] for p in ("p50", "p95", "p99")})


def _validate_delta(before: dict, after: dict) -> dict[str, int]:
    for key in ("pid", "start_ticks", "read_bytes", "major_faults"):
        for snap in (before, after):
            if type(snap.get(key)) is not int:
                raise ValueError(f"{key} missing or not an int")
    for key in ("pid", "start_ticks"):
        if before[key] != after[key]:
            raise ValueError(f"{key} changed: {before[key]} -> {after[key]}")
    out = {}
    for key in ("read_bytes", "major_faults"):
        diff = after[key] - before[key]
        if diff < 0:
            raise ValueError(f"{key} went backwards: {before[key]} -> {after[key]}")
        out[key] = diff
    return out


def _free_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        )
        return int(out.strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _validate_server_log(log: str, check) -> dict:
    info: dict = {}
    releases = RELEASE_RE.findall(log)
    if releases:
        check(releases == ["0"], "truncation")
        info["truncated"] = False
    if plan := PLAN_RE.search(log):
        ctx, k, v, layers, free = plan.groups()
        info.update(ctx=int(ctx), k=k, v=v, static=int(layers) if layers.isdigit() else layers, plan_free_mib=int(free))
    if budget := BUDGET_RE.search(log):
        info.update(cache_mib=int(budget[1]), projected_mib=int(budget[2]))
    if batch := re.search(r"ram: batch=(\d+) ubatch=(\d+)", log):
        info.update(batch=int(batch[1]), ubatch=int(batch[2]))
    if "probe: " in log:
        info["instrumented"] = True
    return info


def build_summary(session_name: str, meta: dict, raw: dict, log_text: str | None = None, backend_sha: str | None = None) -> dict:
    def check(ok: bool, field: str) -> None:
        if not ok:
            raise ValueError(f"{session_name}: inconsistent {field}")

    req = raw["request"]
    run = raw["response"]
    timings = run["server_timings"]
    usage = run["usage"]
    client = run["client"]
    check(isinstance(timings, dict) and isinstance(usage, dict) and isinstance(client, dict), "response sections")
    check(timings["predicted_n"] == usage["completion_tokens"], "predicted_n vs completion_tokens")
    check(timings["prompt_n"] + timings["cache_n"] == usage["prompt_tokens"], "prompt_n + cache_n vs prompt_tokens")
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    check(timings["cache_n"] == cached, "cache_n vs cached_tokens")
    check(req["messages"][0]["role"] == "user", "user message")
    prompt = req["messages"][0]["content"]
    prompt_sha = digest(prompt.encode("utf-8"))
    check(prompt_sha == meta["prompt_sha256"], "prompt_sha256")
    req_body = json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    content = run.get("content", "")
    reasoning = run.get("reasoning", "")
    text_sha = digest(json.dumps([reasoning, content]).encode("utf-8"))
    gaps = client.get("output_gap_ms") or {}
    for pct in ("p50", "p95", "p99"):
        val = gaps.get(pct)
        check(val is None or val >= 0, f"{pct} gap")

    check(tuple(n["label"] for n in meta["needles"]) == NEEDLE_LABELS, "needle labels")
    recall = check_recall(content, meta["needles"], reasoning=reasoning)
    source = prompt.upper()
    recall["unique_in_prompt"] = all(source.count(code) == 1 for code in recall["expected"])
    recall["passed"] = recall["passed"] and recall["unique_in_prompt"]
    if recall["passed"] and recall["labeled"] and "trace" in run:
        end = recall["positions"][-1] + len(recall["expected"][-1])
        visible = 0
        for event in run["trace"]:
            visible += event.get("content_chars", 0)
            if visible >= end and "labeled_recall_ms" not in recall:
                recall["labeled_recall_ms"] = event["at_ms"]
        check(visible == len(content), "visible trace length")
    props = meta.get("props", {})
    params = props.get("default_generation_settings", {}).get("params", {})
    summary = {
        "schema": "long_decode",
        "session": session_name,
        "seed": meta["seed"],
        "model": req.get("model"),
        "target_tokens": meta["target_tokens"],
        "chars_per_token": meta.get("chars_per_token"),
        "build": props.get("build_info"),
        "settings": {k: req.get(k) for k in ("reasoning_effort", "temperature", "top_k", "top_p", "min_p")},
        "max_tokens": req.get("max_tokens"),
        "prompt_sha256": prompt_sha,
        "request_sha256": digest(req_body),
        "text_sha256": text_sha,
        "finish": run.get("finish_reason"),
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "prompt_n": timings["prompt_n"],
        "cache_n": timings["cache_n"],
        "prompt_ms": timings["prompt_ms"],
        "predicted_n": timings["predicted_n"],
        "predicted_ms": timings["predicted_ms"],
        "committed_tps": committed_tps(timings),
        "first_output_ms": client.get("first_output_ms"),
        "first_content_ms": client.get("first_content_ms"),
        "elapsed_ms": client.get("elapsed_ms"),
        "p50_gap_ms": gaps.get("p50"),
        "p95_gap_ms": gaps.get("p95"),
        "p99_gap_ms": gaps.get("p99"),
        "recall": recall,
        "free_mib": raw.get("free_mib"),
    }
    summary["settings"]["speculative"] = params.get("speculative.types")
    if meta.get("quoted_markers"):
        summary["quoted_markers"] = meta["quoted_markers"]
    if template := props.get("chat_template"):
        summary["template_sha256"] = digest(template.encode())
    revision = Path(props.get("model_path") or "").parent.name
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        summary["revision"] = revision
    if "before" in raw and "after" in raw and raw["before"] is not None and raw["after"] is not None:
        io_delta = _validate_delta(raw["before"], raw["after"])
        after = raw["after"]
        summary.update(
            read_bytes=io_delta["read_bytes"],
            major_faults=io_delta["major_faults"],
            rss_kib=after.get("rss_kib"),
            swap_kib=after.get("swap_kib"),
            max_swap_kib=max(raw["before"].get("swap_kib", 0), after.get("swap_kib", 0)),
            available_kib=after.get("available_kib"),
        )
    if backend_sha is not None:
        check(bool(SHA256_RE.fullmatch(backend_sha)), "backend_sha256")
        summary["backend_sha256"] = backend_sha
    if "host" in raw:
        host = raw["host"]
        split = host["first_output"]
        summary["host"] = {
            "residency": host["residency"],
            "to_first_output": _validate_delta(raw["before"], split),
            "after_first_output": _validate_delta(split, raw["after"]),
            "snapshot_ms": host["snapshot_ms"],
            "ready_s": meta["ready_s"],
            "startup_read_bytes": raw["before"]["read_bytes"],
            "startup_major_faults": raw["before"]["major_faults"],
        }
    if meta.get("sample_clock"):
        check(log_text and "probe: draw " in log_text, "missing sampler clock")
    if log_text is not None:
        summary.update(_validate_server_log(log_text, check))
        if "host" in raw or meta.get("sample_clock"):
            shutdown = re.findall(r"^ram: demand=1 layers=\d+ uploads=(\d+) bytes hints=(\d+)$", log_text, re.M)
            check(len(shutdown) == 1, "upload counters")
            summary["uploads_bytes"], summary["hint_calls"] = map(int, shutdown[0])
            cmd = meta.get("command") or []
            if "--n-cpu-moe" in cmd:
                check(summary.get("static") == "manual" and cmd.count("--n-cpu-moe") == 1, "placement")
                summary["static"] = 40 - int(cmd[cmd.index("--n-cpu-moe") + 1])
                check(0 <= summary["static"] <= 40, "static layers")
        if "probe: draw " in log_text:
            check(summary["settings"]["speculative"] == "none", "sampler clock requires plain decoding")
            summary["sample_clock"] = sample_clock(log_text, timings["predicted_n"])
    return summary


def audit_session(path: Path) -> dict:
    meta = json.loads((path / "meta.json").read_bytes())
    raw = json.loads((path / "request.json").read_bytes())
    log_path = path / "server.log"
    log_text = log_path.read_text() if log_path.exists() else None
    sha_path = path / "backend.sha256"
    backend_sha = sha_path.read_text().strip() if sha_path.exists() else None
    row = build_summary(path.name, meta, raw, log_text=log_text, backend_sha=backend_sha)
    summary_path = path / "summary.jsonl"
    if summary_path.exists():
        lines = [line for line in summary_path.read_text().splitlines() if line.strip()]
        if len(lines) != 1:
            raise ValueError(f"{path}: expected one line in summary.jsonl")
        saved = json.loads(lines[0])
        for key in ("prompt_sha256", "request_sha256", "text_sha256", "prompt_n", "predicted_n"):
            if saved.get(key) != row.get(key):
                raise ValueError(f"{path}: summary.jsonl mismatch on {key}")
    return row


def audit_path(target: Path) -> list[dict]:
    if target.is_file():
        rows = []
        for idx, line in enumerate(target.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("schema") != "long_decode":
                raise ValueError(f"{target}:{idx}: unexpected schema {row.get('schema')!r}")
            for key in ("prompt_sha256", "prompt_n", "predicted_n", "recall"):
                if key not in row:
                    raise ValueError(f"{target}:{idx}: missing {key}")
            rows.append(row)
        return rows
    if (target / "meta.json").exists() and (target / "request.json").exists():
        return [audit_session(target)]
    children = sorted(
        p for p in target.iterdir()
        if p.is_dir() and (p / "meta.json").exists() and (p / "request.json").exists()
    )
    if not children:
        raise ValueError(f"{target}: no saved long_decode sessions found")
    return [audit_session(p) for p in children]


def emit_jsonl(rows: list[dict], stream=sys.stdout) -> None:
    for row in rows:
        print(json.dumps(row, separators=(",", ":")), file=stream)


@contextmanager
def launch_server(args):
    root = f"http://127.0.0.1:{args.port}"
    options = list(args.options)
    if options and options[0] == "--":
        options = options[1:]
    cmd = [args.server, *options, "--port", str(args.port)]
    started = time.perf_counter()
    with (args.out / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = threading.Event()
        listening = False

        def drain() -> None:
            nonlocal listening
            try:
                for line in proc.stdout:
                    log.write(line)
                    if line.rstrip().endswith("listening on " + root):
                        listening = True
                        ready.set()
            finally:
                ready.set()

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            if not ready.wait(120) or not listening or proc.poll() is not None:
                raise RuntimeError(f"server failed to start; see {args.out}/server.log")
            with urllib.request.urlopen(root + "/props", timeout=10) as f:
                props = json.load(f)
            ready_s = time.perf_counter() - started
            if plugin := os.getenv("GGML_BACKEND_PATH"):
                mapped = Path(f"/proc/{proc.pid}/maps").read_text().splitlines()
                target = Path(plugin).resolve(strict=True)
                if not any(line.endswith(" " + str(target)) for line in mapped):
                    raise ValueError(f"server did not load requested backend {target}")
                (args.out / "backend.sha256").write_text(digest(target.read_bytes()) + "\n")
            yield root, proc.pid, props, cmd, ready_s
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join()
            proc.stdout.close()
        if proc.returncode:
            raise RuntimeError(f"server exited with {proc.returncode}")


def _fetch_props(root: str) -> dict:
    with urllib.request.urlopen(root.rstrip("/") + "/props", timeout=10) as f:
        return json.load(f)


def _execute_request(args, root: str, pid: int | None, props: dict, cmd: list[str] | None, ready_s: float | None, built: dict,
                     host=None) -> dict:
    from bench.serve_memory import snapshot

    ctx = props.get("default_generation_settings", {}).get("n_ctx")
    if isinstance(ctx, int) and args.target_tokens + args.tokens > ctx:
        raise ValueError(f"target_tokens ({args.target_tokens}) + tokens ({args.tokens}) exceeds n_ctx ({ctx})")

    args.chat = False
    args.base_url = root.rstrip("/") + "/v1"
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": built["prompt"]}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [],
        "reasoning_effort": "high",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "seed": args.seed,
        "max_tokens": args.tokens,
    }
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    initial = snapshot(pid) if pid is not None else None
    meta = {
        "props": props,
        "command": cmd,
        "ready_s": ready_s,
        "seed": args.seed,
        "target_tokens": built["target_tokens"],
        "estimated_tokens": built["estimated_tokens"],
        "char_len": built["char_len"],
        "chars_per_token": built["chars_per_token"],
        "source_files": built["source_files"],
        "passes": built["passes"],
        "sections": built["sections"],
        "needles": built["needles"],
        "prompt_sha256": built["prompt_sha256"],
        "quoted_markers": built["quoted_markers"],
        "readahead": os.getenv("RAM_READAHEAD", "auto"),
        "staging_mib": int(os.getenv("RAM_STAGING_MIB", 0)),
        "cache_max_batch": int(os.getenv("RAM_CACHE_MAX_BATCH", 32)),
        "async_moe": os.getenv("RAM_ASYNC_MOE", "0"),
        "sample_clock": bool(os.getenv("RAM_PROBE_SAMPLE_CLOCK")),
        "initial": initial,
        "free_mib": _free_mib(),
    }
    if os.getenv("GGML_OP_OFFLOAD_MIN_BATCH"):
        meta["offload_min_batch"] = int(os.environ["GGML_OP_OFFLOAD_MIN_BATCH"])
    (args.out / "meta.json").write_text(json.dumps(meta))

    def split():
        start = time.perf_counter_ns()
        host["first_output"] = snapshot(pid)
        host["snapshot_ms"] = (time.perf_counter_ns() - start) / 1e6

    before = snapshot(pid) if pid is not None else None
    run = chat_bench.fetch(args, body, {"Content-Type": "application/json", "Accept": "text/event-stream"},
                           on_first_output=split if host is not None else None)
    after = snapshot(pid) if pid is not None else None
    raw = {"request": payload, "response": run, "before": before, "after": after, "free_mib": _free_mib()}
    if host is not None:
        raw["host"] = host
    return meta, raw


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, help="re-validate saved artifact directory or JSONL offline")
    p.add_argument("--out", type=Path, help="output directory for a live run")
    p.add_argument("--root", help="running server root URL, e.g. http://127.0.0.1:18080")
    p.add_argument("--pid", type=int, help="PID of running server when using --root for /proc stats")
    p.add_argument("--host-layout", type=Path, help="qwen --inspect JSON for Linux residency and first-output I/O split; set MODEL and PLE")
    p.add_argument("--server", default="build/server/bin/ram-server")
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--model", default="qwen4")
    p.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p.add_argument("--tokens", type=int, default=DEFAULT_TOKENS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--repo-dir", type=Path, help="repository root used to build prompt (default: cwd)")
    p.add_argument("--quote-chat-markers", action="store_true",
                   help="replace literal Qwen chat and thinking tag brackets in the snapshot with square brackets")
    p.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("options", nargs=argparse.REMAINDER, help="extra server flags after --")
    args = p.parse_args(argv)
    if args.audit is None:
        if args.host_layout and (args.root or not os.getenv("MODEL") or not os.getenv("PLE")):
            p.error("--host-layout requires a fresh server with MODEL and PLE set")
        if os.getenv("RAM_PROBE_SAMPLE_CLOCK") and (args.root or os.getenv("RAM_PROBE_LOGITS") or args.tokens < 2):
            p.error("sampler clock requires a fresh server, no logit capture and at least two tokens")
        if args.out is None:
            p.error("--out is required unless --audit is specified")
        if args.target_tokens < 1 or args.tokens < 1:
            p.error("--target-tokens and --tokens must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.audit is not None:
        emit_jsonl(audit_path(args.audit), stream=sys.stdout)
        return 0
    files = load_repo_files(args.repo_dir)
    built = build_prompt(files, target_tokens=args.target_tokens, seed=args.seed, chars_per_token=args.chars_per_token,
                         quote_chat_markers=args.quote_chat_markers)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.root:
        props = _fetch_props(args.root)
        meta, raw = _execute_request(args, args.root, args.pid, props, None, None, built)
        log_text = None
        backend_sha = None
    else:
        host = None
        if args.host_layout:
            from bench.residency import residency
            layout = json.loads(args.host_layout.read_bytes())
            def measure():
                return residency(layout, os.environ["MODEL"], os.environ["PLE"])
            host = {"residency": {"before_launch": measure()}}
        with launch_server(args) as (root, pid, props, cmd, ready_s):
            if host is not None:
                if not Path(props["model_path"]).samefile(os.environ["MODEL"]):
                    raise ValueError("server model differs from MODEL")
                host["residency"]["before_request"] = measure()
            meta, raw = _execute_request(args, root, pid, props, cmd, ready_s, built, host)
            if host is not None:
                host["residency"]["after_request"] = measure()
        log_path = args.out / "server.log"
        log_text = log_path.read_text() if log_path.exists() else None
        sha_path = args.out / "backend.sha256"
        backend_sha = sha_path.read_text().strip() if sha_path.exists() else None
    (args.out / "request.json").write_text(json.dumps(raw))
    summary = build_summary(args.out.name, meta, raw, log_text=log_text, backend_sha=backend_sha)
    (args.out / "summary.jsonl").write_text(json.dumps(summary, separators=(",", ":")) + "\n")
    emit_jsonl([summary], stream=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
