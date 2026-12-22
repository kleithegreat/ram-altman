"""Shared stdlib helpers for local multi-model HTTP server benchmarks."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import time
import urllib.error
import urllib.request

from bench import residency as _residency

GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"truncated GGUF: expected {n} bytes, got {len(buf)}")
    return buf


def _read_kv_value(f, vtype: int, keep: bool):
    fixed = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if vtype in fixed:
        fmt = fixed[vtype]
        val = struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
        return val if keep else None
    if vtype == 8:
        n = struct.unpack("<Q", _read_exact(f, 8))[0]
        if keep and n <= 4096:
            return _read_exact(f, n).decode("utf-8", "replace")
        f.seek(n, os.SEEK_CUR)
        return None
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if et in fixed:
            f.seek(cnt * struct.calcsize(fixed[et]), os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _read_kv_value(f, et, False)
        return None
    raise ValueError(f"unknown GGUF value type {vtype}")


def gguf_tensor_layout(paths: list[Path] | list[str]) -> dict:
    """Read GGUF headers directly into a layout dict compatible with bench/residency.py."""
    shards = []
    meta = {}
    for raw in paths:
        path = Path(raw)
        file_bytes = path.stat().st_size
        tensors = {}
        with path.open("rb") as f:
            magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", _read_exact(f, 24))
            if magic != b"GGUF":
                raise ValueError(f"not a GGUF file: {path}")
            align = 32
            for _ in range(n_kv):
                kl = struct.unpack("<Q", _read_exact(f, 8))[0]
                key = _read_exact(f, kl).decode("utf-8", "replace")
                vt = struct.unpack("<I", _read_exact(f, 4))[0]
                keep = (not key.startswith("tokenizer.")) and vt != 9
                val = _read_kv_value(f, vt, keep)
                if keep and val is not None:
                    meta[key] = val
                if key == "general.alignment" and isinstance(val, int) and val > 0:
                    align = val
            entries = []
            for _ in range(n_tensors):
                nl = struct.unpack("<Q", _read_exact(f, 8))[0]
                name = _read_exact(f, nl).decode("utf-8", "replace")
                nd = struct.unpack("<I", _read_exact(f, 4))[0]
                dims = struct.unpack(f"<{nd}Q", _read_exact(f, 8 * nd))
                ttype, rel_off = struct.unpack("<IQ", _read_exact(f, 12))
                entries.append((name, dims, ttype, rel_off))
            pos = f.tell()
            data_start = ((pos + align - 1) // align) * align
            for name, dims, ttype, rel_off in entries:
                tname, blck, tsz = GGML_TYPES.get(ttype, (f"T{ttype}", 1, 1))
                ne = 1
                for d in dims:
                    ne *= d
                if ne % blck != 0:
                    raise ValueError(f"tensor {name} elements {ne} not divisible by block {blck}")
                nbytes = (ne // blck) * tsz
                tensors[name] = {
                    "type": tname,
                    "type_id": ttype,
                    "dims": list(dims),
                    "offset": data_start + rel_off,
                    "bytes": nbytes,
                }
        shards.append({"file": path.name, "path": str(path), "bytes": file_bytes, "data_start": data_start, "tensors": tensors})
    return {"meta": meta, "shards": shards}


def expert_residency(paths: list[Path], layout: dict) -> dict:
    """Measure mincore residency across routed expert tensors for any GGUF layout."""
    expert_bytes = expert_cached = total_bytes = total_cached = 0
    for path, shard in zip(paths, layout["shards"]):
        vec = _residency.cache_vector(path, shard)
        total_bytes += shard["bytes"]
        total_cached += _residency.cached_bytes(vec, 0, shard["bytes"])
        for name, info in shard["tensors"].items():
            if "_exps." in name:
                expert_bytes += info["bytes"]
                expert_cached += _residency.cached_bytes(vec, info["offset"], info["bytes"])
    return {
        "expert_bytes": expert_bytes,
        "expert_cached": expert_cached,
        "total_bytes": total_bytes,
        "total_cached": total_cached,
    }


def proc_io_mem(pid: int) -> dict:
    """Snapshot read_bytes, major faults, VmHWM/VmRSS/VmSwap (KiB) for a live Linux PID."""
    out = {"read_bytes": None, "majflt": None, "vm_hwm_kib": None, "vm_rss_kib": None, "vm_swap_kib": None}
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                out["read_bytes"] = int(line.split()[1])
    except OSError:
        pass
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text()
        after = stat_txt.rsplit(")", 1)[1].split()
        out["majflt"] = int(after[9])
    except (OSError, IndexError, ValueError):
        pass
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            for key, field in (("VmHWM:", "vm_hwm_kib"), ("VmRSS:", "vm_rss_kib"), ("VmSwap:", "vm_swap_kib")):
                if line.startswith(key):
                    out[field] = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return out


def wait_health(base_url: str, proc=None, timeout_s: float = 300.0) -> float:
    """Poll /health until HTTP 200 or timeout; return elapsed startup seconds."""
    url = base_url.rstrip("/") + "/health"
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return time.monotonic() - t0
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.1)
    raise TimeoutError(f"server did not become healthy at {url} within {timeout_s}s")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def stream_chat(base_url: str, payload: dict, timeout_s: float = 3600.0) -> dict:
    """POST /v1/chat/completions with stream=true and return timing and content metrics."""
    body = dict(payload)
    body["stream"] = True
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    first_any = None
    first_content = None
    prev_t = None
    gaps_ms: list[float] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    finish_reason = None
    usage = None
    timings = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            now = time.monotonic()
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason") is not None:
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                if first_any is None:
                    first_any = now - t0
                if ct and first_content is None:
                    first_content = now - t0
                if prev_t is not None:
                    gaps_ms.append((now - prev_t) * 1000.0)
                prev_t = now
                if rc:
                    reasoning_parts.append(rc)
                if ct:
                    content_parts.append(ct)

    http_s = time.monotonic() - t0
    committed_tok_s = None
    if timings and timings.get("predicted_n", 0) > 1 and timings.get("predicted_ms", 0) > 0:
        committed_tok_s = (timings["predicted_n"] - 1) / (timings["predicted_ms"] / 1000.0)
    return {
        "http_s": http_s,
        "first_output_s": first_any,
        "first_content_s": first_content,
        "gap_p50_ms": percentile(gaps_ms, 0.50),
        "gap_p95_ms": percentile(gaps_ms, 0.95),
        "gap_p99_ms": percentile(gaps_ms, 0.99),
        "n_events": len(gaps_ms) + (1 if first_any is not None else 0),
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": timings,
        "committed_tok_s": committed_tok_s,
    }
