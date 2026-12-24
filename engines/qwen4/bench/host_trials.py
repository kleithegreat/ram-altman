#!/usr/bin/env python3
"""Isolate prewarming, direct async uploads and placement on the same short tasks. See docs/host32.md."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from engines.qwen4.bench.decode_report import report
from bench.residency import residency, touch_experts

ARMS = ("base", "async", "touch", "both", "mixed")


def run(path, arm, logits, layout):
    env = os.environ.copy()
    model, ple = Path(env["MODEL"]), Path(env["PLE"])
    if arm in ("async", "both"):
        env.update(RAM_ASYNC_MOE="1", RAM_ASYNC_DIRECT="1")
    if logits:
        env.update(LD_PRELOAD=str(Path("build/probe/lib/probe.so").resolve(strict=True)),
                   RAM_PROBE_LOGITS=str(path.resolve() / "logits.bin"))
    host = {"before": residency(layout, model, ple)}
    if arm in ("touch", "both"):
        start = time.perf_counter()
        touch_experts(layout, model)
        host["touch_s"] = time.perf_counter() - start
        host["at_launch"] = residency(layout, model, ple)
    else:
        host["at_launch"] = host["before"]
    mixed = arm == "mixed"
    subprocess.run([sys.executable, "-B", "engines/qwen4/bench/serve_decode.py", "--tokens", "128" if logits else "768", path,
                    "--n-cpu-moe", "34" if mixed else "40", "--moe-cache-mib", "1504" if mixed else "3400"],
                   env=env, check=True, stdout=sys.stderr)
    host["after"] = residency(layout, model, ple)
    (path / "residency.txt").write_text(json.dumps(host))


def audit(path, arm, logits):
    row, _ = report(path)
    host = json.loads((path / "residency.txt").read_bytes())
    log = (path / "server.log").read_text()
    direct = "ram_staging: async MoE, direct pageable uploads" in log
    if direct != (arm in ("async", "both")) or "async MoE unavailable" in log:
        raise ValueError(f"{path}: unexpected transfer mode")
    if ("touch_s" in host) != (arm in ("touch", "both")):
        raise ValueError(f"{path}: unexpected prewarming")
    expected = (6, 1504) if arm == "mixed" else (0, 3400)
    if (row["static"], row["cache_mib"]) != expected or abs(row["projected_mib"] - 7136) > 10:
        raise ValueError(f"{path}: unmatched placement budget")
    if (row["tokens"] != (128 if logits else 768) or ("probe" in row) != logits
            or ("logits_sha256" in row.get("probe", {})) != logits):
        raise ValueError(f"{path}: unexpected instrumentation or token cap")
    row.update(arm=arm, async_direct=direct, host=host)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("logits", "short"))
    p.add_argument("out", type=Path)
    p.add_argument("--layout", type=Path, default=Path("build/layout.json"))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    logits = args.mode == "logits"
    arms = ("base", "both", "mixed") if logits else ARMS + ARMS[::-1]
    if not args.audit:
        if any(k.startswith(("RAM_", "LD_PRELOAD")) or k.startswith("GGML_") and k != "GGML_BACKEND_PATH"
               for k in os.environ) or not all(os.getenv(k) for k in ("MODEL", "PLE", "GGML_BACKEND_PATH")):
            p.error("set MODEL, PLE and GGML_BACKEND_PATH; clear other RAM_*, GGML_* and LD_PRELOAD overrides")
        layout = json.loads(args.layout.read_bytes())
        args.out.mkdir(parents=True, exist_ok=False)
    for i, arm in enumerate(arms):
        path = args.out / f"{i:02d}-{arm}"
        if not args.audit:
            run(path, arm, logits, layout)
        row = audit(path, arm, logits)
        if not i:
            ref = row
        for key in ("build", "backend_sha256", "revision", "template_sha256", "settings", "ctx_per_slot",
                    "batch", "ubatch", "readahead", "cache_max_batch", "offload_min_batch"):
            if row[key] != ref[key]:
                raise ValueError(f"{path}: unmatched {key}")
        pairs = list(zip(row["requests"], ref["requests"], strict=True))
        if any(a["request_sha256"] != b["request_sha256"] for a, b in pairs):
            raise ValueError(f"{path}: unmatched requests")
        row["matching_sequences"] = sum(a["tokens_sha256"] == b["tokens_sha256"] for a, b in pairs)
        if logits:
            row["matching_logits"] = row["probe"]["logits_sha256"] == ref["probe"]["logits_sha256"]
        print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
