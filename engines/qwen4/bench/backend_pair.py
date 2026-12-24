#!/usr/bin/env python3
"""Run or re-audit two CUDA plugins at fixed placement and budget. See docs/archive/decode.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ORDER = {"logits": "AB", "trace": "BA", "short": "ABBABAAB", "repo": "BAAB"}
CAP = {"logits": 128, "trace": 256, "short": 768}


def run(mode, i, path, plugin, static, cache):
    env = dict(os.environ, GGML_BACKEND_PATH=str(plugin))
    if env.get("LD_PRELOAD") or any(k in env for k in ("RAM_PROBE_LOGITS", "RAM_PROBE_SAMPLE_CLOCK",
                                                       "RAM_CUPTI_API", "RAM_CUPTI_EARLY")):
        raise ValueError("clear diagnostic environment before running pairs")
    if mode == "logits":
        env.update(LD_PRELOAD=str(Path("build/probe/lib/probe.so").resolve(strict=True)),
                   RAM_PROBE_LOGITS=str(path.resolve() / "logits.bin"))
    if mode == "trace":
        env["LD_PRELOAD"] = str(Path("build/http-trace/lib/trace.so").resolve(strict=True))
    if mode == "repo":
        cmd = ["engines/qwen4/bench/serve_agent.py", "--repo-code", "--seed", "43" if i < 2 else "42", path, "--agent"]
    else:
        cmd = ["engines/qwen4/bench/serve_decode.py", "--tokens", str(CAP[mode]), path]
    subprocess.run([sys.executable, "-B", *cmd, "--n-cpu-moe", str(40-static), "--moe-cache-mib", str(cache)],
                   env=env, stdout=sys.stderr, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=ORDER)
    p.add_argument("out", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--static", type=int, default=0, help="fixed GPU layers (requires --cache-mib if nonzero)")
    p.add_argument("--cache-mib", type=int, help="pin the same expert cache on both plugins")
    p.add_argument("--audit", action="store_true", help="only check saved runs")
    p.add_argument("--token-root", help="reconstruct prompts on a live server during repo audit")
    args = p.parse_args()
    mode = args.mode
    if args.token_root and not (args.audit and mode == "repo"):
        p.error("--token-root requires repo --audit")
    plugins = {"A": args.baseline.resolve(strict=True), "B": args.candidate.resolve(strict=True)}
    hashes = {}
    for arm, path in plugins.items():
        with path.open("rb") as f:
            hashes[arm] = hashlib.file_digest(f, "sha256").hexdigest()
    if hashes["A"] == hashes["B"]:
        p.error("expected distinct CUDA plugins")
    if not 0 <= args.static < 40 or (args.static and args.cache_mib is None):
        p.error("use 0–39 fixed GPU layers and specify --cache-mib for a mixed placement")
    cache = args.cache_mib if args.cache_mib is not None else (3600 if mode == "repo" else 4400)
    if cache < 512:
        p.error("cache must be at least 512 MiB")
    paths = [args.out / f"{mode}-{i}" for i in range(len(ORDER[mode]))]
    if not args.audit:
        if any(path.exists() for path in paths):
            p.error("use a fresh output directory or --audit")
        for i, arm in enumerate(ORDER[mode]):
            run(mode, i, paths[i], plugins[arm], args.static, cache)

    cmd = ["bench/agent_report.py", "--detailed"] if mode == "repo" else ["engines/qwen4/bench/decode_report.py"]
    if args.token_root:
        cmd.extend(["--token-root", args.token_root])
    data = subprocess.check_output([sys.executable, "-B", *cmd, *paths])
    rows = list(map(json.loads, data.splitlines()))
    models = {json.loads((path / "meta.json").read_bytes())["props"]["model_path"] for path in paths}
    if len(models) != 1:
        raise ValueError("different model paths")
    keys = ["uploads_bytes"]
    if mode == "repo":
        keys.extend(["request_sha256", "text_sha256", "cache_n", "prompt_n", "predicted_n"])
        if args.token_root:
            keys.append("prompt_ids_sha256")
    for i, (row, arm) in enumerate(zip(rows, ORDER[mode], strict=True)):
        if row["backend_sha256"] != hashes[arm] or row["static"] != args.static or row["cache_mib"] != cache:
            raise ValueError(f"{paths[i]}: backend or placement mismatch")
        for key in ("build", "template_sha256", "batch", "ubatch", "cache_max_batch", "offload_min_batch",
                    "projected_mib", "readahead", "checkpoints", "min_step"):
            if row[key] != rows[0][key]:
                raise ValueError(f"{paths[i]}: different {key}")
        probe = row.get("probe", {})
        if (("cupti" in probe) != (mode == "trace") or ("logits_sha256" in probe) != (mode == "logits")
                or bool(probe) != (mode in ("logits", "trace"))):
            raise ValueError(f"{paths[i]}: unexpected instrumentation")
        if mode == "repo":
            if (row["seed"] != (43 if i < 2 else 42) or row["turns"][-1] != "code"
                    or (row["ctx"], row["k"], row["v"]) != (65536, "f16", "f16")
                    or row["staging_mib"] != rows[0]["staging_mib"]):
                raise ValueError(f"{paths[i]}: wrong coding workload")
        elif row["tokens"] != CAP[mode]:
            raise ValueError(f"{paths[i]}: wrong token cap")
        reference = rows[i - i%2] if mode == "repo" else rows[0]
        for key in keys:
            if row[key] != reference[key]:
                raise ValueError(f"{paths[i]}: unmatched {key}")
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
