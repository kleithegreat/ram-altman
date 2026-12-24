#!/usr/bin/env python3
"""Inspect pinned Cascade GGUF headers or fetch one verified model. See docs/cascade.md."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.harness import gguf_tensor_layout

PINS = json.loads(Path(__file__).with_name("quants.json").read_text())
TEMPLATE = "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba"
PREFIX = 8 * 1024**2


def inspect(path, quant, pin):
    layout = gguf_tensor_layout([path])
    meta, shard = layout["meta"], layout["shards"][0]
    arch = meta["general.architecture"]
    if arch != "nemotron_h_moe" or meta[f"{arch}.block_count"] != 52:
        raise ValueError("unexpected architecture")
    header = path.read_bytes()[:shard["data_start"]]
    if len(header) != shard["data_start"]:
        raise ValueError("incomplete tensor directory")
    key = b"tokenizer.chat_template"
    marker = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
    offset = header.index(marker) + len(marker)
    size, = struct.unpack_from("<Q", header, offset)
    if hashlib.sha256(header[offset+8:offset+8+size]).hexdigest() != TEMPLATE:
        raise ValueError("template differs from NVIDIA's pinned chat_template.jinja")
    tensors = shard["tensors"]
    end = len(header)
    for t in sorted(tensors.values(), key=lambda t: t["offset"]):
        if t["offset"] != end or t["type"].startswith("T"):
            raise ValueError("unrecognized tensor or non-contiguous layout")
        end += t["bytes"]
    experts = [v for k, v in tensors.items() if k.endswith("_exps.weight")]
    if end != pin["bytes"] or len(experts) != 46 or any(t["dims"][2] != 128 for t in experts):
        raise ValueError("unexpected length or routed layout")
    routed = sum(t["bytes"] for t in experts)
    return dict(quant=quant, **pin, header_sha256=hashlib.sha256(header).hexdigest(),
                architecture=arch, context=meta[f"{arch}.context_length"], template_sha256=TEMPLATE,
                routed_types=Counter(t["type"] for t in experts), routed_bytes=routed,
                non_routed_bytes=end - len(header) - routed,
                selected_bytes_per_token=routed * meta[f"{arch}.expert_used_count"] // 128)


def run(quant, dest):
    pin = PINS[quant]
    name = f"Nemotron-Labs-Cascade-3-30B-A3B-{quant}.gguf"
    url = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{name}"
    curl = ["curl", "-fsSL", "--retry", "3"]
    if dest is None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            subprocess.run([*curl, "--range", f"0-{PREFIX-1}", "--max-filesize", str(PREFIX),
                            "--max-time", "60", "-o", path, url], check=True)
            print(json.dumps(inspect(path, quant, pin)), flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / name
    part = dest / (name + ".part")
    candidate = target if target.exists() else part
    if candidate == part and (not part.exists() or part.stat().st_size < pin["bytes"]):
        subprocess.run([*curl, "-C", "-", "-o", part, url], check=True)
    with candidate.open("rb") as f:
        if candidate.stat().st_size != pin["bytes"] or hashlib.file_digest(f, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError(f"size or SHA-256 mismatch: {candidate}")
    if candidate == part:
        part.rename(target)
    print(target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", choices=PINS, help="download the entire selected GGUF instead of just headers")
    ap.add_argument("--dest", type=Path, default=Path.home() / ".cache/ram-altman/cascade")
    args = ap.parse_args()
    if args.fetch:
        run(args.fetch, args.dest)
    else:
        for q in PINS:
            run(q, None)
