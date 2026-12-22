"""Read-only Linux page-cache snapshots for qwen --inspect tensor ranges."""
import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import time


def cached_bytes(vector, offset, size, page=mmap.PAGESIZE):
    if offset < 0 or size <= 0 or offset + size > len(vector) * page:
        raise ValueError("invalid tensor range")
    first, skip = divmod(offset, page)
    last, tail = divmod(offset + size - 1, page)
    total = vector.count(b"\x01", first, last + 1) * page
    return total - skip * vector[first] - (page - tail - 1) * vector[last]


def cache_vector(path, layout):
    with path.open("rb") as f:
        stat = os.fstat(f.fileno())
        if stat.st_size != layout["bytes"] or path.name != layout["file"]:
            raise ValueError(f"layout does not match {path.name}")
        # Linux can return all ones for unowned files without write permission.
        if stat.st_uid != os.geteuid() and not os.access(path, os.W_OK):
            raise PermissionError("mincore requires owned or writable weights")
        count = (stat.st_size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        vector = ctypes.create_string_buffer(count)
        libc = ctypes.CDLL(None, use_errno=True)
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(stat.st_size), vector):
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
        return vector.raw.translate(bytes(i & 1 for i in range(256)))


def target_experts(layout):
    tensors = layout["model"]["tensors"]
    # Plain Qwen4 has 40 target blocks; block 40 is the unused draft head.
    return [tensors[f"blk.{layer}.ffn_{op}_exps.weight"]
            for layer in range(40) for op in ("gate", "up", "down")]


def residency(layout, model, ple):
    main = cache_vector(Path(model), layout["model"])
    table = cache_vector(Path(ple), layout["ple"])
    experts = target_experts(layout)
    embedding = layout["ple"]["tensors"]["per_layer_token_embd.weight"]
    return {
        "expert_bytes": sum(t["bytes"] for t in experts),
        "expert_cached": sum(cached_bytes(main, t["offset"], t["bytes"]) for t in experts),
        "ple_bytes": embedding["bytes"],
        "ple_cached": cached_bytes(table, embedding["offset"], embedding["bytes"]),
        "main_cached": cached_bytes(main, 0, layout["model"]["bytes"]),
    }


def touch_experts(layout, model):
    """Read one byte per target page, in file order. Do not pin or hold the mapping."""
    with Path(model).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
        if len(mapping) != layout["model"]["bytes"] or Path(model).name != layout["model"]["file"]:
            raise ValueError("model does not match layout")
        for t in sorted(target_experts(layout), key=lambda t: t["offset"]):
            start, size = t["offset"], t["bytes"]
            if start < 0 or size <= 0 or start + size > len(mapping):
                raise ValueError("invalid tensor range")
            _ = mapping[start - start % mmap.PAGESIZE:start + size:mmap.PAGESIZE]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("ple", type=Path)
    parser.add_argument("--touch-experts", action="store_true", help="prewarm only the target expert ranges before a trial")
    args = parser.parse_args()
    layout = json.loads(args.layout.read_bytes())
    result = {"before": residency(layout, args.model, args.ple)}
    if args.touch_experts:
        start = time.perf_counter()
        touch_experts(layout, args.model)
        result["touch_s"] = time.perf_counter() - start
        result["after"] = residency(layout, args.model, args.ple)
    print(json.dumps(result, separators=(",", ":")))
