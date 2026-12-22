#!/usr/bin/env python3
"""Local GGUF layout and exact-zero block/column audit for NemoChonk-Nano MoE tensors."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import harness


def _zero_block_stats(f, offset: int, nbytes: int, tname: str, dims: list[int]) -> dict:
    """Scan quantized tensor data for exact-zero blocks and all-zero output columns (down_exps)."""
    # Map GGML type -> (block_elems, block_bytes, scale_offset, scale_size, is_all_zero_fn)
    # In IQ2_*/IQ3_*/Q2_K/Q3_K, d is fp16 (2 bytes) at offset 0 (IQ*) or offset end-4/end-2 (K-quants).
    specs = {
        "IQ2_XXS": (256, 66, 0, 2),
        "IQ2_XS": (256, 74, 0, 2),
        "IQ2_S": (256, 82, 0, 2),
        "IQ1_S": (256, 50, 0, 2),
        "IQ1_M": (256, 56, -1, 0),  # packed scale bits; check full block bytes
        "IQ3_XXS": (256, 98, 0, 2),
        "IQ3_S": (256, 110, 0, 2),
        "Q2_K": (256, 84, 80, 2),   # d at bytes [80:82], dmin at [82:84]
        "Q3_K": (256, 110, 108, 2), # d at bytes [108:110]
        "Q4_K": (256, 144, 0, 2),
        "MXFP4": (32, 17, 0, 1),    # e8m0 scale byte + 16 packed e2m1 bytes
    }
    if tname not in specs:
        return {"scanned": False, "reason": f"unsupported type {tname}"}
    blck, bsz, sc_off, sc_sz = specs[tname]
    ne0 = dims[0]
    blocks_per_row = ne0 // blck
    total_blocks = nbytes // bsz
    zero_scale_blocks = 0
    zero_data_blocks = 0
    zero_full_rows = 0
    total_rows = total_blocks // blocks_per_row
    # For down_exps [intermediate, latent, n_expert]: each row is one latent output row;
    # wait: GGML stores [ne0, ne1, ne2] = [4096, 768, 512] where ne0=4096 is the intermediate dim!
    # So a w2 column (one intermediate neuron across all 768 latent outputs) spans 768 rows at fixed col c in [0..4095].
    # Check blocks first AND check exact per-column all-zero across ne1 rows for down_exps!
    chunk_rows = max(1, (16 * 1024 * 1024) // (blocks_per_row * bsz))
    row_bytes = blocks_per_row * bsz

    # For MXFP4, a value is exact +/-0 iff nibble & 0x07 == 0 (or scale byte == 0x00).
    # For IQ*/K-quants, if the superblock fp16 scale d (and dmin for Q2_K) is +/-0.0, all 256 weights decode to 0.0.
    is_down = len(dims) == 3 and dims[0] == 4096 and dims[1] == 768
    track_cols = is_down and tname in ("MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ3_XXS", "IQ3_S", "Q2_K", "Q3_K")
    dead_cols_total = 0
    per_expert_dead = []
    if track_cols:
        # Track block-level all-zero per (expert, block_col) where block_col in [0..blocks_per_row-1].
        # For exact neuron-level deadness on MXFP4, track every individual neuron; on IQ*/K-quants,
        # exact-zero column requires every block containing that neuron to have d==0 (or zero grid code),
        # so block-level all-zero is a tight lower bound on dead neurons and exact for zeroed superblocks.
        f.seek(offset)
        n_experts = dims[2]
        ne1 = dims[1]
        for exp_idx in range(n_experts):
            raw = f.read(ne1 * row_bytes)
            if len(raw) != ne1 * row_bytes:
                raise ValueError("truncated tensor read")
            mv = memoryview(raw)
            col_zero = [True] * blocks_per_row
            for r in range(ne1):
                rb = r * row_bytes
                for bc in range(blocks_per_row):
                    bo = rb + bc * bsz
                    if tname == "MXFP4":
                        e = mv[bo]
                        if e != 0:
                            # check if all nibbles are +/-0
                            all_z = True
                            for k in range(1, 17):
                                byte = mv[bo + k]
                                if (byte & 0x07) != 0 or (byte & 0x70) != 0:
                                    all_z = False
                                    break
                            if all_z:
                                zero_data_blocks += 1
                                zero_scale_blocks += 1
                            else:
                                col_zero[bc] = False
                        else:
                            zero_scale_blocks += 1
                    else:
                        d_bits = (mv[bo + sc_off] | (mv[bo + sc_off + 1] << 8)) & 0x7FFF
                        if d_bits == 0:
                            if tname == "Q2_K":
                                dm_bits = (mv[bo + 82] | (mv[bo + 83] << 8)) & 0x7FFF
                                if dm_bits == 0:
                                    zero_scale_blocks += 1
                                else:
                                    col_zero[bc] = False
                            else:
                                zero_scale_blocks += 1
                        else:
                            col_zero[bc] = False
            dead_bc = sum(col_zero)
            per_expert_dead.append(dead_bc)
            dead_cols_total += dead_bc
        return {
            "scanned": True,
            "mode": "down_block_col",
            "total_blocks": total_blocks,
            "zero_scale_blocks": zero_scale_blocks,
            "zero_scale_pct": round(100.0 * zero_scale_blocks / max(1, total_blocks), 4),
            "dead_block_cols": dead_cols_total,
            "total_block_cols": dims[2] * blocks_per_row,
            "dead_block_col_pct": round(100.0 * dead_cols_total / max(1, dims[2] * blocks_per_row), 4),
            "approx_zero_block_bytes": zero_scale_blocks * bsz,
        }

    # Fast scan for non-down tensors: count zero-scale superblocks.
    f.seek(offset)
    remaining_rows = total_rows
    while remaining_rows > 0:
        n_rows = min(remaining_rows, chunk_rows)
        raw = f.read(n_rows * row_bytes)
        if len(raw) != n_rows * row_bytes:
            raise ValueError("truncated tensor read")
        mv = memoryview(raw)
        for r in range(n_rows):
            rb = r * row_bytes
            row_all_zero = True
            for bc in range(blocks_per_row):
                bo = rb + bc * bsz
                if tname == "MXFP4":
                    is_z = mv[bo] == 0
                elif tname == "Q2_K":
                    d_bits = (mv[bo + 80] | (mv[bo + 81] << 8)) & 0x7FFF
                    dm_bits = (mv[bo + 82] | (mv[bo + 83] << 8)) & 0x7FFF
                    is_z = (d_bits == 0 and dm_bits == 0)
                elif sc_sz == 2:
                    d_bits = (mv[bo + sc_off] | (mv[bo + sc_off + 1] << 8)) & 0x7FFF
                    is_z = (d_bits == 0)
                else:
                    is_z = not any(mv[bo:bo + bsz])
                if is_z:
                    zero_scale_blocks += 1
                else:
                    row_all_zero = False
            if row_all_zero:
                zero_full_rows += 1
        remaining_rows -= n_rows
    return {
        "scanned": True,
        "mode": "blocks",
        "total_blocks": total_blocks,
        "zero_scale_blocks": zero_scale_blocks,
        "zero_scale_pct": round(100.0 * zero_scale_blocks / max(1, total_blocks), 4),
        "zero_full_rows": zero_full_rows,
        "total_rows": total_rows,
        "approx_zero_block_bytes": zero_scale_blocks * bsz,
    }


def _down_exact_zero_sample(f, offset: int, tname: str, dims: list[int], max_experts: int = 32) -> dict:
    """Count exact zero-scale blocks by column-group across a layer (fast numpy-free check)."""
    return _zero_block_stats(f, offset, 0, tname, dims)


def inspect_file(path: Path, full_scan: bool = False) -> dict:
    layout = harness.gguf_tensor_layout([path])
    shard = layout["shards"][0]
    tensors = shard["tensors"]
    routed_types = Counter()
    dense_types = Counter()
    routed_bytes = dense_bytes = emb_bytes = out_bytes = 0
    moe_layers = sorted(
        {int(name.split(".")[1]) for name in tensors if name.startswith("blk.") and "_exps." in name}
    )
    for name, info in tensors.items():
        if "_exps." in name:
            routed_bytes += info["bytes"]
            routed_types[info["type"]] += 1
        elif name.startswith("token_embd"):
            emb_bytes += info["bytes"]
        elif name.startswith("output."):
            out_bytes += info["bytes"]
        else:
            dense_bytes += info["bytes"]
            dense_types[info["type"]] += 1

    layer_scans = []
    if full_scan:
        with path.open("rb") as f:
            for layer in moe_layers:
                for op in ("up", "down"):
                    name = f"blk.{layer}.ffn_{op}_exps.weight"
                    if name not in tensors:
                        continue
                    info = tensors[name]
                    st = _zero_block_stats(f, info["offset"], info["bytes"], info["type"], info["dims"])
                    layer_scans.append({"layer": layer, "op": op, "type": info["type"], "bytes": info["bytes"], "dims": info["dims"], **st})

    total_zero_bytes = sum(x.get("approx_zero_block_bytes", 0) for x in layer_scans)
    return {
        "file": path.name,
        "bytes": shard["bytes"],
        "arch": layout["meta"].get("general.architecture"),
        "moe_layers": len(moe_layers),
        "moe_layer_ids": moe_layers,
        "routed_bytes": routed_bytes,
        "routed_gib": round(routed_bytes / (1024**3), 3),
        "active_mib_per_tok": round(routed_bytes * 10 / 512 / (1024**2), 2),
        "dense_non_emb_mib": round(dense_bytes / (1024**2), 2),
        "emb_mib": round(emb_bytes / (1024**2), 2),
        "out_mib": round(out_bytes / (1024**2), 2),
        "routed_types": dict(routed_types),
        "dense_types": dict(dense_types),
        "zero_block_bytes_total": total_zero_bytes if full_scan else None,
        "zero_block_pct_of_routed": round(100.0 * total_zero_bytes / max(1, routed_bytes), 4) if full_scan else None,
        "layers": layer_scans,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", nargs="+", type=Path)
    ap.add_argument("--scan-zeros", action="store_true", help="scan all routed MoE tensors for zero-scale superblocks and dead down-proj block columns")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()
    reports = []
    for p in args.gguf:
        rep = inspect_file(p, full_scan=args.scan_zeros)
        reports.append(rep)
        print(f"=== {rep['file']} ({rep['bytes']/1e9:.2f} GB, arch={rep['arch']}) ===")
        print(f"  MoE layers: {rep['moe_layers']} | routed: {rep['routed_gib']:.2f} GiB | active/tok: {rep['active_mib_per_tok']:.1f} MiB")
        print(f"  dense_non_emb: {rep['dense_non_emb_mib']:.1f} MiB | emb: {rep['emb_mib']:.1f} MiB | out: {rep['out_mib']:.1f} MiB")
        print(f"  routed_types: {rep['routed_types']}")
        if args.scan_zeros:
            print(f"  zero-scale superblocks total: {rep['zero_block_bytes_total']/(1024**2):.1f} MiB ({rep['zero_block_pct_of_routed']:.3f}% of routed pool)")
            top = sorted((x for x in rep["layers"] if x.get("scanned")), key=lambda x: x.get("zero_scale_pct", 0), reverse=True)[:10]
            for x in top:
                extra = f" dead_block_cols={x['dead_block_cols']}/{x['total_block_cols']} ({x['dead_block_col_pct']:.2f}%)" if "dead_block_cols" in x else f" zero_rows={x.get('zero_full_rows', 0)}/{x.get('total_rows', 0)}"
                print(f"    blk.{x['layer']:02d}.{x['op']:4s} [{x['type']:7s}] zero_blk={x['zero_scale_pct']:6.3f}% ({x['approx_zero_block_bytes']/(1024**2):6.2f} MiB){extra}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in reports) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
