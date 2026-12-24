#!/usr/bin/env python3
"""Audit Qwen4 one-token pool cuts and compare membership on matched histories. See docs/archive/wave4.md."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import struct

if __package__:
    from . import long_logits
else:
    import long_logits

HEADER = struct.Struct("<4i")
IDS = struct.Struct("<512i")


def boundary(scores, ids):
    selected = set(ids)
    if len(selected) != len(ids) or any(i < 0 or i >= len(scores) for i in ids):
        raise ValueError("duplicate or invalid pool ID")
    if any(not math.isfinite(s) and s != -math.inf for s in scores):
        raise ValueError("invalid pool score")
    cutoff = min(scores[i] for i in selected)
    if not math.isfinite(cutoff):
        raise ValueError("expected a full selection of visible pools")
    if any(s > cutoff and i not in selected for i, s in enumerate(scores)):
        raise ValueError("missing higher-scoring pool")
    tied = {i for i, s in enumerate(scores) if s == cutoff}
    return dict(cutoff=cutoff, tied=len(tied), kept=len(tied & selected))


def read_pools(path, prompt_n, center):
    data = path.read_bytes()
    offset = 0
    rows = {}
    for row in range(center-1, center+2):
        for layer in range(3, 40, 4):
            if offset + HEADER.size > len(data):
                raise ValueError("incomplete pool window")
            r, pos, il, width = HEADER.unpack_from(data, offset)
            offset += HEADER.size
            end = offset + 4*width
            if (r, pos, il) != (row, prompt_n + row - 1, layer):
                raise ValueError(f"unexpected row/position/layer at {row}:{layer}")
            expected = ((pos + 1) // 4 // 64 + 1) * 64
            if width != expected or width <= 512 or end + IDS.size > len(data):
                raise ValueError("invalid pool width or truncated capture")
            raw = data[offset:end]
            ids = IDS.unpack_from(data, end)
            offset = end + IDS.size
            scores = array("f", raw)
            cut = boundary(scores, ids)
            if cut["tied"] > cut["kept"]:
                tied_ids = [i for i, s in enumerate(scores) if s == cut["cutoff"]]
                cut.update(tied_ids=tied_ids, selected_ties=sorted(set(ids).intersection(tied_ids)),
                           scores_sha256=hashlib.sha256(raw).hexdigest())
            rows[row, layer] = (hashlib.sha256(raw).digest(), ids, cut)
    if offset != len(data):
        raise ValueError("extra pool records")
    return rows


def bulk_uploads(log, prompt_n):
    batches = re.findall(r"^probe: batch (\d+) \S+ (.+)$", log, re.M)
    expected = [(int(pos), len(ids.split())) for pos, ids in batches if int(pos) < prompt_n]
    records = [tuple(map(int, line.split())) for line in re.findall(r"^probe: bulk (.+)$", log, re.M)]
    if (not records or [(p, n) for p, n, _, _ in records] != [(p, n) for p, n in expected if n > 32]
            or any(min(t[2:]) <= 0 for t in records)):
        raise ValueError("missing or misaligned bulk uploads")
    full = {p: nbytes for p, n, _, nbytes in records if n == 512}
    windows = {}
    for target in (4096, 49152, 98304, 147456, 196000):
        start = next((p for p in full if target <= p < target+512), None)
        if start is not None and start+512 in full:
            windows[start] = full[start]+full[start+512]
    return dict(batches=len(records), tokens=sum(t[1] for t in records), calls=sum(t[2] for t in records),
                bytes=sum(t[3] for t in records), windows_1024_bytes=windows)


def compare(left, right, center, references=(), substitute=False):
    if center < 2:
        raise ValueError("window must contain only decode rows")
    result = long_logits.compare(left, right, substitute=center if substitute else None)
    a, b = [long_logits.audit_session(p) for p in (left, right)]
    for key in ("static", "projected_mib", "predicted_n"):
        if a[key] != b[key]:
            raise ValueError(f"unmatched {key}")
    if a["settings"]["speculative"] != "none" or result["compared_rows"] <= center+1:
        raise ValueError("need a full plain-decode window before history divergence")
    captures = [read_pools(p / "pools.bin", result["prompt_n"], center) for p in (left, right)]
    window = []
    logits = []
    for arm, path, capture in zip(result["arms"], (left, right), captures):
        arm["pools_sha256"] = hashlib.sha256((path / "pools.bin").read_bytes()).hexdigest()
        log = (path / "server.log").read_text()
        if "probe: bulk " in log:
            arm["bulk"] = bulk_uploads(log, result["prompt_n"])
        picks = re.findall(r"^probe: pool_pick (.+)$", log, re.M)
        if picks:
            pick, = picks
            row, layer, before, after = map(int, pick.split())
            if row != center or (row, layer) not in capture:
                raise ValueError("unexpected pool intervention")
            cut = capture[row, layer][2]
            if (cut["tied"], cut["kept"]) != (2, 1) or before not in cut["tied_ids"] or cut["selected_ties"] != [after]:
                raise ValueError("pool intervention disagrees with cutoff")
            arm["intervention"] = dict(row=row, layer=layer, original=before, requested=after)
        width = 4*result["vocab"]
        with (path / "logits.bin").open("rb") as f:
            f.seek((center-1)*width)
            logits.append([f.read(width) for _ in range(3)])
    result["window_logits_equal"] = [x == y for x, y in zip(*logits)]
    if references:
        original = long_logits.history(left, a)
        if result["common_sampled_ids"] != a["predicted_n"]:
            raise ValueError("arms do not share the entire generation")
        for path in references:
            row = long_logits.audit_session(path)
            if row["request_sha256"] != a["request_sha256"] or long_logits.history(path, row) != original:
                raise ValueError(f"{path}: different request, history or routes")
        result["matched_histories"] = len(references)
        result["tokens_sha256"] = hashlib.sha256(json.dumps(original[3]).encode()).hexdigest()
    for key, (sha, ids, cut) in captures[0].items():
        other_sha, other_ids, other_cut = captures[1][key]
        change = len(set(ids) - set(other_ids))
        if sha == other_sha and change and cut["kept"] == cut["tied"]:
            raise ValueError("membership changed without a boundary tie")
        window.append(dict(row=key[0], layer=key[1], scores_equal=sha == other_sha,
                           order_equal=ids == other_ids, replacements=change, **cut,
                           **({"other": other_cut} if sha != other_sha else {})))
        if change and sha == other_sha:
            window[-1].update(removed=sorted(set(ids)-set(other_ids)), added=sorted(set(other_ids)-set(ids)))
    result.update(ctx=a["ctx"], cache_mib=a["cache_mib"], projected_mib=a["projected_mib"], pools=window)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--row", type=int, default=3848)
    parser.add_argument("--history", type=Path, nargs="+", default=(), help="check prior logs without logits.bin")
    parser.add_argument("--substitute", action="store_true", help="hash the entire left capture with only --row from right")
    args = parser.parse_args()
    print(json.dumps(compare(args.left, args.right, args.row, args.history, args.substitute), separators=(",", ":")))
