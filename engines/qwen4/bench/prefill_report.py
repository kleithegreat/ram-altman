#!/usr/bin/env python3
"""Join Wave 6 weight spans, scheduled layers and graph scratch for a fresh one-slot probe."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import long_logits, scratch_report
else:
    import long_logits, scratch_report


FIELDS = ("calls", "bytes", "slices", "padding", "pad_only", "set_ns", "d2d_calls",
          "d2d_bytes", "d2d_slices", "lookup_bytes")


def transfers(log, layout, prompt_n, width, pinned=False):
    """The probe sees llama_process, so require one graph per call and check the actual widths."""
    if width <= 32:
        raise ValueError("expected a bulk width")
    start = log.rfind("probe: batch 0 ")
    if start < 0:
        raise ValueError("missing request start")
    log = log[start:]

    def records(tag):
        return [tuple(map(int, line.split())) for line in re.findall(rf"^probe: {tag} (.*)$", log, re.M)]

    spans = records("spans")
    if len(spans) != len(layout) or not layout or layout[0][0] != 0:
        raise ValueError("incomplete transfer capture")
    totals, groups, bulk, digest = Counter(), {}, [], hashlib.sha256()
    windows = []
    for i, ((pos, route), record) in enumerate(zip(layout, spans)):
        n = (layout[i+1][0] if i+1 < len(layout) else max(prompt_n, pos+1)) - pos
        if record[:2] != (pos, n) or not 0 < n <= width or min(record) < 0:
            raise ValueError(f"misaligned transfer at {pos}")
        s = dict(zip(FIELDS, record[2:], strict=True))
        if pos >= prompt_n:
            if n != 1 or s["calls"] or s["d2d_calls"]:
                raise ValueError("unexpected decode transfer")
            continue
        if pos+n > prompt_n:
            raise ValueError("batch straddles first draw")
        if (s["padding"] % 512 or not s["pad_only"] <= s["padding"]//512 <= s["calls"]
                or s["bytes"] < s["padding"] + s["slices"]*513
                or s["calls"]-s["pad_only"] > s["slices"]
                or bool(s["calls"]) != bool(s["bytes"]) or bool(s["slices"]) != (s["bytes"] > s["padding"])
                or not (bool(s["d2d_calls"]) == bool(s["d2d_bytes"]) == bool(s["d2d_slices"]))
                or s["d2d_calls"] > s["d2d_slices"] or (s["slices"]+s["d2d_slices"]) % 3):
            raise ValueError(f"inconsistent weight slices at {pos}")
        if n > 32:
            if s["lookup_bytes"] or "L" in route:
                raise ValueError("lookup on a bulk graph")
            bulk.append(record[:4])
            if s["calls"]:
                if not windows or windows[-1][1] != pos:
                    windows.append([pos, pos, 0, 0])
                windows[-1][1] += n
                windows[-1][2] += s["calls"]
                windows[-1][3] += s["bytes"]
        digest.update(json.dumps([pos, n, route, *[s[k] for k in FIELDS if k != "set_ns"]]).encode())
        groups.setdefault(n, Counter()).update(s, batches=1)
        totals.update(s)
    if not bulk or width not in groups or records("bulk") != bulk:
        raise ValueError("missing full width or inconsistent bulk totals")
    staged = records("pinned")
    if pinned:
        if not staged or [(a, b, c, size) for a, b, c, _, size in staged] != list(map(tuple, windows)):
            raise ValueError("pinned windows do not cover all bulk uploads")
        if any(pieces < calls for _, _, calls, pieces, _ in staged):
            raise ValueError("missing pinned pieces")
    elif staged:
        raise ValueError("unexpected pinned uploader")
    size, calls = sum(r[3] for r in bulk), sum(r[2] for r in bulk)
    tokens = sum(r[1] for r in bulk)
    return dict(bulk=dict(batches=len(bulk), tokens=tokens, bytes=size, calls=calls,
                          bytes_per_prompt_token=size/prompt_n, calls_per_prompt_token=calls/prompt_n,
                          bytes_per_bulk_token=size/tokens, calls_per_bulk_token=calls/tokens),
                prefill=totals, by_width=groups, pinned_pieces=sum(r[3] for r in staged),
                schedule_and_counts_sha256=digest.hexdigest())


def report(path, pinned=False):
    row = long_logits.audit_session(path)
    if (row["batch"] != row["ubatch"] or row["settings"]["speculative"] != "none"
            or row["cache_n"] or row["truncated"] or row["predicted_n"] < 2):
        raise ValueError("expected fresh plain decoding with equal batch/ubatch")
    log = (path / "server.log").read_text()
    if "probe: kv " in log or "probe: scratch-trim " in log or "probe: cupti " in log:
        raise ValueError("use a separate eager scratch and transfer diagnostic")
    _, prompt, layout, ids = long_logits.probe(path, row)
    compute, reserve = re.search(r"compute=(\d+) reserve=(\d+)", log).groups()
    limits, = re.findall(r"^ram: cache_max_batch=(\d+) offload_min_batch=(\d+)$", log, re.M)
    scratch = scratch_report.summarize(log, len(prompt), len(ids))
    traffic = transfers(log, layout, len(prompt), row["ubatch"], pinned)
    if not row["static"] and int(limits[1]) <= row["ubatch"] and not traffic["bulk"]["bytes"]:
        raise ValueError("no bulk uploads captured on dynamic GPU prefill")
    if sum(t["batches"] for t in traffic["by_width"].values()) != scratch["prefill"]["batches"]:
        raise ValueError("scratch and transfer batches disagree")
    row.update(diagnostic=True, server_fit="ram: server-fit " in log, compute_mib=int(compute),
               reserve_mib=int(reserve), cache_max_batch=int(limits[0]), offload_min_batch=int(limits[1]),
               routes=long_logits.route_counts(layout, len(prompt)), scratch=scratch, traffic=traffic,
               rendered_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
               tokens_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    with (path / "logits.bin").open("rb") as f:
        row["logits_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return row


def check_pair(base, arm):
    for k in ("request_sha256", "rendered_sha256", "backend_sha256", "revision", "template_sha256", "build",
              "ctx", "k", "v", "settings", "static", "cache_mib", "server_fit", "reserve_mib",
              "cache_max_batch", "offload_min_batch"):
        if base[k] != arm[k]:
            raise ValueError(f"different {k}")
    if arm["traffic"]["pinned_pieces"] and base["batch"] != arm["batch"]:
        raise ValueError("compare staging at the same width")
    if base["batch"] == arm["batch"]:
        for k in ("projected_mib", "tokens_sha256", "logits_sha256", "uploads_bytes"):
            if base[k] != arm[k]:
                raise ValueError(f"same-width mismatch: {k}")
        if base["traffic"]["schedule_and_counts_sha256"] != arm["traffic"]["schedule_and_counts_sha256"]:
            raise ValueError("same-width transfer or route mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--pinned", action="store_true", help="require full pinned coverage")
    parser.add_argument("--control", type=Path, help="compare against an unstaged probe at fixed placement")
    args = parser.parse_args()
    result = report(args.session, args.pinned)
    if args.control:
        control = report(args.control)
        check_pair(control, result)
        result["comparison"] = long_logits.compare(args.control, args.session, width=control["batch"] != result["batch"])
    print(json.dumps(result, separators=(",", ":")))
