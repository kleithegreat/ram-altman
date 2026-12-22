#!/usr/bin/env python3
"""Summarize CUDA0 graph allocator measurements for one long_decode session. See docs/wave5.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import long_logits
else:
    import long_logits


def parse(line):
    kind, reserved, planned, peak, assigned, largest, names = line.split(" ", 6)
    tensor, trigger = names.split(" | ")
    reserved, planned, peak, assigned, largest = map(int, (reserved, planned, peak, assigned, largest))
    if kind not in ("fit", "reserve", "bind") or not 0 < largest <= peak <= planned:
        raise ValueError("invalid scratch plan")
    if kind == "fit" and reserved or kind == "reserve" and reserved < planned:
        raise ValueError("invalid scratch reservation")
    if kind == "bind":
        if not peak <= assigned <= reserved:
            raise ValueError("invalid bound extent")
    elif assigned:
        raise ValueError("assignment without a binding")
    return dict(kind=kind, reserved=reserved, planned=planned, live=peak, assigned=assigned,
                largest=largest, tensor=tensor, trigger=trigger)


def summarize(log, prompt_n, predicted_n):
    events, batches, fits = [], [], []
    for line in log.splitlines():
        if line.startswith("probe: scratch "):
            event = parse(line.removeprefix("probe: scratch "))
            if event["kind"] == "fit":
                fits.append(event)
            else:
                events.append(event)
        elif line.startswith("probe: batch "):
            _, _, pos, _, *ids = line.split()
            batches.append((int(pos), len(ids), events))
            events = []
    if events or not fits or not batches:
        raise ValueError("incomplete scratch trace")
    start = max(i for i, (pos, _, _) in enumerate(batches) if not pos)
    startup = [e for _, _, group in batches[:start] for e in group if e["kind"] == "reserve"]
    if not startup:
        raise ValueError("expected server warmup before the request")
    phases = dict(prefill=[], decode=[])
    prev = 0
    reserved = startup[-1]["reserved"]
    for pos, n, group in batches[start:]:
        if pos != prev or (pos < prompt_n < pos+n) or (pos >= prompt_n and n != 1):
            raise ValueError("unexpected batch boundaries")
        prev += n
        phase = phases["prefill" if pos < prompt_n else "decode"]
        if not group:
            if not phase or phase[-1]["n"] != n:
                raise ValueError("no binding for a new batch shape")
            phase.append(dict(phase[-1], pos=pos, reused=True))
            continue
        if group[-1]["kind"] != "bind" or any(e["kind"] != "reserve" for e in group[:-1]):
            raise ValueError("expected one graph binding per batch")
        for e in group:
            if e["reserved"] < reserved:
                raise ValueError("reservation unexpectedly shrank")
            reserved = e["reserved"]
        phase.append(dict(group[-1], pos=pos, n=n, reused=False))
    if prev != prompt_n+predicted_n-1 or not all(phases.values()):
        raise ValueError("incomplete batch sequence")
    result = dict(fit=fits[-1], startup=max(startup, key=lambda e: e["planned"]))
    for name, records in phases.items():
        result[name] = dict(batches=len(records), bindings=sum(not r["reused"] for r in records),
                            max_live=max(records, key=lambda r: r["live"]),
                            max_assigned=max(records, key=lambda r: r["assigned"]),
                            max_reserved=max(r["reserved"] for r in records))
    return result


def report(path):
    row = long_logits.audit_session(path)
    if row["settings"]["speculative"] != "none" or row["truncated"] or row["cache_n"]:
        raise ValueError("expected fresh plain decoding")
    _, _, _, ids = long_logits.probe(path, row)
    log = (path / "server.log").read_text()
    result = {k: row[k] for k in ("session", "backend_sha256", "request_sha256", "prompt_sha256", "build",
              "revision", "template_sha256", "settings", "ctx", "k", "v", "batch", "ubatch", "prompt_n",
              "predicted_n", "cache_mib", "static", "projected_mib", "plan_free_mib", "uploads_bytes", "read_bytes")}
    compute, reserve = re.search(r"compute=(\d+) reserve=(\d+)", log).groups()
    with (path / "logits.bin").open("rb") as f:
        result.update(logits_sha256=hashlib.file_digest(f, "sha256").hexdigest(),
                      tokens_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    result.update(compute_mib=int(compute), reserve_mib=int(reserve), server_fit="ram: server-fit " in log,
                  scratch=summarize(log, row["prompt_n"], row["predicted_n"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    for session in parser.parse_args().sessions:
        print(json.dumps(report(session), separators=(",", ":")))
