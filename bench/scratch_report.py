#!/usr/bin/env python3
"""Summarize CUDA0 graph allocator measurements for one long_decode session. See docs/wave5.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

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
    trim = None
    for line in log.splitlines():
        if line.startswith("probe: scratch "):
            event = parse(line.removeprefix("probe: scratch "))
            if event["kind"] == "fit":
                fits.append(event)
            else:
                events.append(event)
        elif line.startswith("probe: scratch-trim "):
            if trim is not None:
                raise ValueError("multiple trims")
            old, new = map(int, line.split()[2:])
            trim = dict(before=old, after=new, batch=len(batches))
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
    for index, (pos, n, group) in enumerate(batches[start:], start):
        if pos != prev or (pos < prompt_n < pos+n) or (pos >= prompt_n and n != 1):
            raise ValueError("unexpected batch boundaries")
        prev += n
        phase = phases["prefill" if pos < prompt_n else "decode"]
        if trim and index == trim["batch"]:
            if pos != prompt_n or not group or not reserved == trim["before"] > trim["after"] == group[0]["reserved"]:
                raise ValueError("wrong trim boundary or size")
            reserved = trim["after"]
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
    if trim:
        if not start <= trim["batch"] < len(batches):
            raise ValueError("trim outside request")
        result["trim"] = dict(before=trim["before"], after=trim["after"], pos=prompt_n)
    for name, records in phases.items():
        result[name] = dict(batches=len(records), bindings=sum(not r["reused"] for r in records),
                            max_live=max(records, key=lambda r: r["live"]),
                            max_assigned=max(records, key=lambda r: r["assigned"]),
                            max_reserved=max(r["reserved"] for r in records))
    return result


def kv_growth(log, ctx, prompt_n, predicted_n):
    arenas, growth, released = {}, [], {}
    for line in log.splitlines():
        if not line.startswith("probe: kv "):
            continue
        _, _, kind, *fields = line.split()
        if kind == "reserve":
            idx, rows, page, size, tensors = map(int, fields)
            if idx not in (0, 1) or idx in arenas or rows != ctx or tensors != (10 if idx else 20):
                raise ValueError("invalid KV arena")
            if page <= 0 or size <= 0 or size % page:
                raise ValueError("invalid KV granularity")
            arenas[idx] = dict(page=page, virtual=size, tensors=tensors)
        elif kind == "grow":
            pos, end, kv, index = map(int, fields)
            prev = growth[-1]["end"] if growth else 0
            if len(arenas) != 2 or released or not 0 <= pos <= prev < end or end != min(prev+8192, ctx):
                raise ValueError("unexpected KV growth")
            for i, key, size in [(0, "kv", kv), (1, "index", index)]:
                if size % arenas[i]["page"] or not 0 < size <= arenas[i]["virtual"] or (growth and size < growth[-1][key]):
                    raise ValueError("invalid KV footprint")
            growth.append(dict(pos=pos, end=end, kv=kv, index=index))
        elif kind == "free":
            tensors, size = map(int, fields)
            if tensors in released:
                raise ValueError("duplicate KV release")
            released[tensors] = size
        else:
            raise ValueError("unknown KV event")
    used = prompt_n + predicted_n - 1
    if not growth or growth[-1]["end"] != min((used+8191)//8192*8192, ctx) or used > ctx:
        raise ValueError("incomplete KV growth")
    if released != {20: growth[-1]["kv"], 10: growth[-1]["index"]}:
        raise ValueError("incomplete KV teardown")
    return dict(attention=arenas[0], indexer=arenas[1], growth=growth)


def replay(path, binary, row, log, loans):
    if row["static"] != 0 or row["settings"]["speculative"] != "none":
        raise ValueError("expected fully dynamic plain decoding")
    trace = path / "routes.bin"
    steps = row["predicted_n"]-1
    samples = [int(s.split()[7]) for s in log.splitlines() if s.startswith("probe: sample ")]
    lookups, = re.findall(r"^ram: demand=1 layers=(\d+) uploads=", log, re.M)
    fixed = sum(samples[1:]) + row.get("victim", {}).get("restored", 0)
    scratch = row["scratch"]
    freed = scratch["prefill"]["max_reserved"] - scratch["decode"]["max_reserved"]
    if any(loan <= 0 or loan*2**20 > freed for loan in loans):
        raise ValueError("loan exceeds released scratch")
    prefix = None
    runs = []
    for loan in [0, *loans]:
        for half in (128, 64, 32, 16, 0):
            cmd = [binary, trace, str(row["cache_mib"]), str(half), str(steps), str(loan)]
            sim = json.loads(subprocess.check_output(cmd))
            if sim["lookups"] != int(lookups) or sim["steps"] != steps:
                raise ValueError("incomplete cache trace")
            if half == 128:
                if not loan:
                    if sim["uploads_bytes"] != row["uploads_bytes"] or sim["decode_bytes"] != fixed:
                        raise ValueError("baseline replay differs from live cache fills")
                    prefix = sim["uploads_bytes"] - fixed
                if sim["uploads_bytes"] - sim["decode_bytes"] != prefix:
                    raise ValueError("loan changed prefill")
            runs.append(sim)
    return dict(session=row["session"], trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                live_decode_bytes=fixed, live_uploads_bytes=row["uploads_bytes"], simulation=runs)


def victim_summary(log, row):
    opened, = re.findall(r"^probe: victim open (\d+) (\d+) (\d+)$", log, re.M)
    credit, capacity, available = map(int, opened)
    trim = row["scratch"]["trim"]
    if credit != trim["before"] - trim["after"] or not 0 < capacity <= credit or available-capacity < row["reserve_mib"]*2**20:
        raise ValueError("invalid victim budget")
    release, = re.finditer(r"^probe: victim free (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)$", log, re.M)
    reason = release[1]
    size, written, served, hits, received = map(int, release.groups()[1:])
    if size != capacity or reason not in ("kv", "scratch", "teardown"):
        raise ValueError("invalid victim release")
    batches = re.findall(r"^probe: sample .+$", log, re.M)
    active = len(re.findall(r"^probe: sample ", log[:release.start()], re.M))-1
    steps = row["predicted_n"]-1
    if not 0 < active <= steps or len(batches) != steps+1:
        raise ValueError("incomplete victim window")
    growth = [e for e in row["kv"]["growth"] if e["pos"] > row["prompt_n"]]
    if reason == "kv":
        if not growth or growth[0]["pos"] != row["prompt_n"]+active or log.index(
                f"probe: kv grow {growth[0]['pos']} ") < release.end():
            raise ValueError("loan retained across KV growth")
    elif reason == "teardown" and (growth or active != steps):
        raise ValueError("unexpected victim lifetime")
    transfers = [int(s.split()[7]) for s in batches[1:]]
    if received != sum(transfers[:active]):
        raise ValueError("victim misses disagree with forwarded H2D bytes")
    return dict(capacity=capacity, free_before=available, reason=reason, steps=active, saved=written,
                restored=served, hits=hits, active_h2d=received, decode_h2d=sum(transfers),
                decode_logical=sum(transfers)+served)


def victim_pair(control, path, row):
    comparison = long_logits.compare(control, path)
    base = long_logits.audit_session(control)
    if base["backend_sha256"] != row["backend_sha256"] or base["projected_mib"] != row["projected_mib"]:
        raise ValueError("different backend or projected VRAM")
    stats = row["victim"]
    steps = stats["steps"]
    if comparison["different_rows"] or comparison["common_sampled_ids"] != row["predicted_n"] or base["predicted_n"] != row["predicted_n"]:
        raise ValueError("need a full matched control for a paired victim comparison")
    log = (control / "server.log").read_text()
    transfers = [int(s.split()[7]) for s in log.splitlines() if s.startswith("probe: sample ")][1:]
    if ("probe: victim " in log or row["uploads_bytes"] != base["uploads_bytes"] or
            sum(transfers) != stats["decode_logical"] or sum(transfers[:steps]) != stats["active_h2d"]+stats["restored"]):
        raise ValueError("control traffic differs from logical victim fills")
    stats.update(control=base["session"], control_active_h2d=sum(transfers[:steps]),
                 control_after_h2d=sum(transfers[steps:]), matched_logits=comparison["compared_rows"])


def report(path, binary=None, loans=()):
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
    if "probe: kv " in log:
        result["kv"] = kv_growth(log, row["ctx"], row["prompt_n"], row["predicted_n"])
        result["free_mib"] = row["free_mib"]
    if "probe: victim " in log:
        result["victim"] = victim_summary(log, result)
    if binary:
        return replay(path, binary, result, log, loans)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--replay", type=Path, help="cache-replay executable; emit audited trace simulations")
    parser.add_argument("--loan", type=int, action="append", default=[], help="simulate a decode-only loan in MiB")
    parser.add_argument("--victim-control", type=Path, help="require matching logits and cache traffic vs this session")
    args = parser.parse_args()
    if args.loan and not args.replay:
        parser.error("--loan requires --replay")
    if args.victim_control and args.replay:
        parser.error("run replay and paired comparison separately")
    for session in args.sessions:
        result = report(session, args.replay, args.loan)
        if args.victim_control:
            victim_pair(args.victim_control, session, result)
        print(json.dumps(result, separators=(",", ":")))
