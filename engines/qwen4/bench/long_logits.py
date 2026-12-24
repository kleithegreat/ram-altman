#!/usr/bin/env python3
"""Compare long_decode probe rows only while both servers have the same token history."""
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from .long_decode import audit_session
else:
    from long_decode import audit_session


def history(path, row):
    log = (path / "server.log").read_text()
    samples = [int(x) for x in re.findall(r"^probe: sample (\d+) ", log, re.M)]
    widths = re.findall(r"^probe: logits (\d+)$", log, re.M)
    n = row["predicted_n"]
    if len(samples) != n or len(widths) != n or len(set(widths)) != 1:
        raise ValueError(f"{path}: incomplete probe")
    vocab = int(widths[0])
    if not vocab or any(token >= vocab for token in samples):
        raise ValueError(f"{path}: invalid sampled ID or vocabulary")

    # Discard startup warm-ups preceding the last batch at position zero.
    batches = re.findall(r"^probe: batch (\d+) (\S+) (.+)$", log, re.M)
    start = max(i for i, (pos, _, _) in enumerate(batches) if pos == "0")
    tokens, layout = [], []
    for pos, routes, ids in batches[start:]:
        if int(pos) != len(tokens):
            raise ValueError(f"{path}: discontinuous batch at {pos}")
        tokens.extend(map(int, ids.split()))
        layout.append((int(pos), routes))
    prompt_n = row["prompt_n"]
    if len(tokens) != prompt_n + n - 1 or tokens[prompt_n:] != samples[:-1]:
        raise ValueError(f"{path}: decode inputs disagree with sampled IDs")
    return vocab, tokens[:prompt_n], layout, samples


def probe(path, row):
    record = history(path, row)
    if (path / "logits.bin").stat().st_size != row["predicted_n"] * record[0] * 4:
        raise ValueError(f"{path}: wrong logit byte count")
    return record


def route_counts(layout, end):
    groups = Counter()
    for i, (pos, route) in enumerate(layout):
        if pos >= end:
            break
        kinds = re.findall("[LCG]", route)
        if len(kinds) != 40 or route != "".join(f"{k}{j}" for j, k in enumerate(kinds)):
            raise ValueError(f"incomplete layer routes at {pos}")
        stop = layout[i+1][0] if i+1 < len(layout) else end
        groups[stop-pos, "".join(kinds)] += 1
    return [dict(width=w, routes=r, batches=n) for (w, r), n in groups.items()]


def compare(a, b, placement=False, *, substitute=None, allow_cap=False, width=False):
    left, right = audit_session(a), audit_session(b)
    matching = ("backend_sha256", "projected_mib") if placement else ("cache_mib", "static")
    if width:
        if placement or any(r["batch"] != r["ubatch"] for r in (left, right)) or left["batch"] == right["batch"]:
            raise ValueError("width comparison requires different equal batch/ubatch pairs at fixed placement")
        matching += ("backend_sha256",)
    else:
        matching += ("batch", "ubatch")
    if allow_cap:
        requests = [json.loads((path / "request.json").read_bytes())["request"] for path in (a, b)]
        for req in requests:
            req.pop("max_tokens")
        if requests[0] != requests[1]:
            raise ValueError("different request beyond max_tokens")
    elif left["request_sha256"] != right["request_sha256"]:
        raise ValueError("different request_sha256")
    for key in ("prompt_sha256", "prompt_n", "build", "revision", "template_sha256", "settings",
                "ctx", "k", "v", *matching):
        if left[key] != right[key]:
            raise ValueError(f"different {key}")
    if any(r["cache_n"] or r["truncated"] for r in (left, right)):
        raise ValueError("need fresh, untruncated sessions")
    vocab, prompt, layout, ids = probe(a, left)
    other_vocab, other_prompt, other_layout, other_ids = probe(b, right)
    if vocab != other_vocab or prompt != other_prompt:
        raise ValueError("different vocabulary size or rendered prompt IDs")
    common = next((i for i, pair in enumerate(zip(ids, other_ids)) if pair[0] != pair[1]), min(len(ids), len(other_ids)))
    count = min(common + 1, len(ids), len(other_ids))
    end = len(prompt) + count - 1

    def schedule(batches):
        return [(p, None if placement else r) for p, r in batches if p < end and (not width or p >= len(prompt))]

    if schedule(layout) != schedule(other_layout):
        raise ValueError("different batch boundaries or routes before divergence")

    first = None
    different = 0
    intervals = []
    if substitute is not None and not 0 <= substitute < count:
        raise ValueError("substitution outside matched history")
    hashes = [hashlib.sha256(), hashlib.sha256()]
    with (a / "logits.bin").open("rb") as fa, (b / "logits.bin").open("rb") as fb:
        for i in range(count):
            x, y = fa.read(vocab * 4), fb.read(vocab * 4)
            if i == substitute:
                substituted = hashes[0].copy()
                substituted.update(y)
            elif substitute is not None and i > substitute:
                substituted.update(x)
            hashes[0].update(x)
            hashes[1].update(y)
            if x == y:
                continue
            different += 1
            if not intervals or intervals[-1][1] != i:
                intervals.append([i, i+1])
            else:
                intervals[-1][1] = i+1
            if first is None:
                u, v = array("f", x), array("f", y)
                if not all(map(math.isfinite, u)) or not all(map(math.isfinite, v)):
                    raise ValueError(f"nonfinite logits at row {i}")
                first = dict(row=i, unequal_values=sum(l != r for l, r in zip(u, v)),
                             max_abs=max(abs(l-r) for l, r in zip(u, v)))
        extra = {}
        if substitute is not None:
            original = hashes[0].copy()
            while tail := fa.read(1 << 20):
                original.update(tail)
                substituted.update(tail)
            extra["offline_substitution"] = dict(row=substitute, left_sha256=original.hexdigest(),
                                                 left_with_right_row_sha256=substituted.hexdigest())
    arms = [dict(session=r["session"], backend_sha256=r["backend_sha256"],
                 predicted_n=r["predicted_n"], compared_logits_sha256=h.hexdigest())
            for r, h in zip((left, right), hashes)]
    if allow_cap:
        for arm, row in zip(arms, (left, right)):
            arm.update(max_tokens=row["max_tokens"], request_sha256=row["request_sha256"])
    if placement or width:
        for arm, row, batches, path in zip(arms, (left, right), (layout, other_layout), (a, b)):
            log = (path / "server.log").read_text()
            limits, = re.findall(r"^ram: cache_max_batch=(\d+) offload_min_batch=(\d+)$", log, re.M)
            arm.update(static=row["static"], cache_mib=row["cache_mib"], projected_mib=row["projected_mib"],
                       cache_max_batch=int(limits[0]), offload_min_batch=int(limits[1]), routes=route_counts(batches, end))
            if width:
                arm.update(batch=row["batch"], ubatch=row["ubatch"])
        if any(arms[0][k] != arms[1][k] for k in ("cache_max_batch", "offload_min_batch")):
            raise ValueError("different placement thresholds")
    return dict(request_sha256=None if allow_cap else left["request_sha256"], prompt_sha256=left["prompt_sha256"],
                prompt_n=len(prompt), vocab=vocab, common_sampled_ids=common, compared_rows=count,
                different_rows=different, different_ranges_half_open=intervals, first_difference=first, arms=arms, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--placement", action="store_true",
                        help="compare different routes at equal projected MiB with the same plugin")
    parser.add_argument("--width", action="store_true",
                        help="compare different prefill boundaries at fixed placement, plugin and decode routes")
    parser.add_argument("--allow-cap", action="store_true", help="allow only max_tokens to differ in the requests")
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.placement, allow_cap=args.allow_cap, width=args.width),
                     separators=(",", ":")))
