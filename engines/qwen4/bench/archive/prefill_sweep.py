#!/usr/bin/env python3
"""Compare first-sample logits and observed MoE routes across placements. See docs/archive/decode.md."""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from engines.qwen4.bench.parallel_bench import configuration, events, verify_turn
from engines.qwen4.bench.serve_agent import TOOL, digest, repo_session, server
from bench.serve_memory import delta, snapshot
from engines.qwen4.bench.prime_slots import call, render

PLACEMENTS = [(30, 1449), (40, 4605)]
WIDTHS = [17] + [i for i in range(1, 33) if i != 17]


def request(width):
    # Leave the reproducer intact; vary only the tail of the user message for other widths.
    text = repo_session.CODE if width == 17 else repo_session.CODE.split("Sessions may")[0].rstrip() + " x" * (width + 2)
    return dict(model="qwen4", messages=[repo_session.user(text)], tools=[TOOL], seed=42,
                max_tokens=1, reasoning_effort="high", temperature=1, top_p=.95, top_k=20,
                min_p=0, stream=False, cache_prompt=False)


def collect(args, host, cache):
    path = args.out / f"host{host}"
    os.environ.update(GGML_OP_OFFLOAD_MIN_BATCH=str(args.offload), RAM_CACHE_MAX_BATCH=str(args.lookup))
    if args.timing:
        if any(k in os.environ for k in ("LD_PRELOAD", "RAM_PROBE_LOGITS", "LLAMA_MOE_CACHE_TRACE")):
            raise ValueError("unset profiling and tracing options for timing")
    else:
        os.environ.update(LD_PRELOAD=str(args.probe.resolve(strict=True)),
                          RAM_PROBE_LOGITS=str((path / "logits.bin").resolve()))
    options = ["--n-cpu-moe", str(host), "--moe-cache-mib", str(cache)]
    root = f"http://127.0.0.1:{args.port}"
    with server(SimpleNamespace(out=path, server=args.server, options=options, port=args.port)) as (pid, props, cmd, _):
        (path / "meta.json").write_text(json.dumps(dict(props=props, command=cmd)))
        for width in WIDTHS:
            body = request(width)
            ids = render(root, body)
            if len(ids) != 416 + width:
                raise ValueError(f"width {width}: got {len(ids)} rendered tokens")
            record = dict(body=body, ids=ids)
            if args.timing:
                record["before"] = snapshot(pid)
                start = time.perf_counter()
            record["reply"] = call(root, "/v1/chat/completions", body)
            if args.timing:
                record.update(elapsed_ms=1000*(time.perf_counter()-start), after=snapshot(pid))
            (path / f"{width}.json").write_text(json.dumps(record))


def session(path, host, cache):
    def check(ok, what):
        if not ok:
            raise ValueError(f"{path}: {what}")

    meta = json.loads((path / "meta.json").read_bytes())
    log = (path / "server.log").read_text()
    config = configuration(path, meta["props"], log, check, meta["command"])
    check(config["static"] == 40-host and config["cache_mib"] == cache and config["slots"] == 1
          and config["batch"] == config["ubatch"] == 256 and config["ctx_per_slot"] == 65536, "plan")
    return config, log, check


def timing(path, host, cache):
    config, log, check = session(path, host, cache)
    releases, evals = events(log, check)
    check("probe:" not in log and len(releases) == len(WIDTHS), "instrumented or incomplete timing")
    turns, ids = [], []
    for i, width in enumerate(WIDTHS):
        rec = json.loads((path / f"{width}.json").read_bytes())
        reply = rec["reply"]
        t = reply["timings"]
        check(rec["body"] == request(width) and len(rec["ids"]) == t["prompt_n"] == 416+width
              and t["predicted_n"] == 1 and not t["cache_n"] and 0 < t["prompt_ms"] <= rec["elapsed_ms"],
              f"timing {width}")
        verify_turn(check, str(width), 0, dict(server_timings=t, usage=reply["usage"]),
                    releases[i:i+1], evals[2*i:2*i+2])
        ids.append(rec["ids"])
        turns.append(dict(width=width, prompt_ms=t["prompt_ms"], elapsed_ms=round(rec["elapsed_ms"], 3),
                          swap_kib=rec["after"]["swap_kib"], **delta(rec["before"], rec["after"])))
    return dict(session=path.parent.name, **config, prompts_sha256=digest(json.dumps(ids).encode()), turns=turns)


def read(path, host, cache):
    config, log, check = session(path, host, cache)
    records = re.findall(r"^probe: (.*)$", log, re.M)
    # Drop model warm-up, then require exactly four batches, one logit row and one sample per chat.
    start = next((i for i, line in enumerate(records) if line.startswith("batch 0 ") and len(line.split()) == 163), None)
    check(start is not None, "missing initial batch (check LD_PRELOAD)")
    records = records[start:]
    check(len(records) == 6*len(WIDTHS), "probe records")
    with (path / "logits.bin").open("rb") as f:
        for i, width in enumerate(WIDTHS):
            rec = json.loads((path / f"{width}.json").read_bytes())
            usage = rec["reply"]["usage"]
            check(rec["body"] == request(width) and len(rec["ids"]) == 416+width and usage["completion_tokens"] == 1
                  and usage["prompt_tokens"] == 416+width and usage["prompt_tokens_details"]["cached_tokens"] == 0,
                  f"request {width}")
            lines = records[i*6:i*6+6]
            offset, paths = 0, []
            for line, n in zip(lines, [160, width, 252, 4]):
                label, pos, route, *ids = line.split()
                check(label == "batch" and int(pos) == offset and len(ids) == n
                      and list(map(int, ids)) == rec["ids"][offset:offset+n], f"batch {width} at {offset}")
                pairs = re.findall(r"([LCG])(\d+)", route)
                check([int(layer) for _, layer in pairs] == list(range(40)), f"layer order {width}")
                paths.append("".join(kind for kind, _ in pairs))
                offset += n
            bulk = "G"*39 + ("C" if host == 40 else "G")
            check(paths[0] == paths[2] == bulk and paths[3] == "L"*host + "G"*(40-host), "outer routes")
            check(lines[4] == "logits 248320" and lines[5].startswith("sample "), "sample")
            logits = array("f")
            logits.fromfile(f, 248320)
            check(all(map(math.isfinite, logits)), "non-finite logits")
            yield config, rec["ids"], paths, logits, int(lines[5].split()[1])
        check(not f.read(1), "extra logits")


def compare(out):
    runs = [read(out / f"host{h}", h, c) for h, c in PLACEMENTS]
    for width, a, b in zip(WIDTHS, *runs, strict=True):
        config, ids, routes, x, first = a
        other, ids2, routes2, y, second = b
        limits = ("offload_min_batch", "cache_max_batch")
        if ids != ids2 or any(config[k] != other[k] for k in (*limits, "build", "revision", "template_sha256")):
            raise ValueError(f"mismatched inputs at {width}")
        same = x.tobytes() == y.tobytes()
        diff = 0 if same else max(abs(u-v) for u, v in zip(x, y))
        if same and first != second:
            raise ValueError(f"different samples from identical logits at {width}")
        yield dict(limits=[config[k] for k in limits], width=width, prompt_sha256=digest(json.dumps(ids).encode()),
                   routes=[routes[1], routes2[1]], logits_sha256=[digest(x), digest(y)],
                   identical=same, max_abs=diff, samples=[first, second])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server", default="build/server/bin/ram-server")
    p.add_argument("--probe", type=Path, default=Path("build/probe/lib/probe.so"))
    p.add_argument("--port", type=int, default=18087)
    p.add_argument("--offload", type=int, default=32)
    p.add_argument("--lookup", type=int, default=32)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--timing", action="store_true", help="time the same chats without the diagnostic probe")
    args = p.parse_args()
    if not args.audit:
        for host, cache in PLACEMENTS:
            collect(args, host, cache)
    if args.timing:
        rows = [timing(args.out / f"host{h}", h, c) for h, c in PLACEMENTS]
        if rows[0]["prompts_sha256"] != rows[1]["prompts_sha256"]:
            raise ValueError("prompt IDs differ across placements")
    else:
        rows = sorted(compare(args.out), key=lambda r: r["width"])
    for row in rows:
        print(json.dumps(row, separators=(",", ":")))
