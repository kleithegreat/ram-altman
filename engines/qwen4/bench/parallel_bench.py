#!/usr/bin/env python3
"""Measure serial vs overlapping HTTP streams on one warm server. See docs/archive/parallel.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bench import repo_session as repo
from engines.qwen4.bench.serve_agent import TOOL, digest, server
from bench.serve_memory import delta, snapshot
from tools.chat_bench import fetch
from engines.qwen4.bench.prime_slots import prime

FILES_REV = "378506f50257452baaf02b022babce8ddf853a10"
FILES = ["tools/chat_bench.py", "bench/serve_agent.py", "bench/agent_report.py", "bench/serve_smoke.py"]
TAGS = ["copper-119", "violet-582", "silver-315", "amber-427"]
ORDER = ["initial", "warm", "serial1", "parallel1", "parallel2", "serial2", "check"]
TESTS = ("Write detailed Python unit tests for this file. Include realistic fixtures, tricky edge cases "
         "and explanations of all assertions. Return at least 12 complete tests.")
STATS = ("Write a standalone Python 3.11 module for our benchmark reports. Return only Python source, no "
         "markdown, tools or test runner. Use only the standard library. Implement summarize(values) as a "
         "drop-in replacement for stats(values) in tools/chat_bench.py. Document the metric and include type "
         "hints. Support unsorted iterables including generators, floats, negative values, zeros, duplicates "
         "and None. Do not modify caller data. Match all field names, percentile interpolation and empty-input "
         "behavior exactly.")


def history():
    branch = []

    def replay(label, messages):
        if label == "code":
            branch.extend(messages[:-1])
        text = json.dumps(repo.ANSWERS.get(label), separators=(",", ":"))
        return dict(role="assistant", content=text, reasoning_content=""), "stop"

    repo.conversation(repo.load(), replay, code=True)
    return branch


def requests(workload, slots):
    if slots not in (2, 4) or (workload != "files" and slots != 2):
        raise ValueError("use two slots, or four with --workload files")
    branch = history() if workload != "files" else []
    bodies = []
    for i in range(slots):
        body = dict(model="qwen4", id_slot=i, stream=True, stream_options={"include_usage": True},
                    temperature=1.0, top_p=.95, top_k=20, min_p=0, seed=42, reasoning_effort="high", max_tokens=512)
        intro = f"Your project code is {TAGS[i]}. "
        if workload == "full" or (workload == "mixed" and i == 0):
            body["tools"] = [TOOL]
            body["messages"] = branch + [repo.user(intro + "Keep this for later tasks. Return just the project code.")]
        else:
            text = subprocess.check_output(["git", "show", f"{FILES_REV}:{FILES[i]}"]).decode()
            body["messages"] = [repo.user(intro + f"Inspect this Python file {FILES[i]} for later tasks:\n"
                                         f"{text}\nReturn just your project code.")]
        bodies.append(body)
    return bodies


def payload(path, workload, label, i, body):
    if label == "initial":
        return body
    initial = json.loads((path / f"initial-{i}.json").read_bytes())["response"]
    reply = dict(role="assistant", content=initial["content"], reasoning_content=initial["reasoning"])
    prompt = [repo.CODE, STATS][i] if workload == "full" else TESTS
    if label == "check":
        prompt = "Which project code did I give you? Return only the code."
    return dict(body, messages=body["messages"] + [reply, repo.user(prompt)])


def run(args):
    with server(args) as (pid, props, cmd, _):
        slots = props["total_slots"]
        bodies = requests(args.workload, slots)
        (args.out / "props.json").write_text(json.dumps(props))
        (args.out / "command.json").write_text(json.dumps(cmd))
        if args.prime:
            before = snapshot(pid)
            meta = prime(args.base_url.removesuffix("/v1"), bodies)
            meta.update(delta(before, snapshot(pid)))
            (args.out / "prime.json").write_text(json.dumps(meta))
            print(f"primed {meta['prefix_n']} positions in {meta['elapsed_ms']/1000:.2f}s", file=sys.stderr)

        def send(i):
            request = payload(args.out, args.workload, label, i, bodies[i])
            data = json.dumps(request).encode()
            if gate:
                gate.wait()
            start = time.perf_counter()
            response = fetch(args, data, {"Content-Type": "application/json", "Accept": "text/event-stream"})
            record = dict(start=start, stop=time.perf_counter(), request=request, response=response)
            (args.out / f"{label}-{i}.json").write_text(json.dumps(record))

        with ThreadPoolExecutor(slots) as pool, (args.out / "reads.jsonl").open("w") as reads:
            for label in ORDER:
                print(f"{args.out}: {label}", file=sys.stderr)
                gate = None if label.startswith("serial") else threading.Barrier(slots, timeout=30)
                before = snapshot(pid)
                if gate:
                    list(pool.map(send, range(slots)))
                else:
                    for i in range(slots):
                        send(i)
                print(json.dumps([label, delta(before, snapshot(pid))["read_bytes"]]), file=reads, flush=True)


def configuration(path, props, log, check, cmd=None):
    slots = props["total_slots"]
    settings = props["default_generation_settings"]
    ctx = settings["n_ctx"]
    check(f"n_slots = {slots}, n_ctx_slot = {ctx}, kv_unified = 'false'" in log, "slot allocation")
    check(settings["params"]["speculative.types"] == "none" and "IQ3_XXS" in props["model_path"], "model")
    plan = re.search(r"ram: ctx=(\d+) K=f16 V=f16 static=(\w+) free=(\d+)", log)
    cache = re.search(r"ram: expert cache=(\d+) MiB, projected total=(\d+)", log)
    config = re.search(r"ram: batch=(\d+) ubatch=(\d+) checkpoints=(\d+) min_step=(\d+) readahead=(\w+)", log)
    limits = re.search(r"ram: cache_max_batch=(\d+) offload_min_batch=(\d+)", log)
    shutdown = re.search(r"ram: demand=1 layers=\d+ uploads=(\d+) bytes hints=(\d+)", log)
    check(plan and cache and config and limits and shutdown and int(plan[1]) == ctx*slots, "plan or shutdown")
    layers = plan[2]
    if layers == "manual":
        if cmd is None:
            cmd = json.loads((path / "command.json").read_bytes())
        layers = 40 - int(cmd[cmd.index("--n-cpu-moe")+1])
    return dict(slots=slots, ctx_per_slot=ctx,
               revision=Path(props["model_path"]).parent.name, build=props["build_info"],
               template_sha256=digest(props["chat_template"].encode()), static=int(layers),
               plan_free_mib=int(plan[3]), cache_mib=int(cache[1]), projected_mib=int(cache[2]),
               batch=int(config[1]), ubatch=int(config[2]), checkpoints=int(config[3]), min_step=int(config[4]),
               readahead=config[5], cache_max_batch=int(limits[1]), offload_min_batch=int(limits[2]),
               uploads_bytes=int(shutdown[1]), hint_calls=int(shutdown[2]))


def events(log, check):
    releases = re.findall(r" I slot +release: id +(\d+) \| task \d+ \| stop processing: n_tokens = (\d+), truncated = (\d+)", log)
    evals = re.findall(r" I slot +print_timing: id +(\d+) \| task \d+ \|\s+(prompt )?eval time =\s+([\d.]+) ms /\s+(\d+) tokens", log)
    check(len(evals) == 2*len(releases), "evaluation count")
    return releases, evals


def verify_turn(check, label, i, r, releases, evals):
    t, u = r["server_timings"], r["usage"]
    n, prompt, cached = t["predicted_n"], t["prompt_n"], t["cache_n"]
    check(n == u["completion_tokens"] and cached + prompt == u["prompt_tokens"]
          and cached == u["prompt_tokens_details"]["cached_tokens"], f"{label} usage")
    check((str(i), str(cached+prompt+n-1), "0") in releases, f"{label} release")
    for phase in ("prompt", "predicted"):
        matches = [(ms, count) for slot, prefix, ms, count in evals
                   if slot == str(i) and bool(prefix) == (phase == "prompt")]
        check(len(matches) == 1 and int(matches[0][1]) == t[phase+"_n"]
              and abs(float(matches[0][0])-t[phase+"_ms"]) <= .0051, f"{label} {phase} timings")
    return n, prompt, cached


def report(path, workload):
    props = json.loads((path / "props.json").read_bytes())
    slots = props["total_slots"]
    bodies = requests(workload, slots)
    log = (path / "server.log").read_text()

    def check(ok, message):
        if not ok:
            raise ValueError(f"{path}: {message}")

    row = dict(session=path.name, workload=workload, **configuration(path, props, log, check))
    reads = path / "reads.jsonl"
    if reads.exists():
        counts = list(map(json.loads, reads.read_bytes().splitlines()))
        check([k for k, _ in counts] == ORDER and all(v >= 0 for _, v in counts), "read counters")
        row["read_bytes"] = dict(counts)
    releases, evals = events(log, check)
    if (path / "prime.json").exists():
        row["prime"] = json.loads((path / "prime.json").read_bytes())
        size = row["prime"]["prefix_n"]
        elapsed = row["prime"]["elapsed_ms"]
        check(workload == "full" and size >= 1024 and re.fullmatch("[0-9a-f]{64}", row["prime"]["prefix_sha256"]),
              "prefix")
        check(max(float(ms) for _, _, ms, _ in evals[:4]) <= elapsed, "prefix duration")
        check(sorted(releases[:2]) == [("0", str(size), "0"), ("1", str(size), "0")], "prefix release")
        releases = releases[2:]
        evals = evals[4:]
    check(len(releases) == len(ORDER)*slots, "release count")
    previous = 0
    for turn, label in enumerate(ORDER):
        records = []
        for i, body in enumerate(bodies):
            rec = json.loads((path / f"{label}-{i}.json").read_bytes())
            check(rec["request"] == payload(path, workload, label, i, body), f"{label} slot {i} request")
            r = rec["response"]
            c = r["client"]
            lo, hi = turn*slots, (turn+1)*slots
            n, prompt, cached = verify_turn(check, label, i, r, releases[lo:hi], evals[2*lo:2*hi])
            start, stop = rec["start"], rec["stop"]
            check(start >= previous and 0 < c["first_output_ms"] <= c["last_output_ms"] <= c["elapsed_ms"]
                  <= 1000*(stop-start) < c["elapsed_ms"] + 500 and not r["tool_calls"], f"{label} response")
            if label in ("initial", "check"):
                check([tag for tag in TAGS if tag in r["content"]] == [TAGS[i]], f"{label} identifier")
                if label == "initial":
                    check(cached == row.get("prime", {}).get("prefix_n", 0), "initial cache reuse")
                    if "prime" in row:
                        check(prompt+cached == row["prime"]["prompt_n"][i], "rendered token count")
            else:
                check(n == 512 and r["finish_reason"] == "length" and cached > 0, f"{label} budget")
                if label != "warm":
                    check(prompt == 4, f"{label} replay")
            records.append(rec)
        start, previous = min(x["start"] for x in records), max(x["stop"] for x in records)
        clients = [x["response"]["client"] for x in records]
        overlap = min(1000*x["start"]+c["last_output_ms"] for x, c in zip(records, clients)) - max(
            1000*x["start"]+c["first_output_ms"] for x, c in zip(records, clients))
        if label.startswith("serial"):
            check(all(a["stop"] <= b["start"] for a, b in zip(records, records[1:])), "serial overlap")
        if label.startswith("parallel"):
            check(overlap > 0, "no simultaneous output")
        replies = [x["response"] for x in records]
        row[label] = dict(wall_ms=round(1000*(previous-start), 3), overlap_ms=round(max(0, overlap), 3),
                          first_ms=[c["first_output_ms"] for c in clients],
                          content_ms=[c["first_content_ms"] for c in clients],
                          p95_gap_ms=[c["output_gap_ms"]["p95"] for c in clients],
                          finish=[r["finish_reason"] for r in replies],
                          request_sha256=[digest(json.dumps(x["request"], sort_keys=True).encode()) for x in records],
                          text_sha256=[digest(json.dumps([r["reasoning"], r["content"]]).encode()) for r in replies],
                          **{k: [r["server_timings"][k] for r in replies]
                             for k in ("cache_n", "prompt_n", "predicted_n", "predicted_ms")})
    row["load_ms"] = round(row.get("prime", {}).get("elapsed_ms", 0) + row["initial"]["wall_ms"], 3)
    for mode in ("serial", "parallel"):
        turns = [row[mode + str(i)] for i in (1, 2)]
        row[mode + "_wall_tps"] = 1000*sum(sum(t["predicted_n"]) for t in turns)/sum(t["wall_ms"] for t in turns)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18087)
    parser.add_argument("--server", default="build/server/bin/ram-server")
    parser.add_argument("--workload", choices=["files", "mixed", "full"], default="full")
    parser.add_argument("--prime", action="store_true", help="prefill the common repository prefix once")
    parser.add_argument("--report", action="store_true", help="audit a saved session only")
    parser.add_argument("out", type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.prime and args.workload != "full":
        parser.error("--prime needs the full workload")
    if not args.report:
        run(args)
    print(json.dumps(report(args.out, args.workload), separators=(",", ":")))
