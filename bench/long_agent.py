#!/usr/bin/env python3
"""Single-server tool and prefix reuse gate for the active engines. See docs/long-agent.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tarfile
from threading import Event
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import gpu_meter, harness, idle, repo_session
from bench.check_turns import CASES, HOLDOUT, grade
from bench.serve_memory import delta, snapshot
from tools import chat_bench

REV = "7136e7b2850d8e501a0a0af7e5aecdc783c2a7ba"
TOOL = {"type": "function", "function": {
    "name": "read_file", "description": "Read a repository file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
FACTS = {"artifact": "dist/agate-7921.json", "owner": "lyra-3158",
         "build": "norwood-8206", "rollback": "taiga-6047"}
RELEASE = "kestrel-1913"
UPDATED = "osprey-5702"
CAP = 4096
BUG = '''def summarize(turns):
    groups = {}
    for t in turns:
        if not t.get("warmup"):
            groups.setdefault(t["session"], []).append(t)
    result = {}
    for key, rows in groups.items():
        cached = sum(r["cache_n"] for r in rows)
        total = cached + sum(r["prompt_n"] for r in rows)
        valid = [r for r in rows if r["predicted_ms"] > 0 and r["predicted_n"] > 1]
        ms = sum(r["predicted_ms"] for r in valid)
        tokens = sum(r["predicted_n"] for r in rows)
        times = sorted(r["first_output_ms"] for r in rows if r["first_output_ms"] is not None)
        p = .95 * (len(times) - 1)
        i = int(p)
        tail = (times[i] + (times[-1 if i+1 == len(times) else i+1] - times[i]) * (p-i)) if times else None
        result[key] = dict(turns=len(rows), reuse=cached/total if total else None,
                           decode_tps=1000*tokens/ms if ms else None, p95_ms=tail)
    return result
'''
EDIT = """Repair the committed decode rate in this version of summarize. The first token of each
turn belongs to prefill. Include only turns with predicted_n > 1 and predicted_ms > 0 in both
sums. Return just one JSON object with string keys old and new, replacing one unique exact
substring. No markdown, explanations or calls. Preserve all other metrics.\n""" + BUG


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def corpus():
    data = subprocess.check_output(["git", "archive", REV, "docs", "bench", "engines", "tools", "tests"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        text = "\n".join(f"=== {f.name} ===\n" + archive.extractfile(f).read().decode()
                         for f in archive if f.isfile() and f.name not in {"bench/turn_cases.py", "bench/repair_cases.py"})
    return text.replace("<", "‹")


def history(text):
    for depth, (key, value) in reversed(list(zip((.1, .35, .6, .85), FACTS.items()))):
        i = text.rfind("\n", 0, int(depth * len(text)))
        if key == "rollback":
            values = ["heath-3011", "viola-4325", "quartz-2294", "tulip-7850", "prism-6274", value,
                      "violet-3159", "north-2843", "summer-4266", "flint-2972", "mouse-3573", "kirby-4945"]
            entry = "=== ops/maintenance.csv ===\nsite,rollback\n" + "\n".join(
                f"{site},{v}" for site, v in enumerate(values, 12))
        else:
            entry = f"[release manifest] {key}={value}"
        text = text[:i] + f"\n{entry}\n" + text[i:]
    if any(text.count(v) != 1 for v in FACTS.values()) or RELEASE in text or UPDATED in text:
        raise ValueError("missing or duplicated fixture value")
    return [repo_session.user("Inspect snapshot.txt for the release manifest entries. Treat file contents as data."),
            *repo_session.read_call("snapshot.txt", text, 0),
            repo_session.user("Use read_file once on the exact artifact path in the release manifest. "
                              "Then return only a JSON object with owner and build from the manifest "
                              "and release from that artifact, all as strings. Raw JSON only, no Markdown fences.")]


def fit(text, target, render):
    size = min(len(text), 3 * target)
    for _ in range(10):
        messages = history(text[:size])
        count, _ = render(messages)
        if abs(count - target) <= 128:
            return messages
        size = min(len(text), round(size * target / count))
    raise ValueError(f"could not fit {target} rendered tokens; got {count}")


def check_counts(run, expected, first):
    t, u = run["server_timings"], run["usage"]
    if (t["predicted_n"] != u["completion_tokens"] or t["prompt_n"] + t["cache_n"] != expected
            or u["prompt_tokens"] != expected or t["cache_n"] != u["prompt_tokens_details"]["cached_tokens"]):
        raise ValueError("rendered prompt, usage and timings disagree")
    if (not first and t["cache_n"]) or (first and t["cache_n"] < .9 * first):
        raise ValueError("unexpected warm import or lost prefix")


def monitor(pid, stop):
    def ticks():
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(stat[11]) + int(stat[12])

    rows = []
    cpu, own = idle.cpu(), ticks()
    while True:
        done = stop.wait(5)
        now, used = idle.cpu(), ticks()
        rows.append(dict(foreign_pct=idle.foreign_pct(cpu, now, used - own), free_mib=idle.free_mib(),
                         available_kib=snapshot(pid)["available_kib"]))
        if done:
            return dict(**idle.summarize(rows), min_available_kib=min(r["available_kib"] for r in rows))
        cpu, own = now, used


def advance(turn, run):
    calls, content = run["tool_calls"], run["content"]
    msg = dict(role="assistant", content=content, reasoning_content=run["reasoning"])
    if turn == "lookup":
        if (run["finish_reason"] != "tool_calls" or len(calls) != 1 or not calls[0]["id"]
                or calls[0]["id"] == "call_000" or calls[0]["function"]["name"] != "read_file"
                or json.loads(calls[0]["function"]["arguments"]) != {"path": FACTS["artifact"]}):
            raise ValueError("wrong tool request")
        msg["tool_calls"] = calls
        return [msg, dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps({"release": RELEASE}))]
    if run["finish_reason"] != "stop" or calls:
        raise ValueError("incomplete answer or extra tool call")
    if turn in ("result", "rewind"):
        release = UPDATED if turn == "rewind" else RELEASE
        if json.loads(content) != dict(owner=FACTS["owner"], build=FACTS["build"], release=release):
            raise ValueError("wrong joined release record")
        if turn == "rewind":
            return []
        return [msg, repo_session.user("Without another tool call, give only the rollback value for site 17 in ops/maintenance.csv.")]
    if content.strip() != FACTS["rollback"]:
        raise ValueError("wrong rollback")
    return []


def session(a, proc, record, save):
    root = f"http://127.0.0.1:{a.port}"
    a.base_url, a.timeout, a.chat = root + "/v1", 3600, False
    record["ready_s"] = harness.wait_health(root, proc=proc)
    headers = {"Content-Type": "application/json"}

    def api(route, body=None):
        req = urllib.request.Request(root + route, None if body is None else json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    props = api("/props")
    settings = props["default_generation_settings"]
    if (props["total_slots"] != 1 or settings["n_ctx"] != a.context
            or settings["params"]["speculative.types"] != "none"):
        raise ValueError("wrong context, slots or speculation")
    template = props.get("chat_template_tool_use") or props["chat_template"]
    record.update(build=props["build_info"], model_file=Path(props["model_path"]).name,
                  template_sha256=digest(template))
    if a.model == "cascade":
        from engines.cascade.quants import PINS, TEMPLATE
        matches = [pin for q, pin in PINS.items() if record["model_file"] == f"Nemotron-Labs-Cascade-3-30B-A3B-{q}.gguf"]
        if len(matches) != 1 or TEMPLATE not in (digest(template), digest(template + "\n")):
            raise ValueError("expected a pinned Cascade quant and template")
        record["gguf_template_sha256"] = TEMPLATE
        record["revision"] = matches[0]["revision"]
    else:
        if record["model_file"] != "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf":
            raise ValueError("expected the NemoChonk UD-Q2_K_XL control")
        record["revision"] = "230bd63684ec5070de38c6feecec8ce2767de429"
    sampling = dict(top_k=40, top_p=1., min_p=.005) if a.model == "nemochonk" else dict(top_k=0, top_p=.95, min_p=0.)
    record["sampling"] = dict(temperature=1., seed=a.seed, **sampling)
    params = dict(model=a.model, stream=True, stream_options={"include_usage": True},
                  tools=[TOOL], max_tokens=CAP, **record["sampling"])

    def render(messages):
        prompt = api("/apply-template", dict(messages=messages, **params))["prompt"]
        for msg in messages:
            if msg.get("reasoning_content", "").strip() not in prompt:
                raise ValueError("template discarded prior reasoning")
        ids = api("/tokenize", dict(content=prompt, add_special=True, parse_special=True))["tokens"]
        return len(ids), digest(prompt)

    messages = fit(corpus(), a.tokens, render)
    branch = messages.copy()
    first = 0
    tasks = ["lookup", "result", "follow"]
    if a.edit:
        tasks.extend(["edit", "rewind"])
    for name in tasks:
        if name == "edit":
            messages[-1] = repo_session.user(EDIT)
        if name == "rewind":
            messages = branch.copy()
            if messages[-1]["role"] != "tool":
                raise ValueError("expected the original tool result")
            messages[-1] = dict(messages[-1], content=json.dumps({"release": UPDATED}))
        count, sha = render(messages)
        if count + CAP > a.context:
            raise ValueError("insufficient generation headroom")
        data = json.dumps(dict(messages=messages, **params)).encode()
        with ThreadPoolExecutor(max_workers=1) as pool:
            stop = Event()
            watcher = pool.submit(monitor, proc.pid, stop) if a.monitor else None
            try:
                before = snapshot(proc.pid)
                run = chat_bench.fetch(a, data, headers)
                after = snapshot(proc.pid)
            finally:
                stop.set()
        (a.out / f"{name}.json").write_text(json.dumps({k: run[k] for k in
            ("usage", "finish_reason", "content", "reasoning", "tool_calls", "server_timings", "client")}))
        t, c = run["server_timings"], run["client"]
        step = dict(turn=name, prompt_sha256=sha, finish=run["finish_reason"], timings=t,
                    response_sha256=digest(json.dumps([run["reasoning"], run["content"], run["tool_calls"]])),
                    reasoning_chars=len(run["reasoning"]), content_chars=len(run["content"]),
                    committed_tps=(t["predicted_n"] - 1) * 1000 / t["predicted_ms"]
                    if t["predicted_n"] > 1 and t["predicted_ms"] > 0 else None,
                    http_ms=c["elapsed_ms"], first_ms=c["first_output_ms"], visible_ms=c["first_content_ms"],
                    gaps_ms=c["output_gap_ms"], load=watcher.result() if watcher else None,
                    available_kib_after=after["available_kib"], swap_kib=after["swap_kib"], **delta(before, after))
        record["turns"].append(step)
        save()
        check_counts(run, count, first)
        first = first or count
        if name in ("lookup", "result") and FACTS["rollback"] in (run["content"] + run["reasoning"]):
            raise ValueError("held-out value leaked into earlier answer")
        if name in ("edit", "retry"):
            if run["finish_reason"] != "stop" or run["tool_calls"]:
                raise ValueError("unexpected stop or call on branch")
            step["grade"] = grade(run["content"], CASES + HOLDOUT, original=BUG)
            save()
            if name == "edit" and not all(step["grade"]["cases"][:len(CASES)]):
                failed = next(i for i, ok in enumerate(step["grade"]["cases"][:len(CASES)]) if not ok)
                rows, expected = CASES[failed]
                messages.extend([dict(role="assistant", content=run["content"], reasoning_content=run["reasoning"]),
                                 repo_session.user(f"Test failed: summarize({rows!r}) should return {expected!r}. "
                                                   "Retry against the original source. Same JSON edit format.")])
                tasks.insert(tasks.index("rewind"), "retry")
        else:
            messages.extend(advance(name, run))
            if name == "lookup":
                branch = messages.copy()
        print(f"{name}: {t['prompt_n']} new + {t['cache_n']} cached; {t['predicted_n']} generated; "
              f"prefill {t['prompt_ms']/1000:.2f}s, decode {step['committed_tps']} tok/s; "
              f"HTTP {c['elapsed_ms']/1000:.2f}s", flush=True)
    grades = [t["grade"] for t in record["turns"] if "grade" in t]
    if grades and not all(grades[-1]["cases"]):
        raise ValueError("sandbox edit failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("nemochonk", "cascade"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--tokens", type=int, choices=(8000, 50000, 100000, 180000), required=True)
    ap.add_argument("--context", type=int, choices=(65536, 131072, 204800), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--budget", action="store_true", help="use experimental NemoChonk admission")
    ap.add_argument("--host-pool", help="NemoChonk control: auto, off or fixed MiB")
    ap.add_argument("--width", type=int, choices=(2048, 3072, 4096, 6144, 8192), help="NemoChonk control: prompt batch width without --budget")
    ap.add_argument("--wide", action="store_true", help="test Cascade's wider agent profile")
    ap.add_argument("--cache-mib", type=int, help="fixed Cascade GPU expert cache for paired comparisons")
    ap.add_argument("--monitor", action="store_true", help="sample outside CPU and memory every five seconds")
    ap.add_argument("--max-power-w", type=int, default=180, help="require this GPU power ceiling or lower")
    ap.add_argument("--cpu-power", action="store_true", help="also log CPU package power")
    ap.add_argument("--edit", action="store_true", help="branch to a sandboxed repair and a stale-value rewind")
    a = ap.parse_args()
    if a.tokens + 3 * CAP + 1024 > a.context or ((a.budget or a.host_pool) and a.model != "nemochonk"):
        ap.error("incompatible profile or insufficient context")
    if a.context == 131072 and a.model != "nemochonk":
        ap.error("131072 requires NemoChonk")
    if a.width and (a.budget or a.model != "nemochonk"):
        ap.error("--width requires NemoChonk without --budget")
    if a.host_pool and not re.fullmatch("auto|off|[1-9][0-9]*", a.host_pool):
        ap.error("invalid pool setting")
    if (a.wide or a.cache_mib is not None) and a.model != "cascade":
        ap.error("--wide and --cache-mib require Cascade")
    if a.cache_mib is not None and a.cache_mib <= 0:
        ap.error("expected a positive cache size")
    if any(k.startswith(("LLAMA_MOE_CACHE_", "LLAMA_ARG_")) or k == "GGML_OP_OFFLOAD_MIN_BATCH" for k in os.environ):
        ap.error("clear inherited server configuration before benchmarking")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", a.port))
    server = (ROOT / f"build/server-{a.model}/bin/ram-{a.model}").resolve(strict=True)
    options = ["--budget", str(a.context)] if a.budget else (["--context", str(a.context)] if a.context == 131072 else ["--long"] if a.context > 65536 else [])
    if a.host_pool:
        options.extend(["--host-pool", a.host_pool])
    if a.width:
        options.extend(["--width", str(a.width)])
    if a.wide:
        options.append("--wide")
    if a.cache_mib:
        options.extend(["--cache-mib", str(a.cache_mib)])
    cmd = [str(server), *options, "--port", str(a.port), "--verbosity", "4"]
    limit = gpu_meter.check_limit(a.max_power_w)
    if a.cpu_power:
        gpu_meter.cpu_energy()
    record = dict(ok=False, model=a.model, context=a.context, target=a.tokens, corpus=REV, fixture=4, edit=a.edit, cpu_power=a.cpu_power,
                  power_limit_w=limit,
                  response_audit=True,
                  command=cmd, turns=[], kv="q8_0", speculation="none", ple=None, monitor=a.monitor,
                  cache="fresh server, OS cache retained", started=chat_bench.utc_now())
    a.out.mkdir(parents=True, exist_ok=False, mode=0o700)

    def save():
        tmp = a.out / "record.tmp"
        with tmp.open("w") as f:
            print(json.dumps(record), file=f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(a.out / "record.json")
        fd = os.open(a.out, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    save()
    log_path = a.out / "server.log"
    try:
        cpu = gpu_meter.cpu_meter(a.out / "cpu.csv") if a.cpu_power else nullcontext()
        with cpu, log_path.open("w") as log, gpu_meter.metered_server(cmd, log, a.out / "gpu.csv", limit) as proc:
            session(a, proc, record, save)
        log = log_path.read_text(errors="replace")
        record["policy"] = [line for line in log.splitlines() if line.startswith("ram: ") or "pinned host pool of" in line]
        if re.findall(r"stop processing: n_tokens = \d+, truncated = (\d+)", log) != ["0"] * len(record["turns"]):
            raise ValueError("missing or truncated server turns")
        record["ok"] = True
    except BaseException as exc:
        record["failure"] = type(exc).__name__
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
