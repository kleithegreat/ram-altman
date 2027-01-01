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
    base = text
    vol = 2
    while len(text) < 4 * target:
        text = f"{text}\n=== archive-volume-{vol} ===\n{base}"
        vol += 1
    size = min(len(text), 3 * target)
    for _ in range(15):
        messages = history(text[:size])
        count, _ = render(messages)
        if abs(count - target) <= 128:
            return messages
        size = max(1, min(len(text), round(size * target / count)))
    raise ValueError(f"could not fit {target} rendered tokens; got {count}")


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def read_rapl_limits():
    limits = []
    for i in (0, 1):
        p = gpu_meter.RAPL / f"constraint_{i}_power_limit_uw"
        try:
            limits.append(round(int(p.read_text().strip()) / 1e6, 2))
        except OSError:
            return None
    return limits


def check_counts(run, expected, first, warm_first=False):
    t, u = run["server_timings"], run["usage"]
    if (t["predicted_n"] != u["completion_tokens"] or t["prompt_n"] + t["cache_n"] != expected
            or u["prompt_tokens"] != expected or t["cache_n"] != u["prompt_tokens_details"]["cached_tokens"]):
        raise ValueError("rendered prompt, usage and timings disagree")
    if warm_first:
        if t["cache_n"] < .9 * (first or expected):
            raise ValueError("unexpected cold replay or lost prefix")
    elif (not first and t["cache_n"]) or (first and t["cache_n"] < .9 * first):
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


def _run_turns(a, proc, render, messages, params, turns_out, save, prefix_count=0,
               file_prefix="", warm_first=False):
    branch = messages.copy()
    first = prefix_count if warm_first else 0
    tasks = ["lookup", "result", "follow"]
    if a.edit:
        tasks.extend(["edit", "rewind"])
    headers = {"Content-Type": "application/json"}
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
        req_params = dict(params)
        on_progress = None
        if warm_first and name == "lookup":
            req_params["return_progress"] = True
            checked = False

            def on_progress(prog, _expected=prefix_count):
                nonlocal checked
                if not checked:
                    checked = True
                    cache = prog.get("cache")
                    if cache is not None and cache < .9 * _expected:
                        raise ValueError(f"unexpected cold replay on lookup: cache={cache} < {int(.9 * _expected)}")

        data = json.dumps(dict(messages=messages, **req_params)).encode()
        with ThreadPoolExecutor(max_workers=1) as pool:
            stop = Event()
            watcher = pool.submit(monitor, proc.pid, stop) if a.monitor else None
            try:
                before = snapshot(proc.pid)
                run = (chat_bench.fetch(a, data, headers, on_progress=on_progress)
                       if on_progress is not None else chat_bench.fetch(a, data, headers))
                after = snapshot(proc.pid)
            finally:
                stop.set()
        (a.out / f"{file_prefix}{name}.json").write_text(json.dumps({k: run[k] for k in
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
        turns_out.append(step)
        save()
        check_counts(run, count, first, warm_first=warm_first)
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
        print(f"{file_prefix}{name}: {t['prompt_n']} new + {t['cache_n']} cached; {t['predicted_n']} generated; "
              f"prefill {t['prompt_ms']/1000:.2f}s, decode {step['committed_tps']} tok/s; "
              f"HTTP {c['elapsed_ms']/1000:.2f}s", flush=True)
    grades = [t["grade"] for t in turns_out if "grade" in t]
    if grades and not all(grades[-1]["cases"]):
        raise ValueError("sandbox edit failed")


def _session_setup(a, proc, record):
    root = f"http://127.0.0.1:{a.port}"
    a.base_url, a.timeout, a.chat = root + "/v1", 5400, False
    record["ready_s"] = harness.wait_health(root, proc=proc)
    headers = {"Content-Type": "application/json"}

    def api(route, body=None, timeout=120):
        req = urllib.request.Request(root + route, None if body is None else json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    props = api("/props")
    settings = props["default_generation_settings"]
    if (props["total_slots"] != 1 or settings["n_ctx"] != a.context
            or settings["params"]["speculative.types"] != "none"):
        raise ValueError("wrong context, slots or speculation")
    template = props.get("chat_template_tool_use") or props["chat_template"]
    record.update(build=props["build_info"], model_file=Path(props["model_path"]).name,
                  template_sha256=digest(template))
    if record["model_file"] != f"NemoChonk-Nano-95B-A7B-Preview-{a.quant}.gguf":
        raise ValueError(f"expected NemoChonk {a.quant}")
    record["revision"] = REVISIONS[a.quant]

    def render(messages, _tools=None):
        params = dict(model=a.model, stream=True, stream_options={"include_usage": True},
                      tools=[TOOL], max_tokens=CAP, temperature=1., seed=a.seed, top_k=40, top_p=1., min_p=.005)
        prompt = api("/apply-template", dict(messages=messages, **params))["prompt"]
        for msg in messages:
            if msg.get("reasoning_content", "").strip() not in prompt:
                raise ValueError("template discarded prior reasoning")
        ids = api("/tokenize", dict(content=prompt, add_special=True, parse_special=True))["tokens"]
        return len(ids), digest(prompt)

    return root, api, render


def session(a, proc, record, save):
    _, _, render = _session_setup(a, proc, record)
    record["sampling"] = dict(temperature=1., seed=a.seed, top_k=40, top_p=1., min_p=.005)
    params = dict(model=a.model, stream=True, stream_options={"include_usage": True},
                  tools=[TOOL], max_tokens=CAP, **record["sampling"])
    messages = fit(corpus(), a.tokens, render)
    _run_turns(a, proc, render, messages, params, record["turns"], save)


def warm_session(a, proc, record, save):
    _, api, render = _session_setup(a, proc, record)
    slot_dir = (a.slot_cache or (a.out / "slot_cache")).resolve()
    slot_dir.mkdir(parents=True, exist_ok=True)
    slot_file = slot_dir / "prefix.bin"
    manifest_file = slot_dir / "prefix.json"

    base_params = dict(model=a.model, stream=True, stream_options={"include_usage": True},
                       tools=[TOOL], max_tokens=CAP, temperature=1., seed=a.seeds[0], top_k=40, top_p=1., min_p=.005)
    messages = fit(corpus(), a.tokens, render)
    prompt = api("/apply-template", dict(messages=messages, **base_params))["prompt"]
    prefix_ids = api("/tokenize", dict(content=prompt, add_special=True, parse_special=True))["tokens"]
    prefix_count, prefix_sha = len(prefix_ids), digest(prompt)
    expected_manifest = dict(
        prompt_sha256=prefix_sha, tokens=prefix_count, context=a.context, quant=a.quant,
        revision=record["revision"], model_file=record["model_file"], template_sha256=record["template_sha256"],
    )

    reused = False
    if a.reuse_prefix and manifest_file.exists() and slot_file.exists():
        manifest = json.loads(manifest_file.read_text())
        if all(manifest.get(k) == v for k, v in expected_manifest.items()):
            actual_sha = file_sha256(slot_file)
            if manifest.get("slot_sha256") == actual_sha:
                reused = True

    if reused:
        restored = api("/slots/0?action=restore", {"filename": "prefix.bin"}, timeout=600)
        record["cache"] = "warm slot replay (saved prefix)"
        record["prefix"] = dict(mode="restored", **expected_manifest,
                                slot_bytes=restored.get("n_read"), slot_sha256=manifest["slot_sha256"],
                                restore_ms=restored.get("timings", {}).get("restore_ms"))
        print(f"prefix: restored {restored.get('n_restored')} tokens ({restored.get('n_read')} bytes) "
              f"in {record['prefix']['restore_ms']} ms", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            stop = Event()
            watcher = pool.submit(monitor, proc.pid, stop) if a.monitor else None
            try:
                before = snapshot(proc.pid)
                imported = api("/completion", dict(prompt=prefix_ids, n_predict=0, id_slot=0, cache_prompt=True), timeout=5400)
                after = snapshot(proc.pid)
            finally:
                stop.set()
        imp_t = imported.get("timings") or {}
        saved = api("/slots/0?action=save", {"filename": "prefix.bin"}, timeout=600)
        slot_sha = file_sha256(slot_file)
        manifest = dict(**expected_manifest, slot_bytes=saved.get("n_written"), slot_sha256=slot_sha)
        manifest_file.write_text(json.dumps(manifest))
        record["cache"] = "cold import + warm slot replay"
        record["prefix"] = dict(mode="cold_import", **manifest,
                                prompt_n=imp_t.get("prompt_n"), prompt_ms=imp_t.get("prompt_ms"),
                                save_ms=saved.get("timings", {}).get("save_ms"),
                                load=watcher.result() if watcher else None, **delta(before, after))
        print(f"prefix: cold imported {imp_t.get('prompt_n')} tokens in {(imp_t.get('prompt_ms') or 0)/1000:.2f}s; "
              f"saved {saved.get('n_written')} bytes in {record['prefix']['save_ms']} ms", flush=True)
    save()

    record["seeds"] = []
    for i, seed in enumerate(a.seeds):
        if i > 0 or reused:
            restored = api("/slots/0?action=restore", {"filename": "prefix.bin"}, timeout=600)
            if restored.get("n_restored", 0) < .9 * prefix_count:
                raise ValueError(f"slot restore short: {restored}")
        else:
            # First seed after cold import also restores so every seed sees identical state.
            restored = api("/slots/0?action=restore", {"filename": "prefix.bin"}, timeout=600)
            if restored.get("n_restored", 0) < .9 * prefix_count:
                raise ValueError(f"slot restore short: {restored}")
        sampling = dict(temperature=1., seed=seed, top_k=40, top_p=1., min_p=.005)
        params = dict(model=a.model, stream=True, stream_options={"include_usage": True},
                      tools=[TOOL], max_tokens=CAP, **sampling)
        entry = dict(seed=seed, sampling=sampling, restore_ms=restored.get("timings", {}).get("restore_ms"), turns=[])
        record["seeds"].append(entry)
        save()
        _run_turns(a, proc, render, [dict(m) for m in messages], params, entry["turns"], save,
                   prefix_count=prefix_count, file_prefix=f"s{seed}-", warm_first=True)


REVISIONS = {  # pinned in engines/nemochonk/fetch
    "UD-Q2_K_XL": "230bd63684ec5070de38c6feecec8ce2767de429",
    "GSQ-RCO-IQ2_S": "e91443894077fb5c48c426c242fe05e277bf9137",
    "Uncensored-GSQ-RCO-IQ2_S": "f6c90266dd2b4d1124bef0f4a921accab38e2edb",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("nemochonk",))
    ap.add_argument("out", type=Path)
    ap.add_argument("--tokens", type=int, choices=(8000, 50000, 100000, 180000, 248000, 312000, 376000, 442000, 500000, 562000, 625000, 688000, 752000, 816000, 880000), required=True)
    ap.add_argument("--context", type=int, choices=(65536, 131072, 204800, 262144, 327680, 393216, 458752, 524288, 589824, 655360, 720896, 786432, 851968, 917504), required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", help="warm multi-seed replay on one server via saved slot prefix")
    ap.add_argument("--slot-cache", type=Path, help="directory for --slot-save-path in --seeds mode")
    ap.add_argument("--reuse-prefix", action="store_true", help="restore matching prefix.bin from --slot-cache instead of cold importing")
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--budget", action="store_true", help="use experimental admission")
    ap.add_argument("--use-long", action="store_true", help="launch server with --long")
    ap.add_argument("--quant", choices=REVISIONS, default="UD-Q2_K_XL")
    ap.add_argument("--host-pool", help="control: auto, off or fixed MiB")
    ap.add_argument("--width", type=int, choices=(256, 512, 768, 1024, 1536, 1792, 2048, 2560, 2816, 3072, 3584, 4096, 4608, 5120, 6144, 8192), help="control: prompt batch width without --budget")
    ap.add_argument("--monitor", action="store_true", help="sample outside CPU and memory every five seconds")
    ap.add_argument("--max-power-w", type=int, default=180, help="require this GPU power ceiling or lower")
    ap.add_argument("--cpu-power", action="store_true", help="also log CPU package power")
    ap.add_argument("--edit", action="store_true", help="branch to a sandboxed repair and a stale-value rewind")
    a = ap.parse_args()
    if a.seeds is not None and a.seed is not None:
        ap.error("--seeds conflicts with --seed")
    if a.reuse_prefix and not (a.seeds and a.slot_cache):
        ap.error("--reuse-prefix requires --seeds and --slot-cache")
    if a.seed is None:
        a.seed = a.seeds[0] if a.seeds else 42
    if a.tokens + 3 * CAP + 1024 > a.context:
        ap.error("insufficient context")
    if a.width and a.budget:
        ap.error("--width conflicts with --budget")
    if a.use_long and a.budget:
        ap.error("--use-long conflicts with --budget")
    if a.host_pool and not re.fullmatch("auto|off|[1-9][0-9]*", a.host_pool):
        ap.error("invalid pool setting")
    if any(k.startswith(("LLAMA_MOE_CACHE_", "LLAMA_ARG_")) or k == "GGML_OP_OFFLOAD_MIN_BATCH" for k in os.environ):
        ap.error("clear inherited server configuration before benchmarking")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", a.port))
    server = (ROOT / f"build/server-{a.model}/bin/ram-{a.model}").resolve(strict=True)
    if a.budget:
        options = ["--budget", str(a.context)]
    elif a.use_long:
        options = ["--long"]
    elif a.context > 65536:
        options = ["--context", str(a.context)]
    else:
        options = []
    if a.host_pool:
        options.extend(["--host-pool", a.host_pool])
    if a.width:
        options.extend(["--width", str(a.width)])
    slot_dir = None
    slot_args = []
    if a.seeds:
        slot_dir = (a.slot_cache or (a.out / "slot_cache")).resolve()
        slot_args = ["--slot-save-path", str(slot_dir) + "/"]
    cmd = [str(server), "--quant", a.quant, *options, *slot_args, "--port", str(a.port), "--verbosity", "4"]
    limit = gpu_meter.check_limit(a.max_power_w)
    if a.cpu_power:
        gpu_meter.cpu_energy()
    record = dict(ok=False, model=a.model, context=a.context, target=a.tokens, corpus=REV, fixture=4, edit=a.edit, cpu_power=a.cpu_power,
                  power_limit_w=limit,
                  response_audit=True,
                  command=cmd, turns=[], kv="q8_0", speculation="none", ple=None, monitor=a.monitor,
                  cache="fresh server, OS cache retained", started=chat_bench.utc_now())
    rapl_limits = read_rapl_limits()
    if rapl_limits is not None:
        record["cpu_rapl_limits_w"] = rapl_limits
    if a.seeds:
        record["mode"] = "warm_multi_seed"
    a.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    if slot_dir is not None:
        slot_dir.mkdir(parents=True, exist_ok=True)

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
            if a.seeds:
                warm_session(a, proc, record, save)
            else:
                session(a, proc, record, save)
        log = log_path.read_text(errors="replace")
        record["policy"] = [line for line in log.splitlines() if line.startswith("ram: ") or "pinned host pool of" in line]
        expected_releases = (sum(len(s["turns"]) for s in record["seeds"]) + (1 if record["prefix"]["mode"] == "cold_import" else 0)
                             if a.seeds else len(record["turns"]))
        if re.findall(r"stop processing: n_tokens = \d+, truncated = (\d+)", log) != ["0"] * expected_releases:
            raise ValueError("missing or truncated server turns")
        record["ok"] = True
    except BaseException as exc:
        record["failure"] = type(exc).__name__
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
